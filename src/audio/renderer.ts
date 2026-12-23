import { CustomCurveNode, PitchNote, VibratoParams } from '../types/pitch';
import { clamp, dbToLinear } from '../utils/musicTheory';
import { extractMonoChannel } from './pitchDetector';

export const DEFAULT_VIBRATO_PARAMS: VibratoParams = {
  enabled: true,
  depthCents: 38,
  onsetPct: 40,
  rateHz: 5.4,
  naturalPct: 80,
  fadeInPct: 52,
  tailDropCents: -8,
};

export const VIBRATO_PRESETS: Array<{
  id: string;
  label: string;
  params: VibratoParams;
  suggestedOrigModPct?: number;
}> = [
  {
    id: 'natural',
    label: 'Tự nhiên',
    params: { enabled: true, depthCents: 38, onsetPct: 42, rateHz: 5.4, naturalPct: 82, fadeInPct: 54, tailDropCents: -6 },
    suggestedOrigModPct: 45,
  },
  {
    id: 'ballad',
    label: 'Ballad',
    params: { enabled: true, depthCents: 52, onsetPct: 30, rateHz: 5.0, naturalPct: 88, fadeInPct: 64, tailDropCents: -14 },
    suggestedOrigModPct: 30,
  },
  {
    id: 'pop',
    label: 'Pop',
    params: { enabled: true, depthCents: 28, onsetPct: 48, rateHz: 6.0, naturalPct: 60, fadeInPct: 42, tailDropCents: 0 },
    suggestedOrigModPct: 40,
  },
  {
    id: 'rnb',
    label: 'R&B',
    params: { enabled: true, depthCents: 66, onsetPct: 24, rateHz: 6.3, naturalPct: 76, fadeInPct: 36, tailDropCents: -18 },
    suggestedOrigModPct: 25,
  },
  {
    id: 'flat',
    label: 'Phẳng',
    params: { enabled: false, depthCents: 0, onsetPct: 40, rateHz: 5.4, naturalPct: 50, fadeInPct: 45, tailDropCents: 0 },
    suggestedOrigModPct: 0,
  },
  {
    id: 'off',
    label: 'Gốc',
    params: { enabled: false, depthCents: 0, onsetPct: 40, rateHz: 5.4, naturalPct: 50, fadeInPct: 45, tailDropCents: 0 },
    suggestedOrigModPct: 100,
  },
];

/** Deterministic hash seed from note ID so organic vibrato never flickers across frames */
function noteSeed(id: string): number {
  let h = 2166136261;
  for (let i = 0; i < id.length; i++) {
    h ^= id.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) / 4294967295;
}

/**
 * Shared phase & envelope state for synthesized tail vibrato so pitch oscillation
 * and diaphragm amplitude swell stay 100% phase-locked even on very long notes.
 */
function evaluateVibratoState(
  note: Pick<PitchNote, 'id' | 'start' | 'end' | 'vibrato'>,
  tNorm: number
): {
  active: boolean;
  phase: number;
  fadeInEnv: number;
  tailTaper: number;
  ampJitter: number;
  durScale: number;
  localT: number;
  nat: number;
} | null {
  const vib = note.vibrato;
  if (!vib || !vib.enabled || (vib.depthCents <= 0.1 && Math.abs(vib.tailDropCents) <= 0.1)) {
    return null;
  }

  const onset = clamp(vib.onsetPct / 100, 0, 0.92);
  if (tNorm <= onset) return null;

  const span = Math.max(0.05, 1 - onset);
  const localT = clamp((tNorm - onset) / span, 0, 1);
  const noteDur = Math.max(0.08, note.end - note.start);
  const elapsedSec = localT * span * noteDur;
  const seed = noteSeed(note.id) * 6.283185;
  const nat = clamp(vib.naturalPct / 100, 0, 1);

  // Softly attenuate vibrato on very short passing syllables so they never warble unnaturally
  const durScale = clamp((noteDur - 0.12) / 0.22, 0.2, 1.0);

  // Smooth C1 S-curve fade-in envelope after onset (minimum gentle ramp prevents onset clicks)
  const fadeFrac = clamp(vib.fadeInPct / 100, 0.08, 0.95);
  const rawIn = clamp(localT / fadeFrac, 0, 1);
  const fadeInEnv = 0.5 - 0.5 * Math.cos(rawIn * Math.PI);

  // Gentle vocal release taper on the final 14% of the note
  const tailTaper = localT > 0.86 ? 1 - nat * 0.28 * ((localT - 0.86) / 0.14) : 1;

  // Bounded integrated phase deviation keeps instantaneous frequency musical on long notes
  const phase =
    2 * Math.PI * vib.rateHz * elapsedSec +
    nat * (0.42 * localT * localT - 0.26 * localT + 0.16 * Math.sin(elapsedSec * 1.9 + seed));
  const ampJitter = 1 + nat * 0.16 * Math.sin(elapsedSec * 2.7 + seed * 1.7);

  return { active: true, phase, fadeInEnv, tailTaper, ampJitter, durScale, localT, nat };
}

/**
 * Evaluate synthesized tail vibrato offset (in semitones) at normalized position t [0..1].
 * Includes onset delay, smooth cosine fade-in, bounded organic phase/amplitude jitter, and tail release drop.
 */
export function evaluateTailVibratoOffset(
  note: Pick<PitchNote, 'id' | 'start' | 'end' | 'vibrato'>,
  tNorm: number
): number {
  const st = evaluateVibratoState(note, tNorm);
  const vib = note.vibrato;
  if (!st || !vib) return 0;

  // Slight organic harmonic warmth so vibrato feels sung rather than a sterile sine LFO
  const wave = Math.sin(st.phase) + st.nat * 0.075 * Math.sin(st.phase * 2 + 0.35);
  const vibSemitones = (vib.depthCents / 100) * st.durScale * st.fadeInEnv * st.tailTaper * st.ampJitter * wave;

  // Optional tail pitch fall-off / lift in final 36% of the vibrato region
  const dropStart = 0.64;
  let dropSemitones = 0;
  if (st.localT > dropStart && Math.abs(vib.tailDropCents) > 0.1) {
    const dt = (st.localT - dropStart) / (1 - dropStart);
    dropSemitones = (vib.tailDropCents / 100) * (dt * dt);
  }

  return vibSemitones + dropSemitones;
}

/**
 * Subtle vocal amplitude swell phase-locked with tail vibrato (classic human diaphragm pulsing).
 */
export function evaluateVibratoAmpMod(note: PitchNote, tNorm: number): number {
  const vib = note.vibrato;
  if (!vib || !vib.enabled || vib.depthCents <= 1 || vib.naturalPct <= 1) return 1;
  const st = evaluateVibratoState(note, tNorm);
  if (!st) return 1;
  const depthDb =
    clamp((vib.depthCents / 100) * 1.15 * st.nat * st.durScale, 0, 1.8) * st.fadeInEnv * st.tailTaper;
  return dbToLinear(depthDb * Math.sin(st.phase + 0.35));
}

/**
 * Sample a Vovious-style custom curve at normalized note time tNorm.
 * Returns null if tNorm is outside the drawn segment.
 */
export function evaluateCustomCurveOffset(
  curve: CustomCurveNode[] | undefined,
  tNorm: number
): number | null {
  if (!curve || curve.length < 2) return null;
  const first = curve[0];
  const last = curve[curve.length - 1];
  if (tNorm < first.t || tNorm > last.t) return null;

  for (let i = 0; i < curve.length - 1; i++) {
    const a = curve[i];
    const b = curve[i + 1];
    if (tNorm >= a.t && tNorm <= b.t) {
      const span = Math.max(1e-5, b.t - a.t);
      const u = (tNorm - a.t) / span;
      // Smooth cosine ease gives crisp Vovious-style peaks/troughs with zero overshoot
      const s = 0.5 - 0.5 * Math.cos(u * Math.PI);
      return a.offset + (b.offset - a.offset) * s;
    }
  }
  return last.offset;
}

/**
 * Convert synthesized tail vibrato parameters directly into editable Vovious hollow circle nodes (peaks & troughs).
 */
export function bakeVibratoToCurveNodes(note: PitchNote, vibrato: VibratoParams): CustomCurveNode[] {
  const onset = clamp(vibrato.onsetPct / 100, 0, 0.88);
  const tempNote = { id: note.id, start: note.start, end: note.end, vibrato };
  const raw: CustomCurveNode[] = [{ t: 0, offset: 0 }];
  if (onset > 0.14) {
    raw.push({ t: Number((onset * 0.5).toFixed(4)), offset: 0 });
  }
  raw.push({ t: Number(onset.toFixed(4)), offset: 0 });

  const samples = 72;
  for (let i = 1; i <= samples; i++) {
    const u = i / samples;
    const t = clamp(onset + (1 - onset) * u, 0, 1);
    const rawOffset = clamp(evaluateTailVibratoOffset(tempNote, t), -6, 6);
    raw.push({ t: Number(t.toFixed(4)), offset: Number(rawOffset.toFixed(3)) });
  }
  const simplified = simplifyFreehandCurveToNodes(raw);
  return simplified.length >= 2 ? simplified : [{ t: onset, offset: 0 }, { t: 1, offset: 0 }];
}

/**
 * Simplify a freehand drawn stroke across a note into crisp Vovious-style peak/trough circle nodes.
 */
export function simplifyFreehandCurveToNodes(
  rawPoints: CustomCurveNode[]
): CustomCurveNode[] {
  if (rawPoints.length === 0) return [];
  // Always sort by time & clamp cleanly even for 1–3 point curves (fixes right-to-left 2-point drags!)
  const sorted = [...rawPoints]
    .map((p) => ({
      t: Number(clamp(p.t, 0, 1).toFixed(4)),
      offset: Number(clamp(p.offset, -6, 6).toFixed(3)),
    }))
    .sort((a, b) => a.t - b.t);
  if (sorted.length <= 2) return sorted;

  const dedup: CustomCurveNode[] = [sorted[0]];
  for (let i = 1; i < sorted.length; i++) {
    const prev = dedup[dedup.length - 1];
    if (sorted[i].t - prev.t >= 0.012) {
      dedup.push(sorted[i]);
    }
  }
  if (dedup.length <= 3) return dedup;

  // Light 3-tap denoising so mouse tremor does not spawn cluttered fake nodes
  const smooth: CustomCurveNode[] = dedup.map((pt, i) => {
    if (i === 0 || i === dedup.length - 1) return { t: clamp(pt.t, 0, 1), offset: clamp(pt.offset, -6, 6) };
    const off = 0.22 * dedup[i - 1].offset + 0.56 * pt.offset + 0.22 * dedup[i + 1].offset;
    return { t: clamp(pt.t, 0, 1), offset: clamp(off, -6, 6) };
  });

  // Ramer-Douglas-Peucker in perceptual (t, offset * 0.35) space -> keeps true peaks/troughs cleanly!
  const yScale = 0.35;
  const keep = new Array<boolean>(smooth.length).fill(false);
  keep[0] = true;
  keep[smooth.length - 1] = true;

  const rdp = (lo: number, hi: number, eps: number) => {
    if (hi <= lo + 1) return;
    const ax = smooth[lo].t;
    const ay = smooth[lo].offset * yScale;
    const bx = smooth[hi].t;
    const by = smooth[hi].offset * yScale;
    const dx = bx - ax;
    const dy = by - ay;
    const lenSq = dx * dx + dy * dy;
    let bestDist = -1;
    let bestIdx = -1;
    for (let i = lo + 1; i < hi; i++) {
      const px = smooth[i].t;
      const py = smooth[i].offset * yScale;
      let dist: number;
      if (lenSq < 1e-9) {
        dist = Math.hypot(px - ax, py - ay);
      } else {
        const proj = clamp(((px - ax) * dx + (py - ay) * dy) / lenSq, 0, 1);
        dist = Math.hypot(px - (ax + proj * dx), py - (ay + proj * dy));
      }
      if (dist > bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    if (bestIdx !== -1 && bestDist > eps) {
      keep[bestIdx] = true;
      rdp(lo, bestIdx, eps);
      rdp(bestIdx, hi, eps);
    }
  };

  let eps = 0.036;
  rdp(0, smooth.length - 1, eps);

  // Also preserve distinct local extrema (peaks & troughs >= 14¢) for accurate Vovious vibrato/scoop control
  for (let i = 1; i < smooth.length - 1; i++) {
    const prev = smooth[i - 1].offset;
    const curr = smooth[i].offset;
    const next = smooth[i + 1].offset;
    const isPeak = curr > prev && curr >= next;
    const isValley = curr < prev && curr <= next;
    if (isPeak || isValley) {
      const prominence = Math.min(Math.abs(curr - prev), Math.abs(curr - next));
      if (prominence >= 0.14) keep[i] = true;
    }
  }

  let indices = smooth.map((_, i) => i).filter((i) => keep[i]);

  // If stroke is very busy/long, tighten eps so it stays sparse and easy to drag like Vovious
  if (indices.length > 18) {
    keep.fill(false);
    keep[0] = true;
    keep[smooth.length - 1] = true;
    eps = 0.07;
    rdp(0, smooth.length - 1, eps);
    indices = smooth.map((_, i) => i).filter((i) => keep[i]);
  }

  // Enforce clean horizontal separation between inner circle handles
  const result: CustomCurveNode[] = [];
  for (let k = 0; k < indices.length; k++) {
    const pt = smooth[indices[k]];
    const isEnd = k === indices.length - 1;
    if (result.length === 0 || isEnd || pt.t - result[result.length - 1].t >= 0.032) {
      result.push({
        t: Number(clamp(pt.t, 0, 1).toFixed(4)),
        offset: Number(clamp(pt.offset, -6, 6).toFixed(3)),
      });
    }
  }
  return result.slice(0, 16);
}

/**
 * Compute smooth boundary pitch glide offset (semitones) between adjacent notes controlled by
 * `transitionSmoothPct` (0% = hard step jump, 50% = natural vocal slide, 100% = ultra-soft portamento).
 */
function evaluateBoundaryGlideSemitones(
  note: PitchNote,
  tNorm: number,
  prevNote?: PitchNote | null,
  nextNote?: PitchNote | null
): number {
  let glide = 0;
  const noteDur = Math.max(0.05, note.end - note.start);
  const hasPrev = Boolean(
    prevNote &&
      note.start - prevNote.end >= -0.05 &&
      note.start - prevNote.end <= 0.12 &&
      Math.abs(prevNote.targetMidi - note.targetMidi) <= 12
  );
  const hasNext = Boolean(
    nextNote &&
      nextNote.start - note.end >= -0.05 &&
      nextNote.start - note.end <= 0.12 &&
      Math.abs(nextNote.targetMidi - note.targetMidi) <= 12
  );

  // Incoming transition from previous adjacent note (default 0% = off).
  // Kept strictly localized to the note boundary (14..89ms max) with a gentle non-linear curve
  // so sustained bodies, scoops, and vibrato remain completely intact!
  if (hasPrev && prevNote) {
    const smoothPct = clamp(note.transitionSmoothPct ?? 0, 0, 100);
    if (smoothPct > 0.5) {
      const s = Math.pow(smoothPct / 100, 1.45);
      const maxSpanFrac = hasNext ? 0.22 : 0.26;
      const maxSpanSec = 0.014 + s * 0.075;
      const span = Math.min(maxSpanFrac, maxSpanSec / noteDur);
      if (span > 0.002 && tNorm < span) {
        const u = tNorm / span;
        const cosEase = 0.5 * (1 + Math.cos(u * Math.PI));
        const ease = cosEase * cosEase;
        const weight = s * 0.36;
        const targetEnd = note.targetMidi + (prevNote.targetMidi - note.targetMidi) * weight;
        const lo = Math.min(note.targetMidi, prevNote.targetMidi);
        const hi = Math.max(note.targetMidi, prevNote.targetMidi);
        glide += (clamp(targetEnd, lo, hi) - note.targetMidi) * ease;
      }
    }
  }

  // Outgoing transition into next adjacent note (default 0% = off)
  if (hasNext && nextNote) {
    const smoothPct = clamp(nextNote.transitionSmoothPct ?? 0, 0, 100);
    if (smoothPct > 0.5) {
      const s = Math.pow(smoothPct / 100, 1.45);
      const maxSpanFrac = hasPrev ? 0.22 : 0.26;
      const maxSpanSec = 0.014 + s * 0.075;
      const span = Math.min(maxSpanFrac, maxSpanSec / noteDur);
      if (span > 0.002 && tNorm > 1 - span) {
        const u = (1 - tNorm) / span;
        const cosEase = 0.5 * (1 + Math.cos(u * Math.PI));
        const ease = cosEase * cosEase;
        const weight = s * 0.36;
        const targetEnd = note.targetMidi + (nextNote.targetMidi - note.targetMidi) * weight;
        const lo = Math.min(note.targetMidi, nextNote.targetMidi);
        const hi = Math.max(note.targetMidi, nextNote.targetMidi);
        glide += (clamp(targetEnd, lo, hi) - note.targetMidi) * ease;
      }
    }
  }

  return glide;
}

/**
 * Sample per-region sibilant/breath mask [0..1] at normalized position tNorm inside a note.
 * Matches Melodyne 5's unvoiced sibilant/breath structure and VST3 sampleSibilantMask.
 */
export function sampleSibilantMask(note: PitchNote, tNorm: number): number {
  if (note.isGap) return 0;
  if (note.isSibilant) return 1;
  const mask = note.sibilantMask;
  if (!mask || mask.length === 0) return 0;
  if (mask.length === 1) return clamp(mask[0], 0, 1);
  const ct = clamp(tNorm, 0, 1);
  const pos = ct * (mask.length - 1);
  const i0 = Math.floor(pos);
  const i1 = Math.min(mask.length - 1, i0 + 1);
  const frac = pos - i0;
  return clamp(mask[i0] * (1 - frac) + mask[i1] * frac, 0, 1);
}

/**
 * Sample the edited pitch offset (in semitones) at normalized position t [0..1] inside a note.
 * Blends original drift (low-frequency slope), vibrato modulation, synthesized tail vibrato,
 * adjacent note pitch-transition glide, and Vovious-style custom drawn curve overrides.
 */
export function evaluateNotePitchOffset(
  note: PitchNote,
  tNorm: number,
  prevNote?: PitchNote | null,
  nextNote?: PitchNote | null
): number {
  const contour = note.contour;
  const clampedT = clamp(tNorm, 0, 1);
  const glideOffset = evaluateBoundaryGlideSemitones(note, clampedT, prevNote, nextNote);

  if (!contour || contour.length === 0) {
    const customOff = evaluateCustomCurveOffset(note.customCurve, clampedT);
    if (customOff !== null) return customOff + glideOffset;
    return note.targetMidi - note.origMidi + evaluateTailVibratoOffset(note, clampedT) + glideOffset;
  }

  // Linear interpolation into origDelta contour
  const pos = clampedT * (contour.length - 1);
  const i0 = Math.floor(pos);
  const i1 = Math.min(contour.length - 1, i0 + 1);
  const frac = pos - i0;
  const origDelta = contour[i0].origDelta * (1 - frac) + contour[i1].origDelta * frac;

  const customOff = evaluateCustomCurveOffset(note.customCurve, clampedT);
  if (customOff !== null) {
    const desiredMidi = note.targetMidi + customOff + glideOffset;
    const origMidiAtT = note.origMidi + origDelta;
    return desiredMidi - origMidiAtT;
  }

  // Estimate slow drift component via wide moving average around i0
  const halfWin = Math.max(2, Math.floor(contour.length * 0.22));
  let sum = 0;
  let count = 0;
  for (let k = Math.max(0, i0 - halfWin); k <= Math.min(contour.length - 1, i0 + halfWin); k++) {
    sum += contour[k].origDelta;
    count++;
  }
  const slowDrift = count > 0 ? sum / count : 0;
  const fastMod = origDelta - slowDrift;

  const driftScale = note.driftPct / 100;
  const modScale = note.modulationPct / 100;
  const tailVib = evaluateTailVibratoOffset(note, clampedT);

  const desiredMidi = note.targetMidi + slowDrift * driftScale + fastMod * modScale + tailVib + glideOffset;
  const origMidiAtT = note.origMidi + origDelta;
  return desiredMidi - origMidiAtT;
}

/**
 * Compute absolute edited MIDI curve at tNorm for visual drawing inside the Melodyne blob.
 */
export function evaluateDisplayedMidi(
  note: PitchNote,
  tNorm: number,
  prevNote?: PitchNote | null,
  nextNote?: PitchNote | null
): number {
  const clampedT = clamp(tNorm, 0, 1);
  const glideOffset = evaluateBoundaryGlideSemitones(note, clampedT, prevNote, nextNote);
  const customOff = evaluateCustomCurveOffset(note.customCurve, clampedT);
  if (customOff !== null) {
    return note.targetMidi + customOff + glideOffset;
  }

  const contour = note.contour;
  if (!contour || contour.length === 0) {
    return note.targetMidi + evaluateTailVibratoOffset(note, clampedT) + glideOffset;
  }

  const pos = clampedT * (contour.length - 1);
  const i0 = Math.floor(pos);
  const i1 = Math.min(contour.length - 1, i0 + 1);
  const frac = pos - i0;
  const origDelta = contour[i0].origDelta * (1 - frac) + contour[i1].origDelta * frac;

  const halfWin = Math.max(2, Math.floor(contour.length * 0.22));
  let sum = 0;
  let count = 0;
  for (let k = Math.max(0, i0 - halfWin); k <= Math.min(contour.length - 1, i0 + halfWin); k++) {
    sum += contour[k].origDelta;
    count++;
  }
  const slowDrift = count > 0 ? sum / count : 0;
  const fastMod = origDelta - slowDrift;
  const tailVib = evaluateTailVibratoOffset(note, clampedT);

  return (
    note.targetMidi +
    slowDrift * (note.driftPct / 100) +
    fastMod * (note.modulationPct / 100) +
    tailVib +
    glideOffset
  );
}

/**
 * 4-point Catmull-Rom cubic interpolation for transparent, alias-reduced sub-sample reads.
 */
function sampleCubic(data: Float32Array, index: number): number {
  const len = data.length;
  if (index <= 0 || index >= len - 1) return 0;
  const i1 = Math.floor(index);
  const t = index - i1;
  const i0 = i1 > 0 ? i1 - 1 : 0;
  const i2 = i1 + 1 < len ? i1 + 1 : len - 1;
  const i3 = i1 + 2 < len ? i1 + 2 : len - 1;

  const y0 = data[i0];
  const y1 = data[i1];
  const y2 = data[i2];
  const y3 = data[i3];

  const c0 = y1;
  const c1 = 0.5 * (y2 - y0);
  const c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
  const c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
  return ((c3 * t + c2) * t + c1) * t + c0;
}

/**
 * Compute smooth biquad shelf/tilt filter in-place to approximate vocal formant warmth/brightness.
 */
function applyBiquadShelfInPlace(
  buf: Float32Array,
  sampleRate: number,
  cutoffHz: number,
  gainDb: number,
  type: 'highshelf' | 'lowpass'
) {
  if (buf.length < 4) return;
  if (type === 'highshelf' && Math.abs(gainDb) < 0.08) return;

  const fc = clamp(cutoffHz, 80, sampleRate * 0.45);
  const w0 = (2 * Math.PI * fc) / sampleRate;
  const cosw0 = Math.cos(w0);
  const sinw0 = Math.sin(w0);

  let b0 = 1, b1 = 0, b2 = 0, a0 = 1, a1 = 0, a2 = 0;

  if (type === 'highshelf') {
    const A = Math.pow(10, gainDb / 40);
    const alpha = (sinw0 / 2) * Math.sqrt(2);
    const sqrtA = Math.sqrt(A);
    b0 = A * ((A + 1) + (A - 1) * cosw0 + 2 * sqrtA * alpha);
    b1 = -2 * A * ((A - 1) + (A + 1) * cosw0);
    b2 = A * ((A + 1) + (A - 1) * cosw0 - 2 * sqrtA * alpha);
    a0 = (A + 1) - (A - 1) * cosw0 + 2 * sqrtA * alpha;
    a1 = 2 * ((A - 1) - (A + 1) * cosw0);
    a2 = (A + 1) - (A - 1) * cosw0 - 2 * sqrtA * alpha;
  } else {
    const alpha = sinw0 / (2 * 0.70710678);
    b0 = (1 - cosw0) * 0.5;
    b1 = 1 - cosw0;
    b2 = (1 - cosw0) * 0.5;
    a0 = 1 + alpha;
    a1 = -2 * cosw0;
    a2 = 1 - alpha;
  }

  const nb0 = b0 / a0;
  const nb1 = b1 / a0;
  const nb2 = b2 / a0;
  const na1 = a1 / a0;
  const na2 = a2 / a0;

  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < buf.length; i++) {
    const x0 = buf[i];
    const y0 = nb0 * x0 + nb1 * x1 + nb2 * x2 - na1 * y1 - na2 * y2;
    x2 = x1; x1 = x0;
    y2 = y1; y1 = y0;
    buf[i] = y0;
  }
}

/**
 * Dual-stage vocal formant resonance shift + optional extreme-shift clarity guard.
 */
function applyFormantShiftInPlace(
  buf: Float32Array,
  sampleRate: number,
  formantSemitones: number
) {
  if (Math.abs(formantSemitones) < 0.05) return;
  const amt = clamp(formantSemitones / 12, -1, 1);
  // Subtle paired chest-body + upper-formant shelf gives a natural vocal tract resonance shift
  const mainCutoff = amt > 0 ? 1280 : 980;
  applyBiquadShelfInPlace(buf, sampleRate, mainCutoff, amt * 6.8, 'highshelf');
  // Gentle presence balance around upper vowel formant region (2.6–3.4 kHz)
  applyBiquadShelfInPlace(buf, sampleRate, amt > 0 ? 2900 : 2400, amt * 2.2, 'highshelf');
}

/**
 * Estimate normalized original MIDI contour at tNorm [0..1] inside a note.
 */
function getOrigMidiAt(note: PitchNote, tNorm: number): number {
  const contour = note.contour;
  if (!contour || contour.length === 0) return note.origMidi;
  const pos = clamp(tNorm, 0, 1) * (contour.length - 1);
  const i0 = Math.floor(pos);
  const i1 = Math.min(contour.length - 1, i0 + 1);
  const frac = pos - i0;
  const delta = contour[i0].origDelta * (1 - frac) + contour[i1].origDelta * frac;
  return note.origMidi + delta;
}

/**
 * Estimate local fundamental period (in samples) via normalized autocorrelation refinement around
 * the detected pitch prior. Also returns voicing periodicity confidence [0..1].
 */
function refineLocalPeriod(
  src: Float32Array,
  center: number,
  priorPeriod: number,
  minPeriod: number,
  maxPeriod: number
): { period: number; clarity: number } {
  const pLo = Math.max(minPeriod, Math.floor(priorPeriod * 0.84));
  const pHi = Math.min(maxPeriod, Math.ceil(priorPeriod * 1.16));
  const winLen = Math.min(Math.max(64, Math.round(priorPeriod * 1.6)), 768);
  const start = Math.floor(center - winLen * 0.5);
  if (start < 0 || start + winLen + pHi >= src.length || pHi <= pLo) {
    return { period: priorPeriod, clarity: 0.4 };
  }

  let bestLag = Math.round(priorPeriod);
  let bestScore = -1;
  const scoreBuf = new Float32Array(pHi - pLo + 1);
  const stride = winLen > 300 ? 2 : 1;

  for (let lag = pLo; lag <= pHi; lag++) {
    let dot = 0;
    let e0 = 0;
    let e1 = 0;
    for (let i = 0; i < winLen; i += stride) {
      const a = src[start + i];
      const b = src[start + i + lag];
      dot += a * b;
      e0 += a * a;
      e1 += b * b;
    }
    const denom = Math.sqrt(e0 * e1);
    const corr = denom > 1e-10 ? dot / denom : 0;
    // Slight Gaussian prior preference keeps lag from jumping to sub-harmonics
    const rel = (lag - priorPeriod) / priorPeriod;
    const score = corr * (1 - 0.14 * rel * rel);
    scoreBuf[lag - pLo] = score;
    if (score > bestScore) {
      bestScore = score;
      bestLag = lag;
    }
  }

  // Parabolic sub-sample lag refinement removes cyclic pitch stepping on sustained vowels
  let refinedLag = bestLag;
  const idx = bestLag - pLo;
  if (idx > 0 && idx < scoreBuf.length - 1) {
    const s0 = scoreBuf[idx - 1];
    const s1 = scoreBuf[idx];
    const s2 = scoreBuf[idx + 1];
    const denom = 2 * (2 * s1 - s0 - s2);
    if (Math.abs(denom) > 1e-6) {
      refinedLag = bestLag + clamp((s2 - s0) / denom, -0.5, 0.5);
    }
  }

  return {
    period: clamp(refinedLag, minPeriod, maxPeriod),
    clarity: clamp(bestScore, 0, 1),
  };
}

interface PitchMark {
  pos: number; // Fractional sample position in srcMono
  period: number; // Local fundamental period in samples
  clarity: number; // Local periodicity confidence [0..1]
}

/**
 * Extract sub-sample glottal pitch marks (epoch positions) across a voiced note using
 * dominant-polarity peak locking guided by the note's continuous pitch contour.
 */
function buildPitchMarks(
  src: Float32Array,
  origStartIdx: number,
  origEndIdx: number,
  sampleRate: number,
  note: PitchNote
): { marks: PitchMark[]; avgClarity: number } {
  const minPeriod = Math.max(16, sampleRate / 1200);
  const maxPeriod = Math.min(1200, sampleRate / 65);
  const origLen = Math.max(1, origEndIdx - origStartIdx);

  // Pick dominant waveform polarity across the stable center of the note for reliable epoch locking
  const midStart = origStartIdx + Math.floor(origLen * 0.2);
  const midEnd = Math.max(midStart + 1, origStartIdx + Math.floor(origLen * 0.8));
  let posPeakSum = 0;
  let negPeakSum = 0;
  const polarityStep = Math.max(1, Math.floor((midEnd - midStart) / 600));
  for (let i = midStart; i < midEnd; i += polarityStep) {
    const v = src[i];
    if (v > 0) posPeakSum += v * v;
    else negPeakSum += v * v;
  }
  const sign = posPeakSum >= negPeakSum ? 1 : -1;

  const getPriorPeriodAt = (idx: number) => {
    const tNorm = clamp((idx - origStartIdx) / origLen, 0, 1);
    const midi = clamp(getOrigMidiAt(note, tNorm), 36, 86);
    const hz = 440 * Math.pow(2, (midi - 69) / 12);
    return clamp(sampleRate / hz, minPeriod, maxPeriod);
  };

  // Anchor pitch mark tracking at the highest-energy voiced region in the note center,
  // then walk both backward and forward so noisy consonant attacks never corrupt epoch locking!
  const anchorLo = origStartIdx + Math.floor(origLen * 0.25);
  const anchorHi = Math.max(anchorLo + 1, origStartIdx + Math.floor(origLen * 0.75));
  const anchorPeriod = getPriorPeriodAt(Math.floor((anchorLo + anchorHi) * 0.5));
  let anchorCenter = Math.floor((anchorLo + anchorHi) * 0.5);
  let bestAnchorEnergy = -1;
  const scanStep = Math.max(32, Math.floor(anchorPeriod * 0.5));
  const winE = Math.min(origLen, Math.max(64, Math.round(anchorPeriod * 1.5)));
  for (let i = anchorLo; i + winE <= anchorHi; i += scanStep) {
    let e = 0;
    for (let k = 0; k < winE; k += 4) e += src[i + k] * src[i + k];
    if (e > bestAnchorEnergy) {
      bestAnchorEnergy = e;
      anchorCenter = i + Math.floor(winE * 0.5);
    }
  }

  const refineEpoch = (idx: number): number => {
    const ci = clamp(Math.round(idx), 1, src.length - 2);
    const y0 = src[ci - 1] * sign;
    const y1 = src[ci] * sign;
    const y2 = src[ci + 1] * sign;
    const denom = 2 * (2 * y1 - y0 - y2);
    if (Math.abs(denom) > 1e-6) {
      return ci + clamp((y2 - y0) / denom, -0.5, 0.5);
    }
    return ci;
  };

  const lockBestPeakNear = (expected: number, localT0: number, dirSign: 1 | -1): number => {
    const sLo = Math.max(1, Math.floor(expected - localT0 * 0.24));
    const sHi = Math.min(src.length - 2, Math.ceil(expected + localT0 * 0.24));
    if (sHi <= sLo) return expected;
    let bestIdx = clamp(Math.round(expected), sLo, sHi);
    let bestScore = -Infinity;
    const sigmaInv = 1 / Math.max(4, localT0 * 0.16);
    for (let i = sLo; i <= sHi; i++) {
      const smoothed = (0.25 * src[i - 1] + 0.5 * src[i] + 0.25 * src[i + 1]) * sign;
      const dist = (i - expected) * sigmaInv;
      const weight = Math.exp(-0.5 * dist * dist);
      const score = smoothed * (0.45 + 0.55 * weight) + Math.abs(smoothed) * 0.1 * weight;
      if (score > bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }
    // Safety guard keeps directional progression monotonic
    if (dirSign > 0 && bestIdx <= expected - localT0 * 0.45) return Math.round(expected);
    if (dirSign < 0 && bestIdx >= expected + localT0 * 0.45) return Math.round(expected);
    return bestIdx;
  };

  // Pick strongest dominant-polarity peak within 1 period around the anchor
  const anchorStart = Math.max(1, anchorCenter - Math.round(anchorPeriod * 0.6));
  const anchorEnd = Math.min(src.length - 2, anchorCenter + Math.round(anchorPeriod * 0.6));
  let anchorPos = anchorCenter;
  let bestAnchorPeak = -Infinity;
  for (let i = anchorStart; i < anchorEnd; i++) {
    const s = (0.25 * src[i - 1] + 0.5 * src[i] + 0.25 * src[i + 1]) * sign;
    if (s > bestAnchorPeak) {
      bestAnchorPeak = s;
      anchorPos = i;
    }
  }

  const walkDirection = (
    startPos: number,
    endBound: number,
    dir: 1 | -1
  ): { list: PitchMark[]; cSum: number } => {
    const list: PitchMark[] = [];
    let cSum = 0;
    let currPos = startPos;
    let prevT0 = getPriorPeriodAt(startPos);
    const maxSteps = Math.ceil(Math.abs(endBound - startPos) / minPeriod) + 8;
    let safety = 0;
    while ((dir > 0 ? currPos < endBound : currPos > endBound) && safety++ < maxSteps) {
      const priorT0 = getPriorPeriodAt(currPos);
      const ref = refineLocalPeriod(src, currPos, priorT0, minPeriod, maxPeriod);
      const rawT0 = ref.clarity > 0.4 ? ref.period : priorT0;
      // Gentle period smoothing suppresses cyclic harmonic buzz on steady vowels & vibrato
      const localT0 = safety === 1 ? rawT0 : prevT0 * 0.32 + rawT0 * 0.68;
      prevT0 = localT0;

      list.push({ pos: refineEpoch(currPos), period: localT0, clarity: ref.clarity });
      cSum += ref.clarity;

      const expectedNext = currPos + dir * localT0;
      if (dir > 0 ? expectedNext >= endBound : expectedNext <= endBound) break;
      const nextIdx = lockBestPeakNear(expectedNext, localT0, dir);
      if (dir > 0 && nextIdx <= currPos + minPeriod * 0.4) {
        currPos = expectedNext;
      } else if (dir < 0 && nextIdx >= currPos - minPeriod * 0.4) {
        currPos = expectedNext;
      } else {
        currPos = nextIdx;
      }
    }
    return { list, cSum };
  };

  const fwdLimit = Math.min(src.length - 2, origEndIdx + Math.round(anchorPeriod));
  const bwdLimit = Math.max(1, origStartIdx - Math.round(anchorPeriod));
  const fwd = walkDirection(anchorPos, fwdLimit, 1);
  const bwd = walkDirection(anchorPos, bwdLimit, -1);

  const marks: PitchMark[] = [];
  for (let i = bwd.list.length - 1; i >= 1; i--) marks.push(bwd.list[i]);
  for (let i = 0; i < fwd.list.length; i++) marks.push(fwd.list[i]);

  const claritySum = fwd.cSum + bwd.cSum - (bwd.list.length > 0 ? bwd.list[0].clarity : 0);
  const avgClarity = marks.length > 0 ? claritySum / marks.length : 0;
  return { marks, avgClarity };
}

/**
 * Find the analysis pitch mark closest to a fractional source position (binary search).
 */
function findNearestMarkIndex(marks: PitchMark[], targetPos: number): number {
  let lo = 0;
  let hi = marks.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (marks[mid].pos < targetPos) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(marks[lo - 1].pos - targetPos) < Math.abs(marks[lo].pos - targetPos)) {
    return lo - 1;
  }
  return lo;
}

/**
 * High-quality phase-aligned WSOLA fallback used for sibilants, unvoiced consonants,
 * or very raspy/breathy notes where glottal pitch marks have low periodicity.
 */
function renderWsolaNote(
  srcMono: Float32Array,
  localBuf: Float32Array,
  normBuf: Float32Array,
  origStartIdx: number,
  origLen: number,
  noteOutLen: number,
  sampleRate: number,
  note: PitchNote,
  prevNote: PitchNote | null,
  nextNote: PitchNote | null
) {
  const grainSize = Math.round(sampleRate * (note.isSibilant || note.isGap ? 0.028 : 0.042));
  const hopOut = Math.max(32, Math.round(grainSize * 0.25));
  const searchRadius = Math.min(Math.round(sampleRate * 0.008), hopOut);
  const halfG = grainSize * 0.5;

  const win = new Float32Array(grainSize);
  for (let i = 0; i < grainSize; i++) {
    win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (grainSize - 1)));
  }

  let prevBestSrcEnd = -1;

  for (let pos = 0; pos < noteOutLen; pos += hopOut) {
    const tNorm = noteOutLen > 1 ? pos / (noteOutLen - 1) : 0;
    const semitoneShift = evaluateNotePitchOffset(note, tNorm, prevNote, nextNote);
    const pitchRatio = note.isSibilant || note.isGap ? 1.0 : Math.pow(2, clamp(semitoneShift, -24, 24) / 12);
    const nominalCenter = origStartIdx + tNorm * origLen;

    // Cross-correlate the incoming grain head with the already-rendered buffer tail to eliminate phase flanging
    let bestCenter = nominalCenter;
    if (prevBestSrcEnd >= 0 && pos > 0) {
      const ovLen = Math.min(256, Math.floor(hopOut * 0.9), noteOutLen - pos);
      let bestCorr = -Infinity;
      const step = ovLen > 96 ? 2 : 1;
      for (let off = -searchRadius; off <= searchRadius; off += 2) {
        const candCenter = nominalCenter + off;
        let dot = 0;
        let eA = 0;
        let eB = 0;
        for (let k = 0; k < ovLen; k += step) {
          const destIdx = pos + k;
          const prevSample = normBuf[destIdx] > 1e-4 ? localBuf[destIdx] / normBuf[destIdx] : 0;
          const candSample = sampleCubic(srcMono, candCenter + (k - halfG) * pitchRatio);
          dot += prevSample * candSample;
          eA += prevSample * prevSample;
          eB += candSample * candSample;
        }
        const denom = Math.sqrt(eA * eB);
        const corr = denom > 1e-9 ? dot / denom : 0;
        if (corr > bestCorr) {
          bestCorr = corr;
          bestCenter = candCenter;
        }
      }
      // Fine 1-sample phase refinement around coarse match eliminates high-frequency flanging
      const coarseBase = bestCenter;
      for (const delta of [-1, 1]) {
        const candCenter = coarseBase + delta;
        let dot = 0;
        let eA = 0;
        let eB = 0;
        for (let k = 0; k < ovLen; k += step) {
          const destIdx = pos + k;
          const prevSample = normBuf[destIdx] > 1e-4 ? localBuf[destIdx] / normBuf[destIdx] : 0;
          const candSample = sampleCubic(srcMono, candCenter + (k - halfG) * pitchRatio);
          dot += prevSample * candSample;
          eA += prevSample * prevSample;
          eB += candSample * candSample;
        }
        const denom = Math.sqrt(eA * eB);
        const corr = denom > 1e-9 ? dot / denom : 0;
        if (corr > bestCorr) {
          bestCorr = corr;
          bestCenter = candCenter;
        }
      }
    }
    prevBestSrcEnd = bestCenter;

    for (let g = 0; g < grainSize; g++) {
      const destIdx = pos + g;
      if (destIdx >= noteOutLen) break;
      const w = win[g];
      const srcIdx = bestCenter + (g - halfG) * pitchRatio;
      localBuf[destIdx] += sampleCubic(srcMono, srcIdx) * w;
      normBuf[destIdx] += w;
    }
  }
}

/**
 * Studio-grade offline Pitch Shifter combining:
 *  - Sub-sample formant-preserving TD-PSOLA for voiced vocal notes (natural tone even at ±12 st!)
 *  - Ghost-pulse-free hybrid cycle scaling + automatic formant compensation for deep downward shifts
 *  - 4-point Catmull-Rom cubic interpolation for minimal aliasing & crisp harmonics
 *  - Phase-locked WSOLA fallback for unvoiced consonants, sibilants, and breathy/fry notes
 *  - Bit-exact bypass when a note is unedited
 */
export function renderEditedAudioBuffer(
  ctx: BaseAudioContext,
  sourceBuffer: AudioBuffer,
  notes: PitchNote[]
): AudioBuffer {
  const sr = sourceBuffer.sampleRate;
  const srcMono = extractMonoChannel(sourceBuffer);
  const maxNoteEnd = notes.reduce((m, n) => Math.max(m, n.end), sourceBuffer.duration);
  const outDuration = Math.max(sourceBuffer.duration, maxNoteEnd + 0.15);
  const outLen = Math.ceil(outDuration * sr);
  const outBuffer = ctx.createBuffer(1, outLen, sr);
  const out = outBuffer.getChannelData(0);

  // Copy unvoiced / gap regions softly from original so breaths stay intact
  const covered = new Uint8Array(Math.min(srcMono.length, outLen));
  for (const note of notes) {
    const s = Math.max(0, Math.floor(note.origStart * sr));
    const e = Math.min(covered.length, Math.floor(note.origEnd * sr));
    for (let i = s; i < e; i++) covered[i] = 1;
  }
  for (let i = 0; i < covered.length; i++) {
    if (!covered[i]) {
      out[i] = srcMono[i];
    }
  }

  const sortedNotes = [...notes].sort((a, b) => a.start - b.start);

  // Precompute per-note edit state so touching split seams can crossfade seamlessly
  // (and stay 100% bit-exact untouched when neither side of a split is audio-edited!).
  const noteMeta = sortedNotes.map((note, nIdx) => {
    const prevNote = nIdx > 0 ? sortedNotes[nIdx - 1] : null;
    const nextNote = nIdx < sortedNotes.length - 1 ? sortedNotes[nIdx + 1] : null;
    const origStartIdx = Math.max(0, Math.floor(note.origStart * sr));
    const origEndIdx = Math.min(srcMono.length, Math.floor(note.origEnd * sr));
    const origLen = Math.max(0, origEndIdx - origStartIdx);
    const outStartIdx = Math.max(0, Math.floor(note.start * sr));
    const outEndIdx = Math.min(outLen, Math.floor(note.end * sr));
    const noteOutLen = Math.max(0, outEndIdx - outStartIdx);

    let maxAbsShift = 0;
    let avgShift = 0;
    if (!note.isGap && !note.isSibilant) {
      const probeSteps = 16;
      for (let k = 0; k <= probeSteps; k++) {
        const sh = evaluateNotePitchOffset(note, k / probeSteps, prevNote, nextNote);
        avgShift += sh;
        const a = Math.abs(sh);
        if (a > maxAbsShift) maxAbsShift = a;
      }
      avgShift /= probeSteps + 1;
    }

    const hasCustomCurve = Boolean(!note.isGap && !note.isSibilant && note.customCurve && note.customCurve.length >= 2);
    const hasTailVib = Boolean(
      !note.isGap &&
        !note.isSibilant &&
        note.vibrato &&
        note.vibrato.enabled &&
        (note.vibrato.depthCents > 0.1 || Math.abs(note.vibrato.tailDropCents) > 0.1)
    );
    const attackPct = note.attackPct ?? 100;
    const isUneditedTiming = Math.abs(noteOutLen - origLen) <= 2 && Math.abs(outStartIdx - origStartIdx) <= 2;
    const isUneditedPitch =
      note.isGap ||
      note.isSibilant ||
      (maxAbsShift < 0.008 && Math.abs(note.formantShift) < 0.05 && !hasCustomCurve && !hasTailVib);
    const isUneditedDSP = isUneditedTiming && isUneditedPitch;
    const isUneditedGainAndAttack =
      Math.abs(note.gainDb) < 0.01 &&
      Math.abs(note.sibilantGainDb ?? 0) < 0.01 &&
      Math.abs(attackPct - 100) < 6;
    const isFullyUnedited = isUneditedDSP && isUneditedGainAndAttack;

    return {
      note,
      prevNote,
      nextNote,
      origStartIdx,
      origEndIdx,
      origLen,
      outStartIdx,
      outEndIdx,
      noteOutLen,
      maxAbsShift,
      avgShift,
      hasCustomCurve,
      hasTailVib,
      attackPct,
      isUneditedDSP,
      isFullyUnedited,
    };
  });

  // Gentle 28 Hz DC blocker to keep pitch swings completely free of sub-bass thumps
  const dcR = Math.exp((-2 * Math.PI * 28) / sr);

  for (let nIdx = 0; nIdx < noteMeta.length; nIdx++) {
    const m = noteMeta[nIdx];
    const { note, prevNote, nextNote, origStartIdx, origEndIdx, origLen, outStartIdx, outEndIdx, noteOutLen, maxAbsShift, avgShift, hasCustomCurve, attackPct, isUneditedDSP, isFullyUnedited } = m;
    if (origEndIdx <= origStartIdx || outStartIdx >= outLen || outEndIdx <= outStartIdx) continue;

    const prevMeta = nIdx > 0 ? noteMeta[nIdx - 1] : null;
    const nextMeta = nIdx < noteMeta.length - 1 ? noteMeta[nIdx + 1] : null;

    const touchPrev = Boolean(prevNote && Math.abs(note.start - prevNote.end) <= 0.004);
    const touchNext = Boolean(nextNote && Math.abs(nextNote.start - note.end) <= 0.004);
    const sameOrigPrev = Boolean(touchPrev && prevNote && Math.abs(note.origStart - prevNote.origEnd) <= 0.004);
    const sameOrigNext = Boolean(touchNext && nextNote && Math.abs(nextNote.origStart - note.origEnd) <= 0.004);

    // Bit-exact continuity across any split boundary when both sides are untouched audio!
    const exactBypassLeft = Boolean(sameOrigPrev && isFullyUnedited && prevMeta?.isFullyUnedited);
    const exactBypassRight = Boolean(sameOrigNext && isFullyUnedited && nextMeta?.isFullyUnedited);

    // For edited touching notes, extend render symmetrically so fade-out + fade-in truly overlap (wA + wB === 1.0)
    const maxSeamXfade = Math.round(sr * 0.005); // 5ms half-width -> 10ms silky crossfade
    const padLeft =
      touchPrev && !exactBypassLeft && sameOrigPrev
        ? Math.min(
            maxSeamXfade,
            outStartIdx,
            origStartIdx,
            Math.floor(noteOutLen * 0.25),
            Math.floor((prevMeta?.noteOutLen ?? 0) * 0.25)
          )
        : 0;
    const padRight =
      touchNext && !exactBypassRight && sameOrigNext
        ? Math.min(
            maxSeamXfade,
            outLen - outEndIdx,
            srcMono.length - origEndIdx,
            Math.floor(noteOutLen * 0.25),
            Math.floor((nextMeta?.noteOutLen ?? 0) * 0.25)
          )
        : 0;

    const effOrigStart = origStartIdx - padLeft;
    const effOrigEnd = origEndIdx + padRight;
    const effOrigLen = effOrigEnd - effOrigStart;
    const effOutStart = outStartIdx - padLeft;
    const effOutLen = noteOutLen + padLeft + padRight;

    const linearGain = dbToLinear(note.gainDb);
    const localBuf = new Float32Array(effOutLen);
    let avgInGrainRate = 1.0;

    if (isUneditedDSP) {
      // Bit-exact zero-distortion pass-through for untouched notes (and untouched gap/sibilant slices)
      for (let i = 0; i < effOutLen; i++) {
        const sIdx = effOrigStart + i;
        localBuf[i] = sIdx >= 0 && sIdx < srcMono.length ? srcMono[sIdx] : 0;
      }
    } else {
      const normBuf = new Float32Array(effOutLen);

      if (note.isSibilant || note.isGap) {
        renderWsolaNote(srcMono, localBuf, normBuf, effOrigStart, effOrigLen, effOutLen, sr, note, prevNote, nextNote);
      } else {
        const { marks, avgClarity } = buildPitchMarks(srcMono, effOrigStart, effOrigEnd, sr, note);

        if (marks.length >= 3 && avgClarity >= 0.34) {
          // True sub-sample formant-preserving TD-PSOLA synthesis
          let synPos = 0;
          let rateSum = 0;
          let grainCount = 0;
          let lastShift = avgShift;

          while (synPos < effOutLen) {
            const coreIdx = synPos - padLeft;
            const tNorm = noteOutLen > 1 ? clamp(coreIdx / (noteOutLen - 1), 0, 1) : 0;
            const sibAmt = sampleSibilantMask(note, tNorm);
            const rawShift = evaluateNotePitchOffset(note, tNorm, prevNote, nextNote) * (1 - sibAmt);
            // Smooth rapid frame-to-frame pitch jitter gently so shifts stay silky without stepping/stutter
            const semitoneShift = clamp(lastShift * 0.24 + rawShift * 0.76, -24, 24);
            lastShift = semitoneShift;
            const pitchRatio = Math.pow(2, semitoneShift / 12);

            const srcCenter = effOrigStart + (effOutLen > 1 ? synPos / (effOutLen - 1) : 0) * effOrigLen;
            const mIdx = findNearestMarkIndex(marks, srcCenter);
            const anaMark = marks[mIdx];
            const T0 = anaMark.period;

            // Exact target pitch period (locks frequency to < 0.5 cent even on large drags!)
            const T_syn = Math.max(10, T0 / pitchRatio);

            // Smooth continuous grain-rate & window-width transition across pitchRatio = 1.0
            // (eliminates subtle grain-width clicks when vibrato swings above & below target pitch!)
            const inGrainRate = pitchRatio < 0.8928 ? clamp(1.12 * pitchRatio, 0.48, 1.0) : 1.0;
            const overlapTrim = pitchRatio > 1.25 ? Math.pow(1.25 / pitchRatio, 0.22) : 1.0;
            const downFrac = clamp((1.0 - pitchRatio) / 0.14, 0, 1);
            const upHalf = clamp(T0 * overlapTrim, T_syn * 1.04, T0 * 1.06);
            const downHalf = T_syn * 1.05;
            const halfWin = upHalf * (1 - downFrac) + downHalf * downFrac;

            rateSum += inGrainRate;
            grainCount++;

            const iStart = Math.max(0, Math.ceil(synPos - halfWin));
            const iEnd = Math.min(effOutLen - 1, Math.floor(synPos + halfWin));
            const invHalfWin = 1 / Math.max(1, halfWin);

            for (let destIdx = iStart; destIdx <= iEnd; destIdx++) {
              const d = destIdx - synPos;
              const u = Math.abs(d) * invHalfWin;
              if (u >= 1) continue;
              const w = 0.5 * (1 + Math.cos(Math.PI * u));
              const srcIdx = anaMark.pos + d * inGrainRate;
              localBuf[destIdx] += sampleCubic(srcMono, srcIdx) * w;
              normBuf[destIdx] += w;
            }

            synPos += T_syn;
          }

          avgInGrainRate = grainCount > 0 ? rateSum / grainCount : 1.0;
        } else {
          // Breathy / raspy / low-periodicity voiced note → phase-locked WSOLA fallback
          renderWsolaNote(srcMono, localBuf, normBuf, effOrigStart, effOrigLen, effOutLen, sr, note, prevNote, nextNote);
        }
      }

      // Linear sum(win) normalization (NOT sqrt!) eliminates cyclic AM wobble & distortion
      for (let i = 0; i < effOutLen; i++) {
        const n = normBuf[i];
        if (n > 0.05) {
          localBuf[i] /= n;
        } else if (n > 1e-4) {
          localBuf[i] /= 0.05;
        }
      }

      // Gentle 28 Hz DC blocker keeps pitch swings & vibrato clean
      let dcX = 0;
      let dcY = 0;
      for (let i = 0; i < effOutLen; i++) {
        const x = localBuf[i];
        const y = x - dcX + dcR * dcY;
        dcX = x;
        dcY = y;
        localBuf[i] = y;
      }

      // Automatic formant compensation on large downward shifts + subtle warmth guard on huge upward shifts
      let autoFormantComp = 0;
      const isUnvoicedBlob = Boolean(note.isSibilant || note.isGap);
      if (!isUnvoicedBlob) {
        if (avgInGrainRate < 0.99) {
          autoFormantComp = clamp(-12 * Math.log2(avgInGrainRate) * 0.62, 0, 5.5);
        } else if (avgShift > 6.0) {
          autoFormantComp = clamp(-(avgShift - 6.0) * 0.14, -2.0, 0);
        }
      }

      const totalFormant = autoFormantComp + note.formantShift;
      if (!isUnvoicedBlob && Math.abs(totalFormant) >= 0.05) {
        applyFormantShiftInPlace(localBuf, sr, totalFormant);
      }

      // Gentle anti-grit low-pass when shifting far (>= 6 semitones) so high harmonics stay silky
      if (!isUnvoicedBlob && maxAbsShift >= 6.0) {
        const lpfHz = clamp(12800 - (maxAbsShift - 6.0) * 280, 8200, 12800);
        applyBiquadShelfInPlace(localBuf, sr, lpfHz, 0, 'lowpass');
      }
    }

    // Separate left/right fade widths:
    // - 0 on exact bypassed split seams (100% bit-exact!)
    // - 2 * pad on overlapping edited split seams (complementary raised cosine: wA + wB === 1.0!)
    // - smooth raised-cosine envelope on open boundaries (min 4ms)
    const defaultFade = Math.max(
      Math.round(sr * 0.004),
      Math.min(Math.floor(noteOutLen * 0.25), Math.round((note.transitionMs / 1000) * sr))
    );
    const fadeInSamples = exactBypassLeft ? 0 : padLeft > 0 ? padLeft * 2 : defaultFade;
    const fadeOutSamples = exactBypassRight ? 0 : padRight > 0 ? padRight * 2 : defaultFade;
    const applyAttackShape = Math.abs(attackPct - 100) >= 6;
    const attackSamples = Math.round(sr * 0.045);

    for (let i = 0; i < effOutLen; i++) {
      let env = 1;
      if (fadeInSamples > 0 && i < fadeInSamples) {
        env = 0.5 * (1 - Math.cos((Math.PI * i) / fadeInSamples));
      } else if (fadeOutSamples > 0 && i > effOutLen - fadeOutSamples) {
        env = 0.5 * (1 - Math.cos((Math.PI * (effOutLen - i)) / fadeOutSamples));
      }
      const coreI = i - padLeft;
      let attackGain = 1;
      if (applyAttackShape && coreI >= 0 && coreI < attackSamples) {
        const atkEnv = 1 - coreI / attackSamples;
        const atkDb = ((attackPct - 100) / 100) * 6 * atkEnv * atkEnv;
        attackGain = dbToLinear(atkDb);
      }
      const tNorm = noteOutLen > 1 ? clamp(coreI / (noteOutLen - 1), 0, 1) : 0;
      const sibAmt = sampleSibilantMask(note, tNorm);
      const sibGain =
        sibAmt > 0.001 && Math.abs(note.sibilantGainDb ?? 0) > 0.01
          ? dbToLinear((note.sibilantGainDb ?? 0) * sibAmt)
          : 1;
      const vibAmp = !note.isSibilant && !note.isGap && !hasCustomCurve ? evaluateVibratoAmpMod(note, tNorm) : 1;
      const dest = effOutStart + i;
      if (dest >= 0 && dest < outLen) {
        out[dest] += localBuf[i] * linearGain * sibGain * attackGain * env * vibAmp;
      }
    }
  }

  // Gentle soft-knee tanh ceiling limiter to prevent digital clipping after boosts
  for (let i = 0; i < outLen; i++) {
    const x = out[i];
    if (!Number.isFinite(x)) {
      out[i] = 0;
    } else if (x > 0.94) {
      out[i] = 0.94 + 0.06 * Math.tanh((x - 0.94) / 0.06);
    } else if (x < -0.94) {
      out[i] = -0.94 + 0.06 * Math.tanh((x + 0.94) / 0.06);
    }
  }

  return outBuffer;
}

/**
 * Encode an AudioBuffer into a downloadable 16-bit or 24-bit PCM WAV Blob (100% offline).
 */
export function encodeAudioBufferToWav(
  buffer: AudioBuffer,
  bitDepth: 16 | 24 = 24
): Blob {
  const numChannels = buffer.numberOfChannels;
  const sampleRate = buffer.sampleRate;
  const length = buffer.length;
  const bytesPerSample = bitDepth / 8;
  const blockAlign = numChannels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataSize = length * blockAlign;
  const arrayBuffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(arrayBuffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitDepth, true);
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  const channels: Float32Array[] = [];
  for (let ch = 0; ch < numChannels; ch++) {
    channels.push(buffer.getChannelData(ch));
  }

  let offset = 44;
  for (let i = 0; i < length; i++) {
    for (let ch = 0; ch < numChannels; ch++) {
      const s = clamp(channels[ch][i], -1, 1);
      if (bitDepth === 16) {
        const val = s < 0 ? s * 0x8000 : s * 0x7fff;
        view.setInt16(offset, val, true);
        offset += 2;
      } else {
        const intVal = Math.round(s < 0 ? s * 0x800000 : s * 0x7fffff);
        view.setUint8(offset, intVal & 0xff);
        view.setUint8(offset + 1, (intVal >> 8) & 0xff);
        view.setUint8(offset + 2, (intVal >> 16) & 0xff);
        offset += 3;
      }
    }
  }

  return new Blob([arrayBuffer], { type: 'audio/wav' });
}

/**
 * Audition a short warm reference tone (used when clicking piano keys or dragging notes).
 */
export function playReferenceTone(
  ctx: AudioContext,
  midi: number,
  durationSec = 0.28,
  volume = 0.16
) {
  const now = ctx.currentTime;
  const freq = 440 * Math.pow(2, (midi - 69) / 12);
  const osc = ctx.createOscillator();
  const sub = ctx.createOscillator();
  const gain = ctx.createGain();
  const filter = ctx.createBiquadFilter();

  osc.type = 'triangle';
  osc.frequency.setValueAtTime(freq, now);
  sub.type = 'sine';
  sub.frequency.setValueAtTime(freq * 2, now);

  filter.type = 'lowpass';
  filter.frequency.setValueAtTime(Math.min(2800, freq * 5), now);

  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(volume, now + 0.015);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + durationSec);

  const subGain = ctx.createGain();
  subGain.gain.value = 0.22;

  osc.connect(filter);
  sub.connect(subGain);
  subGain.connect(filter);
  filter.connect(gain);
  gain.connect(ctx.destination);

  osc.start(now);
  sub.start(now);
  osc.stop(now + durationSec + 0.02);
  sub.stop(now + durationSec + 0.02);
}

export interface SustainedToneHandle {
  setMidi: (midi: number) => void;
  stop: () => void;
}

/**
 * Starts a warm sustained reference tone that plays while the user holds a note
 * and cuts cleanly on release.
 */
export function startSustainedReferenceTone(
  ctx: AudioContext,
  midi: number,
  volume = 0.14
): SustainedToneHandle {
  const now = ctx.currentTime;
  const freq = 440 * Math.pow(2, (midi - 69) / 12);
  const osc = ctx.createOscillator();
  const sub = ctx.createOscillator();
  const subGain = ctx.createGain();
  const filter = ctx.createBiquadFilter();
  const gain = ctx.createGain();

  osc.type = 'triangle';
  osc.frequency.setValueAtTime(freq, now);
  sub.type = 'sine';
  sub.frequency.setValueAtTime(freq * 2, now);
  subGain.gain.value = 0.22;

  filter.type = 'lowpass';
  filter.frequency.setValueAtTime(Math.min(2800, freq * 5), now);

  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.linearRampToValueAtTime(volume, now + 0.02);

  osc.connect(filter);
  sub.connect(subGain);
  subGain.connect(filter);
  filter.connect(gain);
  gain.connect(ctx.destination);

  osc.start(now);
  sub.start(now);

  let stopped = false;
  return {
    setMidi: (nextMidi: number) => {
      if (stopped) return;
      const t = ctx.currentTime;
      const f = 440 * Math.pow(2, (nextMidi - 69) / 12);
      osc.frequency.setTargetAtTime(f, t, 0.015);
      sub.frequency.setTargetAtTime(f * 2, t, 0.015);
      filter.frequency.setTargetAtTime(Math.min(2800, f * 5), t, 0.02);
    },
    stop: () => {
      if (stopped) return;
      stopped = true;
      const t = ctx.currentTime;
      try {
        gain.gain.cancelScheduledValues(t);
        gain.gain.setValueAtTime(Math.max(0.0001, gain.gain.value), t);
        gain.gain.linearRampToValueAtTime(0.0001, t + 0.025);
        osc.stop(t + 0.03);
        sub.stop(t + 0.03);
      } catch {
        // Already stopped
      }
    },
  };
}

