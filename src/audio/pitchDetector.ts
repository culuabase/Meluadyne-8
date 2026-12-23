import { AnalysisOptions, AudioAnalysisResult, PitchContourPoint, PitchNote } from '../types/pitch';
import { freqToMidi, MIDI_MAX, MIDI_MIN } from '../utils/musicTheory';

interface FramePitch {
  time: number;
  freq: number;
  midi: number;
  rms: number;
  confidence: number;
  zcr: number;
}

/**
 * Downmix any AudioBuffer to a mono Float32Array.
 */
export function extractMonoChannel(buffer: AudioBuffer): Float32Array {
  const { numberOfChannels, length } = buffer;
  if (numberOfChannels === 1) {
    return new Float32Array(buffer.getChannelData(0));
  }
  const mono = new Float32Array(length);
  for (let ch = 0; ch < numberOfChannels; ch++) {
    const data = buffer.getChannelData(ch);
    for (let i = 0; i < length; i++) {
      mono[i] += data[i];
    }
  }
  const inv = 1 / numberOfChannels;
  for (let i = 0; i < length; i++) {
    mono[i] *= inv;
  }
  return mono;
}

/**
 * Real YIN pitch estimation for a single frame (zero external dependencies).
 */
function detectYinPitch(
  samples: Float32Array,
  startOffset: number,
  windowSize: number,
  sampleRate: number,
  minFreq = 75,
  maxFreq = 1050,
  threshold = 0.16
): { freq: number; confidence: number } {
  const minLag = Math.max(2, Math.floor(sampleRate / maxFreq));
  const maxLag = Math.min(Math.floor(windowSize / 2) - 1, Math.floor(sampleRate / minFreq));
  if (maxLag <= minLag) return { freq: 0, confidence: 0 };

  const diff = new Float32Array(maxLag + 1);
  const cmndf = new Float32Array(maxLag + 1);
  cmndf[0] = 1;

  // Step 1: Squared difference function (decimated lightly for speed at high sample rates)
  const stride = sampleRate > 32000 ? 2 : 1;
  let runningSum = 0;
  for (let tau = 1; tau <= maxLag; tau++) {
    let sum = 0;
    const limit = windowSize - tau;
    for (let i = 0; i < limit; i += stride) {
      const idx = startOffset + i;
      const d = samples[idx] - samples[idx + tau];
      sum += d * d;
    }
    diff[tau] = sum;
    runningSum += sum;
    cmndf[tau] = runningSum > 1e-12 ? (sum * tau) / runningSum : 1;
  }

  // Step 2: Absolute threshold search for first local dip below threshold
  let tauEstimate = -1;
  let globalMinTau = minLag;
  let globalMinVal = cmndf[minLag];

  for (let tau = minLag; tau <= maxLag; tau++) {
    if (cmndf[tau] < globalMinVal) {
      globalMinVal = cmndf[tau];
      globalMinTau = tau;
    }
    if (cmndf[tau] < threshold) {
      while (tau + 1 <= maxLag && cmndf[tau + 1] < cmndf[tau]) {
        tau++;
      }
      tauEstimate = tau;
      break;
    }
  }

  if (tauEstimate === -1) {
    if (globalMinVal < 0.45) {
      tauEstimate = globalMinTau;
    } else {
      return { freq: 0, confidence: Math.max(0, 1 - globalMinVal) };
    }
  }

  // Step 3: Parabolic interpolation for sub-sample frequency precision
  let refinedTau = tauEstimate;
  if (tauEstimate > 0 && tauEstimate < maxLag) {
    const s0 = cmndf[tauEstimate - 1];
    const s1 = cmndf[tauEstimate];
    const s2 = cmndf[tauEstimate + 1];
    const denom = 2 * (2 * s1 - s2 - s0);
    if (Math.abs(denom) > 1e-8) {
      refinedTau = tauEstimate + (s2 - s0) / denom;
    }
  }

  const freq = refinedTau > 0 ? sampleRate / refinedTau : 0;
  const confidence = Math.max(0, Math.min(1, 1 - cmndf[tauEstimate]));
  return { freq, confidence };
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function buildWaveformPeaks(
  samples: Float32Array,
  sampleRate: number,
  startSec: number,
  endSec: number,
  buckets: number
): number[] {
  const startIdx = Math.max(0, Math.floor(startSec * sampleRate));
  const endIdx = Math.min(samples.length, Math.floor(endSec * sampleRate));
  const len = Math.max(1, endIdx - startIdx);
  const peaks: number[] = new Array(buckets);
  const step = len / buckets;

  for (let b = 0; b < buckets; b++) {
    const bStart = startIdx + Math.floor(b * step);
    const bEnd = Math.min(endIdx, startIdx + Math.ceil((b + 1) * step));
    let maxAbs = 0;
    for (let i = bStart; i < bEnd; i++) {
      const v = Math.abs(samples[i]);
      if (v > maxAbs) maxAbs = v;
    }
    peaks[b] = maxAbs;
  }
  return peaks;
}

/**
 * Computes PitchNote contour + waveform peaks for any note slice (also used when splitting a note).
 */
export function recomputeNoteSlice(
  sourceNote: PitchNote,
  splitOrigTime: number,
  _samples: Float32Array,
  _sampleRate: number
): [PitchNote, PitchNote] {
  const ratio =
    (splitOrigTime - sourceNote.origStart) / Math.max(0.001, sourceNote.origEnd - sourceNote.origStart);
  const clampedRatio = Math.max(0.08, Math.min(0.92, ratio));
  const clampedOrigSplit =
    sourceNote.origStart + (sourceNote.origEnd - sourceNote.origStart) * clampedRatio;
  const splitTimelineTime = sourceNote.start + (sourceNote.end - sourceNote.start) * clampedRatio;

  const sampleContourAt = (t: number): { origDelta: number; amp: number } => {
    const c = sourceNote.contour;
    if (!c || c.length === 0) return { origDelta: 0, amp: 0.6 };
    if (t <= c[0].t) return { origDelta: c[0].origDelta, amp: c[0].amp };
    if (t >= c[c.length - 1].t) {
      return { origDelta: c[c.length - 1].origDelta, amp: c[c.length - 1].amp };
    }
    for (let i = 0; i + 1 < c.length; i++) {
      if (t >= c[i].t && t <= c[i + 1].t) {
        const frac = (t - c[i].t) / Math.max(1e-6, c[i + 1].t - c[i].t);
        return {
          origDelta: c[i].origDelta + (c[i + 1].origDelta - c[i].origDelta) * frac,
          amp: c[i].amp + (c[i + 1].amp - c[i].amp) * frac,
        };
      }
    }
    return { origDelta: c[c.length - 1].origDelta, amp: c[c.length - 1].amp };
  };

  const slicePeaks = (tStart: number, tEnd: number, buckets: number): number[] => {
    const src = sourceNote.waveformPeaks;
    if (!src || src.length === 0) return new Array(buckets).fill(0.6);
    if (src.length === 1) return new Array(buckets).fill(src[0]);
    const out: number[] = new Array(buckets);
    for (let b = 0; b < buckets; b++) {
      const u = buckets > 1 ? b / (buckets - 1) : 0;
      const t = tStart + (tEnd - tStart) * u;
      const fIdx = Math.max(0, Math.min(src.length - 1, t * (src.length - 1)));
      const i0 = Math.floor(fIdx);
      const i1 = Math.min(src.length - 1, i0 + 1);
      const frac = fIdx - i0;
      out[b] = src[i0] * (1 - frac) + src[i1] * frac;
    }
    return out;
  };

  const boundaryPt = sampleContourAt(clampedRatio);

  const makeHalf = (isLeft: boolean): PitchNote => {
    const origStart = isLeft ? sourceNote.origStart : clampedOrigSplit;
    const origEnd = isLeft ? clampedOrigSplit : sourceNote.origEnd;
    const start = isLeft ? sourceNote.start : splitTimelineTime;
    const end = isLeft ? splitTimelineTime : sourceNote.end;
    const span = isLeft ? clampedRatio : 1 - clampedRatio;

    const rawFiltered = sourceNote.contour
      .filter((pt) => (isLeft ? pt.t < clampedRatio : pt.t > clampedRatio))
      .map((pt) => ({
        t: isLeft ? pt.t / span : (pt.t - clampedRatio) / span,
        origDelta: pt.origDelta,
        amp: pt.amp,
      }));

    if (isLeft) {
      rawFiltered.push({ t: 1, origDelta: boundaryPt.origDelta, amp: boundaryPt.amp });
    } else {
      rawFiltered.unshift({ t: 0, origDelta: boundaryPt.origDelta, amp: boundaryPt.amp });
    }

    // Amplitude-weighted pitch center so blobs snap decisively to the dominant pitch curve inside the slice
    let wSum = 0;
    let dSum = 0;
    for (const p of rawFiltered) {
      const w = Math.max(0.15, p.amp * p.amp);
      wSum += w;
      dSum += p.origDelta * w;
    }
    const avgDelta = wSum > 0 ? dSum / wSum : 0;

    const origMidi = sourceNote.origMidi + avgDelta;
    const normalizedContour: PitchContourPoint[] =
      rawFiltered.length >= 2
        ? rawFiltered.map((p) => ({
            t: p.t,
            origDelta: Math.max(-18.0, Math.min(18.0, p.origDelta - avgDelta)),
            amp: p.amp,
          }))
        : [
            { t: 0, origDelta: 0, amp: 0.6 },
            { t: 1, origDelta: 0, amp: 0.6 },
          ];

    const buckets = Math.max(16, Math.min(72, Math.round((end - start) * 70)));
    const waveformPeaks = isLeft
      ? slicePeaks(0, clampedRatio, buckets)
      : slicePeaks(clampedRatio, 1, buckets);

    let customCurve = undefined;
    if (sourceNote.customCurve && sourceNote.customCurve.length >= 2) {
      const sorted = [...sourceNote.customCurve].sort((a, b) => a.t - b.t);
      const t0 = isLeft ? 0 : clampedRatio;
      const t1 = isLeft ? clampedRatio : 1;
      const cSpan = Math.max(0.01, t1 - t0);
      const evalCos = (tNorm: number): number | null => {
        if (tNorm < sorted[0].t || tNorm > sorted[sorted.length - 1].t) return null;
        for (let i = 0; i < sorted.length - 1; i++) {
          const a = sorted[i];
          const b = sorted[i + 1];
          if (tNorm >= a.t && tNorm <= b.t) {
            const u = (tNorm - a.t) / Math.max(1e-5, b.t - a.t);
            const s = 0.5 - 0.5 * Math.cos(u * Math.PI);
            return a.offset + (b.offset - a.offset) * s;
          }
        }
        return sorted[sorted.length - 1].offset;
      };
      const sliced: Array<{ t: number; offset: number }> = [];
      const b0 = evalCos(t0);
      const b1 = evalCos(t1);
      if (b0 !== null) {
        sliced.push({ t: 0, offset: Number(Math.max(-6, Math.min(6, b0 - avgDelta)).toFixed(3)) });
      }
      for (const nd of sorted) {
        if (nd.t <= t0 + 0.005 || nd.t >= t1 - 0.005) continue;
        const nt = Math.max(0, Math.min(1, (nd.t - t0) / cSpan));
        sliced.push({
          t: Number(nt.toFixed(4)),
          offset: Number(Math.max(-6, Math.min(6, nd.offset - avgDelta)).toFixed(3)),
        });
      }
      if (b1 !== null) {
        sliced.push({ t: 1, offset: Number(Math.max(-6, Math.min(6, b1 - avgDelta)).toFixed(3)) });
      }
      if (sliced.length >= 2) customCurve = sliced;
    }

    let sibilantMask: number[] | undefined = undefined;
    if (sourceNote.sibilantMask && sourceNote.sibilantMask.length > 0) {
      const srcM = sourceNote.sibilantMask;
      const t0 = isLeft ? 0 : clampedRatio;
      const t1 = isLeft ? clampedRatio : 1;
      sibilantMask = new Array<number>(buckets);
      for (let b = 0; b < buckets; b++) {
        const u = buckets > 1 ? b / (buckets - 1) : 0;
        const t = t0 + (t1 - t0) * u;
        const fIdx = Math.max(0, Math.min(srcM.length - 1, t * (srcM.length - 1)));
        const i0 = Math.floor(fIdx);
        const i1 = Math.min(srcM.length - 1, i0 + 1);
        const frac = fIdx - i0;
        sibilantMask[b] = srcM[i0] * (1 - frac) + srcM[i1] * frac;
      }
    }

    return {
      ...sourceNote,
      id: `${sourceNote.id}_${isLeft ? 'a' : 'b'}_${Math.floor(Math.random() * 10000)}`,
      origStart,
      origEnd,
      start,
      end,
      origMidi,
      targetMidi: sourceNote.targetMidi + avgDelta,
      contour: normalizedContour,
      waveformPeaks,
      sibilantMask,
      customCurve,
    };
  };

  return [makeHalf(true), makeHalf(false)];
}

/**
 * Melodyne-style non-destructive note separation boundary drag:
 * Moves ONLY the cut point between two adjacent notes while recomputing both blobs'
 * pitch centers & contours from their combined immutable snapshot so they jump smoothly
 * along the pitch curve with ZERO change to the underlying audio.
 */
export function resliceAdjacentNotes(
  leftInit: PitchNote,
  rightInit: PitchNote,
  requestedTimelineSplit: number,
  minNoteDur = 0.04
): [PitchNote, PitchNote] {
  const totalStart = Math.min(leftInit.start, rightInit.start);
  const totalEnd = Math.max(leftInit.end, rightInit.end);
  const totalSpan = Math.max(0.01, totalEnd - totalStart);
  const safeMin = Math.min(minNoteDur, totalSpan * 0.4);
  const splitTime = Math.max(totalStart + safeMin, Math.min(totalEnd - safeMin, requestedTimelineSplit));

  const oldSplit = (leftInit.end + rightInit.start) * 0.5;
  const oldOrigSplit = (leftInit.origEnd + rightInit.origStart) * 0.5;

  // Piecewise linear mapping from timeline cut to source audio cut:
  // If neither note is time-stretched, origStart===start & origEnd===end so splitOrig===splitTime exactly.
  let splitOrig: number;
  if (splitTime <= oldSplit) {
    const u = Math.max(0, Math.min(1, (splitTime - leftInit.start) / Math.max(1e-5, oldSplit - leftInit.start)));
    splitOrig = leftInit.origStart + u * (oldOrigSplit - leftInit.origStart);
  } else {
    const u = Math.max(0, Math.min(1, (splitTime - oldSplit) / Math.max(1e-5, rightInit.end - oldSplit)));
    splitOrig = oldOrigSplit + u * (rightInit.origEnd - oldOrigSplit);
  }

  // If either side is a neutral gap blob, slide ONLY the shared boundary cleanly without mixing
  // the gap's dummy lane MIDI into the voiced/sibilant note's pitch or contour.
  if (Boolean(leftInit.isGap) !== Boolean(rightInit.isGap)) {
    const makeGapEdgePeaks = (n: PitchNote, targetDur: number): number[] => {
      const buckets = Math.max(12, Math.min(64, Math.round(targetDur * 48)));
      const src = n.waveformPeaks && n.waveformPeaks.length > 0 ? n.waveformPeaks : [0.28];
      return Array.from({ length: buckets }, (_, i) => {
        const u = buckets > 1 ? i / (buckets - 1) : 0;
        const f = u * (src.length - 1);
        const i0 = Math.floor(f);
        const i1 = Math.min(src.length - 1, i0 + 1);
        return src[i0] * (1 - (f - i0)) + src[i1] * (f - i0);
      });
    };
    const nextLeft: PitchNote = {
      ...leftInit,
      end: splitTime,
      origEnd: splitOrig,
      waveformPeaks: makeGapEdgePeaks(leftInit, Math.max(0.01, splitTime - leftInit.start)),
    };
    const nextRight: PitchNote = {
      ...rightInit,
      start: splitTime,
      origStart: splitOrig,
      waveformPeaks: makeGapEdgePeaks(rightInit, Math.max(0.01, rightInit.end - splitTime)),
    };
    return [nextLeft, nextRight];
  }

  const ratio = Math.max(0.001, Math.min(0.999, (splitTime - totalStart) / totalSpan));
  const durL = Math.max(0.005, leftInit.end - leftInit.start);
  const durR = Math.max(0.005, rightInit.end - rightInit.start);
  const leftEndFrac = Math.max(0.001, Math.min(0.999, (leftInit.end - totalStart) / totalSpan));
  const rightStartFrac = Math.max(0.001, Math.min(0.999, (rightInit.start - totalStart) / totalSpan));

  // Build combined contour in absolute MIDI so the pitch curve stays rock-solid while dragging!
  const absContour: Array<{ t: number; midi: number; amp: number }> = [];
  const pushHalfContour = (n: PitchNote, t0: number, dur: number) => {
    const src = n.contour && n.contour.length > 0
      ? n.contour
      : [{ t: 0, origDelta: 0, amp: 0.6 }, { t: 1, origDelta: 0, amp: 0.6 }];
    for (const p of src) {
      const nt = (t0 - totalStart + p.t * dur) / totalSpan;
      const midi = n.origMidi + p.origDelta;
      if (absContour.length === 0 || nt > absContour[absContour.length - 1].t + 1e-4) {
        absContour.push({ t: nt, midi, amp: p.amp });
      }
    }
  };
  pushHalfContour(leftInit, leftInit.start, durL);
  pushHalfContour(rightInit, rightInit.start, durR);
  absContour.sort((a, b) => a.t - b.t);

  const sampleAbsContour = (tNorm: number): { midi: number; amp: number } => {
    if (absContour.length === 0) return { midi: leftInit.origMidi, amp: 0.6 };
    if (tNorm <= absContour[0].t) return { midi: absContour[0].midi, amp: absContour[0].amp };
    if (tNorm >= absContour[absContour.length - 1].t) {
      const last = absContour[absContour.length - 1];
      return { midi: last.midi, amp: last.amp };
    }
    for (let i = 0; i + 1 < absContour.length; i++) {
      const a = absContour[i];
      const b = absContour[i + 1];
      if (tNorm >= a.t && tNorm <= b.t) {
        const u = (tNorm - a.t) / Math.max(1e-6, b.t - a.t);
        return { midi: a.midi + (b.midi - a.midi) * u, amp: a.amp + (b.amp - a.amp) * u };
      }
    }
    const last = absContour[absContour.length - 1];
    return { midi: last.midi, amp: last.amp };
  };

  // Helper to resample a combined array (peaks or sibilantMask) across [t0..t1]
  const sampleCombinedSeries = (
    lArr: number[] | undefined,
    rArr: number[] | undefined,
    fillL: number,
    fillR: number,
    t0: number,
    t1: number,
    buckets: number
  ): number[] => {
    const evalAt = (tNorm: number): number => {
      if (tNorm <= leftEndFrac) {
        if (!lArr || lArr.length === 0) return fillL;
        if (lArr.length === 1) return lArr[0];
        const u = Math.max(0, Math.min(1, tNorm / leftEndFrac));
        const idx = u * (lArr.length - 1);
        const i0 = Math.floor(idx);
        const i1 = Math.min(lArr.length - 1, i0 + 1);
        return lArr[i0] * (1 - (idx - i0)) + lArr[i1] * (idx - i0);
      }
      if (tNorm >= rightStartFrac) {
        if (!rArr || rArr.length === 0) return fillR;
        if (rArr.length === 1) return rArr[0];
        const u = Math.max(0, Math.min(1, (tNorm - rightStartFrac) / Math.max(1e-4, 1 - rightStartFrac)));
        const idx = u * (rArr.length - 1);
        const i0 = Math.floor(idx);
        const i1 = Math.min(rArr.length - 1, i0 + 1);
        return rArr[i0] * (1 - (idx - i0)) + rArr[i1] * (idx - i0);
      }
      return 0;
    };
    const out = new Array<number>(buckets);
    for (let b = 0; b < buckets; b++) {
      const u = buckets > 1 ? b / (buckets - 1) : 0;
      out[b] = evalAt(t0 + (t1 - t0) * u);
    }
    return out;
  };

  // Build combined customCurve in absolute MIDI if either side has one
  let absCustom: Array<{ t: number; midi: number }> | null = null;
  if (
    (leftInit.customCurve && leftInit.customCurve.length >= 2) ||
    (rightInit.customCurve && rightInit.customCurve.length >= 2)
  ) {
    absCustom = [];
    if (leftInit.customCurve && leftInit.customCurve.length >= 2) {
      for (const nd of leftInit.customCurve) {
        absCustom.push({
          t: (leftInit.start - totalStart + nd.t * durL) / totalSpan,
          midi: leftInit.targetMidi + nd.offset,
        });
      }
    }
    if (rightInit.customCurve && rightInit.customCurve.length >= 2) {
      for (const nd of rightInit.customCurve) {
        absCustom.push({
          t: (rightInit.start - totalStart + nd.t * durR) / totalSpan,
          midi: rightInit.targetMidi + nd.offset,
        });
      }
    }
    absCustom.sort((a, b) => a.t - b.t);
  }

  const boundarySample = sampleAbsContour(ratio);
  const leftPitchShift = leftInit.targetMidi - leftInit.origMidi;
  const rightPitchShift = rightInit.targetMidi - rightInit.origMidi;
  const hasAnyMask =
    Boolean(leftInit.sibilantMask && leftInit.sibilantMask.length > 0) ||
    Boolean(rightInit.sibilantMask && rightInit.sibilantMask.length > 0);

  const buildSide = (isLeft: boolean): PitchNote => {
    const base = isLeft ? leftInit : rightInit;
    const shift = isLeft ? leftPitchShift : rightPitchShift;
    const t0 = isLeft ? 0 : ratio;
    const t1 = isLeft ? ratio : 1;
    const sideSpan = Math.max(1e-4, t1 - t0);
    const start = isLeft ? totalStart : splitTime;
    const end = isLeft ? splitTime : totalEnd;
    const origStart = isLeft ? leftInit.origStart : splitOrig;
    const origEnd = isLeft ? splitOrig : rightInit.origEnd;

    const slicedAbs = absContour
      .filter((p) => (isLeft ? p.t < ratio - 1e-4 : p.t > ratio + 1e-4))
      .map((p) => ({
        t: (p.t - t0) / sideSpan,
        midi: p.midi,
        amp: p.amp,
      }));
    if (isLeft) {
      slicedAbs.push({ t: 1, midi: boundarySample.midi, amp: boundarySample.amp });
      if (slicedAbs.length === 1 || slicedAbs[0].t > 0.001) {
        const s0 = sampleAbsContour(0);
        slicedAbs.unshift({ t: 0, midi: s0.midi, amp: s0.amp });
      }
    } else {
      slicedAbs.unshift({ t: 0, midi: boundarySample.midi, amp: boundarySample.amp });
      if (slicedAbs.length === 1 || slicedAbs[slicedAbs.length - 1].t < 0.999) {
        const s1 = sampleAbsContour(1);
        slicedAbs.push({ t: 1, midi: s1.midi, amp: s1.amp });
      }
    }

    // Amplitude-weighted pitch center: jumps cleanly onto the slice's dominant pitch curve!
    let wSum = 0;
    let mSum = 0;
    for (const p of slicedAbs) {
      const w = Math.max(0.15, p.amp * p.amp);
      wSum += w;
      mSum += p.midi * w;
    }
    const newOrigMidi = wSum > 0 ? mSum / wSum : base.origMidi;
    const newTargetMidi = newOrigMidi + shift;

    const contour: PitchContourPoint[] = slicedAbs.map((p) => ({
      t: Math.max(0, Math.min(1, p.t)),
      origDelta: Math.max(-18.0, Math.min(18.0, p.midi - newOrigMidi)),
      amp: p.amp,
    }));

    const buckets = Math.max(16, Math.min(72, Math.round((end - start) * 70)));
    const waveformPeaks = sampleCombinedSeries(
      leftInit.waveformPeaks,
      rightInit.waveformPeaks,
      0.2,
      0.2,
      t0,
      t1,
      buckets
    );
    const sibilantMask = hasAnyMask
      ? sampleCombinedSeries(
          leftInit.sibilantMask,
          rightInit.sibilantMask,
          leftInit.isSibilant ? 1 : 0,
          rightInit.isSibilant ? 1 : 0,
          t0,
          t1,
          buckets
        )
      : undefined;

    let customCurve = undefined;
    if (absCustom && absCustom.length >= 2) {
      const slicedC = absCustom
        .filter((nd) => nd.t >= t0 + 0.002 && nd.t <= t1 - 0.002)
        .map((nd) => ({
          t: Number(Math.max(0, Math.min(1, (nd.t - t0) / sideSpan)).toFixed(4)),
          offset: Number(Math.max(-6, Math.min(6, nd.midi - newTargetMidi)).toFixed(3)),
        }));
      if (slicedC.length >= 2) customCurve = slicedC;
    }

    return {
      ...base,
      start,
      end,
      origStart,
      origEnd,
      origMidi: newOrigMidi,
      targetMidi: newTargetMidi,
      contour,
      waveformPeaks,
      sibilantMask,
      customCurve,
    };
  };

  return [buildSide(true), buildSide(false)];
}

/**
 * Full offline monophonic vocal analysis producing Melodyne-style note blobs.
 */
export function analyzeMonoSamples(
  mono: Float32Array,
  sampleRate: number,
  duration: number,
  onProgress?: (pct: number) => void,
  options?: AnalysisOptions
): AudioAnalysisResult {
  const sep = Math.max(0, Math.min(100, options?.separationSensitivity ?? 50));
  const sNorm = (sep - 50) / 50; // -1 = keep wide vibrato/trills merged, 0 = default, +1 = tighter separation

  // 1. Pre-filtering strictly on analysis buffers (NEVER alters playback audio!):
  //    60 Hz HPF removes DC/rumble; 1350 Hz 2-pole Butterworth LPF removes sibilance & upper harmonics causing +12st spikes.
  const nLen = mono.length;
  const hp = new Float32Array(nLen);
  const hpR = Math.exp((-2 * Math.PI * 60) / sampleRate);
  let prevIn = nLen > 0 ? mono[0] : 0;
  let prevOut = 0;
  for (let i = 0; i < nLen; i++) {
    const x = Number.isFinite(mono[i]) ? mono[i] : 0;
    const y = x - prevIn + hpR * prevOut;
    prevIn = x;
    prevOut = y;
    hp[i] = y;
  }

  const lpCutoff = Math.min(1100, sampleRate * 0.22);
  const w0 = (2 * Math.PI * lpCutoff) / sampleRate;
  const cosW = Math.cos(w0);
  const alphaLP = Math.sin(w0) / (2 * 0.70710678);
  const a0 = 1 + alphaLP;
  const b0 = ((1 - cosW) * 0.5) / a0;
  const b1 = (1 - cosW) / a0;
  const b2 = b0;
  const a1 = (-2 * cosW) / a0;
  const a2 = (1 - alphaLP) / a0;

  const clean = new Float32Array(nLen);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < nLen; i++) {
    const x0 = hp[i];
    const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = x0;
    y2 = y1; y1 = y0;
    clean[i] = y0;
  }
  x1 = x2 = y1 = y2 = 0;
  for (let i = 0; i < nLen; i++) {
    const x0 = clean[i];
    const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = x0;
    y2 = y1; y1 = y0;
    clean[i] = y0;
  }

  // Analysis-only 2-pole 2800 Hz Butterworth HPF for Melodyne 5 sibilant/breath detection
  const hfCutoff = Math.min(2800, sampleRate * 0.42);
  const wH = (2 * Math.PI * hfCutoff) / sampleRate;
  const cosH = Math.cos(wH);
  const alphaHP = Math.sin(wH) / (2 * 0.70710678);
  const ha0 = 1 + alphaHP;
  const hb0 = ((1 + cosH) * 0.5) / ha0;
  const hb1 = -(1 + cosH) / ha0;
  const hb2 = hb0;
  const ha1 = (-2 * cosH) / ha0;
  const ha2 = (1 - alphaHP) / ha0;

  const hf = new Float32Array(nLen);
  x1 = x2 = y1 = y2 = 0;
  for (let i = 0; i < nLen; i++) {
    const x0 = hp[i];
    const y0 = hb0 * x0 + hb1 * x1 + hb2 * x2 - ha1 * y1 - ha2 * y2;
    x2 = x1; x1 = x0;
    y2 = y1; y1 = y0;
    hf[i] = y0;
  }

  const hopSize = Math.max(64, Math.round(sampleRate * 0.005));
  const windowSize = Math.min(2400, Math.max(1024, Math.round(sampleRate * 0.04)));
  const minLag = Math.max(2, Math.floor(sampleRate / 1050));
  const maxLag = Math.min(Math.floor(windowSize / 2) - 1, Math.floor(sampleRate / 72));
  const corrWin = Math.floor(windowSize / 2);
  const stride = sampleRate > 64000 ? 4 : sampleRate > 32000 ? 2 : 1;
  const MAX_CAND = 4;

  interface Cand {
    midi: number;
    clarity: number;
  }
  interface TrackFrame extends FramePitch {
    lpRms: number;
    hfRms: number;
    maxClarity: number;
    cands: Cand[];
  }

  const frames: TrackFrame[] = [];
  const activeRms: number[] = [];
  let maxRms = 0;

  for (let offset = 0; offset + windowSize < nLen; offset += hopSize) {
    let sumSqHp = 0;
    let sumSqLp = 0;
    let sumSqHf = 0;
    let zcrCount = 0;
    let prev = hp[offset];
    for (let i = 0; i < windowSize; i++) {
      const sh = hp[offset + i];
      const sl = clean[offset + i];
      const sf = hf[offset + i];
      sumSqHp += sh * sh;
      sumSqLp += sl * sl;
      sumSqHf += sf * sf;
      if ((sh >= 0 && prev < 0) || (sh < 0 && prev >= 0)) zcrCount++;
      prev = sh;
    }
    const rms = Math.sqrt(sumSqHp / windowSize);
    const lpRms = Math.sqrt(sumSqLp / windowSize);
    const hfRms = Math.sqrt(sumSqHf / windowSize);
    if (rms > maxRms) maxRms = rms;
    if (lpRms > 0.00003) activeRms.push(lpRms);
    frames.push({
      time: (offset + windowSize * 0.5) / sampleRate,
      freq: 0,
      midi: 0,
      rms,
      lpRms,
      hfRms,
      maxClarity: 0,
      confidence: 0,
      zcr: zcrCount / windowSize,
      cands: [],
    });
  }

  if (frames.length === 0) {
    if (onProgress) onProgress(100);
    return { notes: [], duration, sampleRate, peaks: buildWaveformPeaks(mono, sampleRate, 0, duration, 480) };
  }

  const absMinRms = 0.00005;
  let rmsThreshold = Math.max(absMinRms, maxRms * 0.0018);
  if (activeRms.length >= 12) {
    activeRms.sort((a, b) => a - b);
    const floorEst = activeRms[Math.floor(activeRms.length * 0.1)];
    rmsThreshold = Math.max(absMinRms, Math.min(Math.max(absMinRms, maxRms * 0.0055), floorEst * 0.25));
  }
  const hissGuardRms = Math.max(0.003, maxRms * 0.025);
  const startRms = rmsThreshold * 0.72;
  const sustainRms = rmsThreshold * 0.42;

  const cmndf = new Float32Array(maxLag + 2);
  const winBuf = new Float32Array(windowSize);
  const regSamples: number[] = [];

  const totalFrames = frames.length;
  const progressStep = Math.max(1, Math.floor(totalFrames / 20));
  for (let fi = 0; fi < totalFrames; fi++) {
    const f = frames[fi];
    const gateRms = Math.max(f.lpRms, f.rms * 0.65);
    if (gateRms >= sustainRms && !(f.rms < hissGuardRms && f.zcr >= 0.23) && f.lpRms >= 0.00003) {
      const offset = fi * hopSize;
      const invRms = 1 / Math.max(f.lpRms, 1e-7);
      for (let i = 0; i < windowSize; i++) winBuf[i] = clean[offset + i] * invRms;

      cmndf[0] = 1;
      let runningSum = 0;
      for (let tau = 1; tau <= maxLag; tau++) {
        let sum = 0;
        for (let i = 0; i < corrWin; i += stride) {
          const d = winBuf[i] - winBuf[i + tau];
          sum += d * d;
        }
        runningSum += sum;
        cmndf[tau] = runningSum > 1e-12 ? (sum * tau) / runningSum : 1;
      }

      const maxDip = f.rms < hissGuardRms ? 0.36 : 0.4;
      const mins: Array<{ midi: number; val: number }> = [];
      for (let tau = minLag + 1; tau < maxLag; tau++) {
        const v = cmndf[tau];
        if (v < maxDip && v <= cmndf[tau - 1] && v <= cmndf[tau + 1]) {
          let refined = tau;
          const s0 = cmndf[tau - 1];
          const s2 = cmndf[tau + 1];
          const denom = 2 * (2 * v - s2 - s0);
          if (Math.abs(denom) > 1e-6) {
            refined += Math.max(-0.5, Math.min(0.5, (s2 - s0) / denom));
          }
          if (refined > 0) {
            const hz = sampleRate / refined;
            if (hz >= 72 && hz <= 1050) {
              const midi = freqToMidi(hz);
              if (midi >= MIDI_MIN - 2 && midi <= MIDI_MAX + 2) {
                mins.push({ midi, val: v });
              }
            }
          }
        }
      }

      mins.sort((a, b) => a.val - b.val);
      for (let k = 0; k < mins.length && f.cands.length < MAX_CAND; k++) {
        if (!f.cands.some((c) => Math.abs(c.midi - mins[k].midi) < 0.45)) {
          f.cands.push({ midi: mins[k].midi, clarity: Math.max(0, Math.min(1, 1 - mins[k].val)) });
        }
      }
      if (f.cands.length > 0) {
        f.maxClarity = f.cands[0].clarity;
        if (f.cands[0].clarity >= 0.84 && f.rms >= maxRms * 0.04) {
          regSamples.push(f.cands[0].midi);
        }
      }
    }
    if (onProgress && (fi + 1) % progressStep === 0) {
      onProgress(Math.min(90, Math.round(((fi + 1) / totalFrames) * 90)));
    }
  }

  const hasRegister = regSamples.length >= 16;
  const regMidi = hasRegister ? median(regSamples) : 56;

  // Viterbi DP across frames for globally smooth, octave-consistent fundamental tracking
  const K_STATES = MAX_CAND + 1;
  const K_UNVOICED = MAX_CAND;
  let dpPrev = new Float32Array(K_STATES);
  let dpCurr = new Float32Array(K_STATES);
  const backPtr = new Int8Array(totalFrames * K_STATES);
  backPtr.fill(K_UNVOICED);

  for (let i = 0; i < totalFrames; i++) {
    const f = frames[i];
    const unvoicedScore = f.rms < hissGuardRms ? 1.3 : 1.12;
    if (i === 0 || (f.cands.length === 0 && frames[i - 1].cands.length === 0)) {
      for (let s = 0; s < K_STATES; s++) {
        if (s < f.cands.length) {
          const rd = hasRegister ? Math.abs(f.cands[s].midi - regMidi) : 0;
          dpCurr[s] = f.cands[s].clarity * 2.25 - (rd > 7.5 ? (rd - 7.5) * 0.09 : 0);
        } else {
          dpCurr[s] = s === K_UNVOICED ? unvoicedScore : -1e9;
        }
        backPtr[i * K_STATES + s] = K_UNVOICED;
      }
      const tmp = dpPrev; dpPrev = dpCurr; dpCurr = tmp;
      continue;
    }

    const pf = frames[i - 1];
    for (let s = 0; s < K_STATES; s++) {
      let emit = -1e9;
      if (s < f.cands.length) {
        let regPen = 0;
        if (hasRegister && f.cands[s].midi - regMidi > 7.5) regPen = (f.cands[s].midi - regMidi - 7.5) * 0.1;
        else if (hasRegister && regMidi - f.cands[s].midi > 9) regPen = (regMidi - f.cands[s].midi - 9) * 0.07;
        let lowBias = 0;
        if (s > 0) {
          const drop = f.cands[0].midi - f.cands[s].midi;
          const isSubHarm = Math.abs(drop - 12) < 1.3 || Math.abs(drop - 19) < 1.4;
          const closerToReg =
            !hasRegister || Math.abs(f.cands[s].midi - regMidi) <= Math.abs(f.cands[0].midi - regMidi) + 1.5;
          if (isSubHarm && closerToReg && f.cands[s].clarity >= f.cands[0].clarity - 0.18) {
            lowBias = 0.34;
          }
        }
        emit = f.cands[s].clarity * 2.25 + lowBias - regPen;
      } else if (s === K_UNVOICED) {
        emit = unvoicedScore;
      } else {
        dpCurr[s] = -1e9;
        backPtr[i * K_STATES + s] = K_UNVOICED;
        continue;
      }

      let bestScore = -1e18;
      let bestPrev = K_UNVOICED;
      for (let p = 0; p < K_STATES; p++) {
        if (p < K_UNVOICED && p >= pf.cands.length) continue;
        let trans = 0;
        if (p < K_UNVOICED && s < K_UNVOICED) {
          const d = Math.abs(f.cands[s].midi - pf.cands[p].midi);
          if (d <= 0.65) trans = 0;
          else if (d <= 2.0) trans = 0.08 * (d - 0.65);
          else if (d <= 7.5) trans = 0.11 + 0.14 * (d - 2.0);
          else trans = 1.15 + 0.22 * (d - 7.5);
        } else if (p !== s) {
          trans = 0.28;
        }
        const candScore = dpPrev[p] - trans + emit;
        if (candScore > bestScore) {
          bestScore = candScore;
          bestPrev = p;
        }
      }
      dpCurr[s] = bestScore;
      backPtr[i * K_STATES + s] = bestPrev;
    }
    const tmp = dpPrev; dpPrev = dpCurr; dpCurr = tmp;
  }

  let curState = K_UNVOICED;
  let bestEndScore = -1e18;
  for (let s = 0; s < K_STATES; s++) {
    if (dpPrev[s] > bestEndScore) {
      bestEndScore = dpPrev[s];
      curState = s;
    }
  }
  for (let i = totalFrames - 1; i >= 0; i--) {
    const f = frames[i];
    if (curState >= 0 && curState < f.cands.length) {
      f.midi = f.cands[curState].midi;
      f.confidence = f.cands[curState].clarity;
      f.freq = 440 * Math.pow(2, (f.midi - 69) / 12);
    } else {
      f.midi = 0;
      f.confidence = 0;
      f.freq = 0;
    }
    curState = backPtr[i * K_STATES + Math.max(0, Math.min(K_STATES - 1, curState))];
  }

  // Pass 1: Wide ±6 octave-fold (12st/24st) + isolated jump repair
  const smoothedMidi = frames.map((f) => f.midi);
  for (let i = 0; i < totalFrames; i++) {
    if (frames[i].midi === 0) continue;
    const neighbors: number[] = [];
    for (let k = -6; k <= 6; k++) {
      if (k === 0) continue;
      const idx = i + k;
      if (idx >= 0 && idx < totalFrames && frames[idx].midi > 0) neighbors.push(frames[idx].midi);
    }
    if (neighbors.length >= 3) {
      const med = median(neighbors);
      const diff = frames[i].midi - med;
      if (diff > 20.5 && Math.abs(diff - 24) < 3.0) smoothedMidi[i] = frames[i].midi - 24;
      else if (diff < -20.5 && Math.abs(diff + 24) < 3.0) smoothedMidi[i] = frames[i].midi + 24;
      else if (diff > 8.5 && Math.abs(diff - 12) < 2.6) smoothedMidi[i] = frames[i].midi - 12;
      else if (diff < -8.5 && Math.abs(diff + 12) < 2.6) smoothedMidi[i] = frames[i].midi + 12;
      else if (Math.abs(diff) > 4.5) smoothedMidi[i] = med;
    }
  }
  for (let i = 0; i < totalFrames; i++) frames[i].midi = smoothedMidi[i];

  // Pass 2: 5-tap outlier spike killer (preserves wide vibrato & smooth vocal scoops)
  for (let i = 0; i < totalFrames; i++) {
    if (frames[i].midi === 0) continue;
    const neighbors: number[] = [];
    for (let k = -2; k <= 2; k++) {
      const idx = i + k;
      if (idx >= 0 && idx < totalFrames && frames[idx].midi > 0) neighbors.push(frames[idx].midi);
    }
    if (neighbors.length >= 3) {
      const med = median(neighbors);
      if (Math.abs(frames[i].midi - med) > 1.85) smoothedMidi[i] = med;
    }
  }
  for (let i = 0; i < totalFrames; i++) frames[i].midi = smoothedMidi[i];

  // Segment contiguous voiced frames into discrete Note Blobs with vibrato-aware splitting & edge spike trimming
  interface RawSegEntry {
    seg: TrackFrame[];
    startIdx: number;
    endIdx: number;
    avgClarity: number;
    peakRms: number;
  }
  const rawSegments: RawSegEntry[] = [];
  let current: Array<{ frame: TrackFrame; fi: number }> = [];
  let gapFrames = 0;
  let jumpConfirm = 0;

  const isLocalVibrato = (items: Array<{ frame: TrackFrame; fi: number }>): boolean => {
    // Check last ~220ms (44 frames at 5ms hop) for alternating slope reversals (signature of sung vibrato/trill)
    const lookback = Math.min(items.length, 44);
    if (lookback < 18) return false;
    const start = items.length - lookback;
    const sub: number[] = [];
    for (let k = start; k < items.length; k += 2) {
      sub.push(items[k].frame.midi);
    }
    if (sub.length < 8) return false;
    let minM = sub[0];
    let maxM = sub[0];
    let reversals = 0;
    let prevDir = 0;
    for (let k = 1; k < sub.length; k++) {
      const v = sub[k];
      if (v < minM) minM = v;
      if (v > maxM) maxM = v;
      const d = v - sub[k - 1];
      if (Math.abs(d) > 0.14) {
        const dir = d > 0 ? 1 : -1;
        if (prevDir !== 0 && dir !== prevDir) reversals++;
        prevDir = dir;
      }
    }
    const span = maxM - minM;
    return reversals >= 2 && span >= 0.6 && span <= 5.2 - sNorm * 2.2;
  };

  const commitSegment = () => {
    let segPeakRms = 0;
    let claritySum = 0;
    for (const item of current) {
      if (item.frame.rms > segPeakRms) segPeakRms = item.frame.rms;
      claritySum += item.frame.confidence;
    }
    const avgClarity = current.length > 0 ? claritySum / current.length : 0;
    const minSegFrames = segPeakRms < maxRms * 0.015 ? 7 : 5;
    if (current.length >= minSegFrames && !(segPeakRms < maxRms * 0.025 && avgClarity < 0.56)) {
      const b0 = Math.min(current.length - 1, Math.floor(current.length * 0.16));
      const b1 = Math.max(b0 + 1, Math.floor(current.length * 0.86));
      const bodyMed = median(current.slice(b0, b1).map((x) => x.frame.midi));
      let lo = 0;
      let hi = current.length;
      let t = 0;
      while (t < 4 && hi - lo > minSegFrames && Math.abs(current[lo].frame.midi - bodyMed) > 2.2) { lo++; t++; }
      t = 0;
      while (t < 4 && hi - lo > minSegFrames && Math.abs(current[hi - 1].frame.midi - bodyMed) > 2.2) { hi--; t++; }
      if (hi - lo >= minSegFrames && !(segPeakRms < maxRms * 0.03 && avgClarity < 0.6)) {
        const slice = current.slice(lo, hi);
        rawSegments.push({
          seg: slice.map((x) => x.frame),
          startIdx: slice[0].fi,
          endIdx: slice[slice.length - 1].fi,
          avgClarity,
          peakRms: segPeakRms,
        });
      }
    }
    current = [];
    gapFrames = 0;
    jumpConfirm = 0;
  };

  for (let i = 0; i < totalFrames; i++) {
    const f = frames[i];
    const activeFloor = current.length === 0 ? startRms : sustainRms;
    const gateRms = Math.max(f.lpRms, f.rms * 0.65);
    if (f.midi > 0 && gateRms >= activeFloor) {
      if (current.length === 0) {
        current.push({ frame: f, fi: i });
        gapFrames = 0;
        jumpConfirm = 0;
      } else {
        const inVib = isLocalVibrato(current);
        const tailWin = inVib ? 40 : 18;
        const tail = current.slice(-tailWin).map((x) => x.frame.midi);
        const recentPitch = median(tail);
        const recentPeakRms = Math.max(
          ...current.slice(-16).map((x) => x.frame.rms),
          f.rms
        );
        const steadyEnergy = f.rms >= recentPeakRms * 0.48 && f.hfRms < f.lpRms * 0.72;
        // Require a larger, longer jump to split when vocalist is sustaining / vibrating with continuous energy
        const jumpThresh = inVib && steadyEnergy
          ? 2.55 - sNorm * 1.15
          : steadyEnergy
            ? 1.38 - sNorm * 0.42
            : 1.02 - sNorm * 0.28;
        const confirmNeeded = inVib && steadyEnergy
          ? Math.max(3, Math.round(9 - sNorm * 4))
          : steadyEnergy
            ? Math.max(3, Math.round(7 - sNorm * 2))
            : Math.max(2, Math.round(5 - sNorm * 1));
        const absDiff = Math.abs(f.midi - recentPitch);

        if (absDiff > jumpThresh && current.length >= 12) {
          jumpConfirm++;
          if (jumpConfirm >= confirmNeeded) {
            const carry: Array<{ frame: TrackFrame; fi: number }> = [];
            const popCount = Math.min(confirmNeeded - 1, current.length);
            for (let p = 0; p < popCount; p++) {
              if (Math.abs(current[current.length - 1].frame.midi - recentPitch) > jumpThresh * 0.88) {
                carry.push(current.pop()!);
              } else {
                break;
              }
            }
            carry.reverse();
            commitSegment();
            current = [...carry, { frame: f, fi: i }];
            jumpConfirm = 0;
          } else {
            current.push({ frame: f, fi: i });
          }
        } else {
          jumpConfirm = 0;
          current.push({ frame: f, fi: i });
          gapFrames = 0;
        }
      }
    } else if (current.length > 0) {
      gapFrames++;
      if (gapFrames > 18) commitSegment();
    }
  }
  commitSegment();

  // Coalesce vibrato / trill / sustained-wobble fragments into single solid contiguous note blobs!
  const summarizeSeg = (e: RawSegEntry) => {
    const midis = e.seg.map((x) => x.midi);
    const med = median(midis);
    let minM = midis[0];
    let maxM = midis[0];
    for (const m of midis) {
      if (m < minM) minM = m;
      if (m > maxM) maxM = m;
    }
    const dur = Math.max(0.005, e.seg[e.seg.length - 1].time - e.seg[0].time);
    const edgeN = Math.min(3, e.seg.length);
    let startRms = 0;
    let endRms = 0;
    for (let k = 0; k < edgeN; k++) {
      startRms += e.seg[k].rms;
      endRms += e.seg[e.seg.length - 1 - k].rms;
    }
    startRms /= edgeN;
    endRms /= edgeN;
    return {
      med,
      minM,
      maxM,
      dur,
      startTime: e.seg[0].time,
      endTime: e.seg[e.seg.length - 1].time,
      firstMidi: e.seg[0].midi,
      lastMidi: e.seg[e.seg.length - 1].midi,
      startRms,
      endRms,
    };
  };

  const bridgeMinRmsBetween = (a: RawSegEntry, b: RawSegEntry): number => {
    if (b.startIdx <= a.endIdx + 1) {
      return Math.min(a.seg[a.seg.length - 1].rms, b.seg[0].rms);
    }
    let m = Infinity;
    for (let k = a.endIdx + 1; k < b.startIdx && k < totalFrames; k++) {
      if (frames[k].rms < m) m = frames[k].rms;
    }
    return Number.isFinite(m) ? m : 0;
  };

  const joinRawEntries = (items: RawSegEntry[]): RawSegEntry => {
    const merged: TrackFrame[] = [];
    let clarityWeighted = 0;
    let weightSum = 0;
    let peakRms = 0;
    for (let j = 0; j < items.length; j++) {
      const e = items[j];
      if (j > 0 && e.startIdx > items[j - 1].endIdx + 1) {
        const prevFrame = merged[merged.length - 1];
        const nextFrame = e.seg[0];
        const bridgeStart = items[j - 1].endIdx + 1;
        const bridgeEnd = e.startIdx;
        const span = Math.max(1, bridgeEnd - bridgeStart + 1);
        for (let k = bridgeStart; k < bridgeEnd && k < totalFrames; k++) {
          const origF = frames[k];
          const u = (k - bridgeStart + 1) / span;
          const interpMidi =
            origF.midi > 0 ? origF.midi : prevFrame.midi + (nextFrame.midi - prevFrame.midi) * u;
          const interpFreq = 440 * Math.pow(2, (interpMidi - 69) / 12);
          merged.push({
            ...origF,
            midi: interpMidi,
            freq: interpFreq,
            confidence: origF.midi > 0 ? origF.confidence : Math.min(prevFrame.confidence, nextFrame.confidence) * 0.7,
          });
        }
      }
      for (const f of e.seg) {
        if (merged.length === 0 || f.time > merged[merged.length - 1].time + 0.001) {
          merged.push(f);
        }
      }
      clarityWeighted += e.avgClarity * e.seg.length;
      weightSum += e.seg.length;
      if (e.peakRms > peakRms) peakRms = e.peakRms;
    }
    return {
      seg: merged,
      startIdx: items[0].startIdx,
      endIdx: items[items.length - 1].endIdx,
      avgClarity: weightSum > 0 ? clarityWeighted / weightSum : 0,
      peakRms,
    };
  };

  for (let pass = 0; pass < 14; pass++) {
    let mergedAny = false;
    const nextSegs: RawSegEntry[] = [];
    let i = 0;
    while (i < rawSegments.length) {
      const a = rawSegments[i];
      if (i + 1 >= rawSegments.length) {
        nextSegs.push(a);
        break;
      }
      const b = rawSegments[i + 1];
      const sa = summarizeSeg(a);
      const sb = summarizeSeg(b);
      const gapAB = sb.startTime - sa.endTime;
      const bridgeAB = bridgeMinRmsBetween(a, b);
      const refPeakAB = Math.min(a.peakRms, b.peakRms);
      const hasSilenceAB = gapAB > 0.032 && bridgeAB < Math.max(maxRms * 0.008, refPeakAB * 0.09);
      const totalSpanAB = Math.max(sa.maxM, sb.maxM) - Math.min(sa.minM, sb.minM);
      const twoLongDistinct =
        sa.dur >= 0.27 - sNorm * 0.08 &&
        sb.dur >= 0.27 - sNorm * 0.08 &&
        Math.abs(sa.med - sb.med) >= 1.35 - sNorm * 0.55;

      // Rule 2a: Alternating triplet A - B - C (classic vibrato/trill crest-trough-crest or dip-and-return!)
      if (i + 2 < rawSegments.length && !hasSilenceAB) {
        const c = rawSegments[i + 2];
        const sc = summarizeSeg(c);
        const gapBC = sc.startTime - sb.endTime;
        const bridgeBC = bridgeMinRmsBetween(b, c);
        const refPeakBC = Math.min(b.peakRms, c.peakRms);
        const hasSilenceBC = gapBC > 0.032 && bridgeBC < Math.max(maxRms * 0.008, refPeakBC * 0.09);
        const acDiff = Math.abs(sa.med - sc.med);
        const acMid = 0.5 * (sa.med + sc.med);
        const bDev = Math.abs(sb.med - acMid);
        const spanABC = Math.max(sa.maxM, sb.maxM, sc.maxM) - Math.min(sa.minM, sb.minM, sc.minM);
        const bShort = sb.dur <= 0.26;
        const bOscillating = sb.maxM - sb.minM >= 0.8 || (sa.dur <= 0.23 && sc.dur <= 0.23);

        if (
          gapAB <= 0.062 &&
          gapBC <= 0.062 &&
          !hasSilenceBC &&
          bShort &&
          acDiff <= 2.15 - sNorm * 0.85 &&
          bDev <= 4.8 - sNorm * 2.0 &&
          spanABC <= 7.8 - sNorm * 3.0 &&
          bOscillating
        ) {
          nextSegs.push(joinRawEntries([a, b, c]));
          i += 3;
          mergedAny = true;
          continue;
        }
      }

      if (!hasSilenceAB && gapAB <= 0.058 && !twoLongDistinct && totalSpanAB <= 7.6 - sNorm * 3.0) {
        const pitchDiff = Math.abs(sa.med - sb.med);
        const continuousVoice = bridgeAB >= Math.max(maxRms * 0.006, refPeakAB * 0.14) || gapAB <= 0.028;

        // Rule 1: Same sustained note micro-split
        if (pitchDiff <= 1.25 - sNorm * 0.45 && continuousVoice) {
          nextSegs.push(joinRawEntries([a, b]));
          i += 2;
          mergedAny = true;
          continue;
        }

        // Rule 2b: Cluster of short oscillating vibrato fragments (e.g. half-cycles chopped into alternating blue/orange slices)
        const bothShort = sa.dur <= 0.23 && sb.dur <= 0.23;
        const hasNearbyClusterNeighbor =
          (i > 0 && sa.startTime - rawSegments[i - 1].seg[rawSegments[i - 1].seg.length - 1].time <= 0.065) ||
          (i + 2 < rawSegments.length && rawSegments[i + 2].seg[0].time - sb.endTime <= 0.065);
        if (bothShort && hasNearbyClusterNeighbor && pitchDiff <= 4.7 - sNorm * 2.0 && continuousVoice) {
          nextSegs.push(joinRawEntries([a, b]));
          i += 2;
          mergedAny = true;
          continue;
        }

        // Rule 3: Sustained note + adjacent short vibrato swing / dip tail or scoop head
        const aLongBShort = sa.dur >= 0.15 && sb.dur <= 0.22;
        const bLongAShort = sb.dur >= 0.15 && sa.dur <= 0.22;
        if ((aLongBShort || bLongAShort) && pitchDiff <= 4.2 - sNorm * 1.8 && gapAB <= 0.048 && continuousVoice) {
          const shortInfo = aLongBShort ? sb : sa;
          const longInfo = aLongBShort ? sa : sb;
          const returnsToLong = Math.min(
            Math.abs(shortInfo.firstMidi - longInfo.med),
            Math.abs(shortInfo.lastMidi - longInfo.med)
          ) <= 2.15;
          const shortWobbles = shortInfo.maxM - shortInfo.minM >= 0.9;
          const strongBridge = bridgeAB >= refPeakAB * 0.2;
          if ((returnsToLong || shortWobbles) && strongBridge) {
            nextSegs.push(joinRawEntries([a, b]));
            i += 2;
            mergedAny = true;
            continue;
          }
        }
      }

      nextSegs.push(a);
      i++;
    }
    if (!mergedAny) break;
    rawSegments.length = 0;
    rawSegments.push(...nextSegs);
  }

  // Convert raw segments into rich Melodyne PitchNote blobs
  const rawNotes: Array<{ note: PitchNote; avgClarity: number; peakRms: number }> = rawSegments.map(({ seg, avgClarity, peakRms }, idx) => {
    const trimStart = Math.min(seg.length - 1, Math.floor(seg.length * 0.12));
    const trimEnd = Math.max(trimStart + 1, Math.floor(seg.length * 0.88));
    const stableMidis = seg.slice(trimStart, trimEnd).map((s) => s.midi);
    const origMidi = median(stableMidis);

    const origStart = Math.max(0, seg[0].time - 0.015);
    const origEnd = Math.min(duration, seg[seg.length - 1].time + 0.02);
    const maxSegRms = Math.max(0.00008, ...seg.map((s) => s.rms));

    const contourStep = Math.max(1, Math.floor(seg.length / 320));
    const rawDeltas: number[] = [];
    const rawIndices: number[] = [];
    for (let i = 0; i < seg.length; i += contourStep) {
      rawIndices.push(i);
      rawDeltas.push(Math.max(-5.5, Math.min(5.5, seg[i].midi - origMidi)));
    }
    if (rawIndices.length > 0 && rawIndices[rawIndices.length - 1] < seg.length - 1) {
      rawIndices.push(seg.length - 1);
      rawDeltas.push(Math.max(-5.5, Math.min(5.5, seg[seg.length - 1].midi - origMidi)));
    }

    // 1) 7-tap median outlier killer (slightly relaxed tolerance so fast vibrato crests remain intact)
    const medDeltas = rawDeltas.map((v, k) => {
      const w: number[] = [];
      for (let d = -3; d <= 3; d++) {
        const j = k + d;
        if (j >= 0 && j < rawDeltas.length) w.push(rawDeltas[j]);
      }
      const m7 = median(w);
      return Math.abs(v - m7) > 1.25 ? m7 : v;
    });

    // 2) Edge spike suppression (prevents sharp plosive flicks right at note start/end)
    const nPts = medDeltas.length;
    const edgeN = Math.max(2, Math.min(7, Math.floor(nPts / 6)));
    if (nPts > 2) {
      const leftRef = medDeltas[Math.min(nPts - 1, edgeN)];
      const rightRef = medDeltas[Math.max(0, nPts - 1 - edgeN)];
      for (let i = 0; i < edgeN; i++) {
        const diff = medDeltas[i] - leftRef;
        if (Math.abs(diff) > 1.8) medDeltas[i] = leftRef + Math.max(-1.8, Math.min(1.8, diff)) * 0.65;
      }
      for (let i = 0; i < edgeN; i++) {
        const ri = nPts - 1 - i;
        const diff = medDeltas[ri] - rightRef;
        if (Math.abs(diff) > 1.8) medDeltas[ri] = rightRef + Math.max(-1.8, Math.min(1.8, diff)) * 0.65;
      }
    }

    // 3) Time-calibrated Melodyne-style zero-phase Gaussian smoothing (sigma ~13.5ms keeps vibrato silky & true-amplitude)
    const dtSec = Math.max(0.002, (origEnd - origStart) / Math.max(1, nPts - 1));
    const sigmaPts = 0.0135 / dtSec;
    const passes = Math.max(3, Math.min(18, Math.round((sigmaPts * sigmaPts) / 0.44)));
    let bufA = [...medDeltas];
    let bufB = new Array<number>(nPts).fill(0);
    for (let pass = 0; pass < passes; pass++) {
      for (let k = 0; k < nPts; k++) {
        const p0 = bufA[Math.max(0, k - 1)];
        const p1 = bufA[k];
        const p2 = bufA[Math.min(nPts - 1, k + 1)];
        bufB[k] = p0 * 0.22 + p1 * 0.56 + p2 * 0.22;
      }
      const tmp = bufA; bufA = bufB; bufB = tmp;
    }

    const contour: PitchContourPoint[] = rawIndices.map((segIdx, k) => {
      const t = seg.length > 1 ? segIdx / (seg.length - 1) : 0;
      let v = bufA[k];
      if (Math.abs(v) > 3.8) {
        const sgn = v >= 0 ? 1 : -1;
        v = sgn * (3.8 + 1.6 * Math.tanh((Math.abs(v) - 3.8) / 1.6));
      }
      return {
        t,
        origDelta: Math.max(-5.4, Math.min(5.4, v)),
        amp: Math.min(1, seg[segIdx].rms / maxSegRms),
      };
    });

    const buckets = Math.max(20, Math.min(96, Math.round((origEnd - origStart) * 70)));
    const waveformPeaks = buildWaveformPeaks(mono, sampleRate, origStart, origEnd, buckets);
    let notePeakMax = 0;
    for (const p of waveformPeaks) if (p > notePeakMax) notePeakMax = p;
    const normalizedPeaks =
      notePeakMax > 0.0001 ? waveformPeaks.map((p) => p / Math.max(notePeakMax, maxRms * 0.6)) : waveformPeaks;

    return {
      avgClarity,
      peakRms,
      note: {
        id: `note_${idx + 1}_${Math.round(origStart * 1000)}`,
        origStart,
        origEnd,
        start: origStart,
        end: origEnd,
        origMidi,
        targetMidi: origMidi,
        modulationPct: 100,
        driftPct: 100,
        formantShift: 0,
        gainDb: 0,
        transitionMs: 18,
        transitionSmoothPct: 0,
        isSibilant: false,
        contour,
        waveformPeaks: normalizedPeaks,
      },
    };
  });

  // Post-segmentation octave-stub & ghost-artifact repair
  const notes: PitchNote[] = [];
  for (let i = 0; i < rawNotes.length; i++) {
    const n = rawNotes[i].note;
    const durSec = n.end - n.start;
    const hasPrev = notes.length > 0 && n.start - notes[notes.length - 1].end < 0.16;
    const hasNext = i + 1 < rawNotes.length && rawNotes[i + 1].note.start - n.end < 0.16;
    if (durSec < 0.095 && !hasPrev && !hasNext && (rawNotes[i].avgClarity < 0.8 || rawNotes[i].peakRms < maxRms * 0.08)) {
      continue;
    }
    if (durSec < 0.18 && (hasPrev || hasNext)) {
      const refMidi =
        hasPrev && hasNext
          ? 0.5 * (notes[notes.length - 1].origMidi + rawNotes[i + 1].note.origMidi)
          : hasPrev
            ? notes[notes.length - 1].origMidi
            : rawNotes[i + 1].note.origMidi;
      const diff = n.origMidi - refMidi;
      const prevDur = hasPrev ? notes[notes.length - 1].end - notes[notes.length - 1].start : 0;
      const nextDur = hasNext ? rawNotes[i + 1].note.end - rawNotes[i + 1].note.start : 0;
      const neighborRms = Math.max(
        hasPrev ? rawNotes[Math.max(0, i - 1)].peakRms : 0,
        hasNext ? rawNotes[i + 1].peakRms : 0
      );
      if (diff > 9.0 && Math.abs(diff - 12) < 3.0) {
        n.origMidi -= 12;
        n.targetMidi -= 12;
      } else if (diff < -9.0 && Math.abs(diff + 12) < 3.0) {
        n.origMidi += 12;
        n.targetMidi += 12;
      } else if (
        durSec < 0.095 &&
        Math.abs(diff) > 5.0 &&
        (prevDur >= 0.2 || nextDur >= 0.2) &&
        (rawNotes[i].avgClarity < 0.84 || rawNotes[i].peakRms < neighborRms * 0.45)
      ) {
        continue;
      } else if (
        durSec < 0.095 &&
        hasPrev &&
        hasNext &&
        Math.abs(diff) > 4.0 &&
        Math.abs(notes[notes.length - 1].origMidi - rawNotes[i + 1].note.origMidi) > 4.0 &&
        (rawNotes[i].avgClarity < 0.88 || rawNotes[i].peakRms < neighborRms * 0.65)
      ) {
        continue;
      } else if (durSec < 0.085 && Math.abs(diff) > 7.0 && rawNotes[i].avgClarity < 0.82) {
        continue;
      }
    }
    notes.push(n);
  }

  notes.sort((a, b) => a.start - b.start);

  // Melodyne 5 Sibilant & Breath Detection:
  // - Classify every 5ms frame using >=2.8kHz HF/LF ratio, ZCR, and raw YIN clarity
  // - Attach contiguous leading (s/x/ch/t/h) & trailing sibilant wings onto voiced note blobs
  // - Emit unattached pure breath/hiss islands as standalone isSibilant = true blobs
  if (frames.length > 0 && maxRms > 0.0001) {
    const nFrames = frames.length;
    const sibFloorRms = Math.max(0.00022, maxRms * 0.0085);
    const breathFloorRms = Math.max(0.00018, maxRms * 0.006);

    const sibRaw = new Uint8Array(nFrames);
    const voicedMask = new Uint8Array(nFrames);
    for (const n of notes) {
      const f0 = Math.max(0, Math.min(nFrames - 1, Math.floor((n.start * sampleRate) / hopSize)));
      const f1 = Math.max(f0 + 1, Math.min(nFrames, Math.floor((n.end * sampleRate) / hopSize) + 1));
      for (let k = f0; k < f1; k++) voicedMask[k] = 1;
    }

    for (let k = 0; k < nFrames; k++) {
      if (voicedMask[k]) continue;
      const f = frames[k];
      const hfToLp = f.hfRms / Math.max(f.lpRms, 1e-6);
      const strongSib = f.rms >= sibFloorRms && (hfToLp >= 0.68 || f.zcr >= 0.17) && f.maxClarity < 0.72;
      const softBreath = f.rms >= breathFloorRms && f.hfRms >= f.rms * 0.22 && f.zcr >= 0.11 && f.maxClarity < 0.45;
      if (strongSib || softBreath) sibRaw[k] = 1;
    }

    // Morphological close (fill 1-frame gaps) + open (drop 1-frame blips)
    const sibFlag = new Uint8Array(sibRaw);
    for (let k = 1; k + 1 < nFrames; k++) {
      if (!sibRaw[k] && !voicedMask[k] && sibRaw[k - 1] && sibRaw[k + 1]) sibFlag[k] = 1;
    }
    for (let k = 1; k + 1 < nFrames; k++) {
      if (sibFlag[k] && !sibFlag[k - 1] && !sibFlag[k + 1]) sibFlag[k] = 0;
    }

    const claimed = new Uint8Array(voicedMask);
    const wings = notes.map((n) => {
      const vStart = Math.max(0, Math.min(nFrames - 1, Math.floor((n.start * sampleRate) / hopSize)));
      const vEnd = Math.max(vStart + 1, Math.min(nFrames, Math.floor((n.end * sampleRate) / hopSize)));
      return { fStart: vStart, fEnd: vEnd, vStart, vEnd };
    });

    for (let i = 0; i < notes.length; i++) {
      const leftLimit = i > 0 ? Math.floor((wings[i - 1].vEnd + wings[i].vStart) / 2) : 0;
      const rightLimit = i + 1 < notes.length ? Math.floor((wings[i].vEnd + wings[i + 1].vStart) / 2) : nFrames;

      let e0 = wings[i].vStart;
      let miss = 0;
      let step = 0;
      while (e0 > leftLimit && step < 36) {
        const cand = e0 - 1;
        if (voicedMask[cand]) break;
        if (sibFlag[cand]) {
          e0 = cand;
          miss = 0;
        } else if (++miss > 2) break;
        step++;
      }

      let e1 = wings[i].vEnd;
      miss = 0;
      step = 0;
      while (e1 < rightLimit && step < 44) {
        if (voicedMask[e1]) break;
        if (sibFlag[e1]) {
          e1++;
          miss = 0;
        } else if (++miss > 2) break;
        step++;
      }
      wings[i].fStart = e0;
      wings[i].fEnd = e1;
    }

    const halfWinSec = windowSize * 0.5 / sampleRate;
    for (let i = 0; i < notes.length; i++) {
      const n = notes[i];
      const wg = wings[i];
      const hasLead = wg.vStart > wg.fStart + 1;
      const hasTrail = wg.fEnd > wg.vEnd + 1;
      const totalWingFrames = Math.max(1, wg.fEnd - wg.fStart);
      const maskLen = Math.max(16, Math.min(72, totalWingFrames));
      n.sibilantMask = new Array<number>(maskLen).fill(0);

      // Detect internal unvoiced sibilant/breath frames swallowed at voiced note edges
      const isEdgeSibFrame = (fk: number): boolean => {
        const f = frames[fk];
        const hfToLp = f.hfRms / Math.max(f.lpRms, 1e-6);
        const hiss = f.rms >= sibFloorRms && (hfToLp >= 0.62 || f.zcr >= 0.16) && f.maxClarity < 0.72;
        const hfDom = f.rms >= breathFloorRms && f.hfRms >= f.rms * 0.48 && f.maxClarity < 0.68;
        return hiss || hfDom;
      };
      const vLenFrames = wg.vEnd > wg.vStart ? wg.vEnd - wg.vStart : 0;
      const maxEdgeScan = Math.min(28, Math.floor((vLenFrames * 2) / 5));
      let intLeadEnd = wg.vStart;
      let intMiss = 0;
      for (let s = 0; s < maxEdgeScan; s++) {
        const fk = wg.vStart + s;
        if (fk >= nFrames) break;
        if (isEdgeSibFrame(fk)) {
          intLeadEnd = fk + 1;
          intMiss = 0;
        } else if (++intMiss > 1) break;
      }
      let intTrailStart = wg.vEnd;
      intMiss = 0;
      for (let s = 0; s < maxEdgeScan; s++) {
        if (wg.vEnd <= s) break;
        const fk = wg.vEnd - 1 - s;
        if (fk <= intLeadEnd) break;
        if (isEdgeSibFrame(fk)) {
          intTrailStart = fk;
          intMiss = 0;
        } else if (++intMiss > 1) break;
      }
      const hasIntLead = intLeadEnd > wg.vStart + 1;
      const hasIntTrail = intTrailStart + 1 < wg.vEnd;

      if (!hasLead && !hasTrail) {
        if (hasIntLead || hasIntTrail) {
          const bSpan = Math.max(0.001, n.end - n.start);
          for (let m = 0; m < maskLen; m++) {
            const u = maskLen > 1 ? m / (maskLen - 1) : 0;
            const tSec = n.start + u * bSpan;
            const fk = Math.max(0, Math.min(nFrames - 1, Math.floor((tSec * sampleRate) / hopSize)));
            if ((hasIntLead && fk < intLeadEnd) || (hasIntTrail && fk >= intTrailStart)) {
              n.sibilantMask[m] = 1;
            }
          }
        }
        continue;
      }

      for (let k = wg.fStart; k < wg.fEnd; k++) claimed[k] = 1;

      const vStartSec = n.start;
      const vEndSec = n.end;
      const newStart = hasLead ? Math.max(0, frames[wg.fStart].time - halfWinSec) : n.start;
      const newEnd = hasTrail ? Math.min(duration, frames[Math.min(nFrames - 1, wg.fEnd - 1)].time + halfWinSec) : n.end;
      const newSpan = Math.max(0.001, newEnd - newStart);
      const vSpan = Math.max(0.001, vEndSec - vStartSec);

      let maxPeakRms = 0.00008;
      for (let k = wg.fStart; k < wg.fEnd; k++) {
        if (frames[k].rms > maxPeakRms) maxPeakRms = frames[k].rms;
      }

      const rawEnv = new Array<number>(maskLen).fill(0.35);
      for (let m = 0; m < maskLen; m++) {
        const u = maskLen > 1 ? m / (maskLen - 1) : 0;
        const tSec = newStart + u * newSpan;
        const fk = Math.max(0, Math.min(nFrames - 1, Math.floor((tSec * sampleRate) / hopSize)));
        rawEnv[m] = Math.max(0.14, Math.min(1, frames[fk].rms / maxPeakRms));
        const inWing = tSec < vStartSec || tSec > vEndSec;
        const inIntEdge = (hasIntLead && fk >= wg.vStart && fk < intLeadEnd) || (hasIntTrail && fk >= intTrailStart && fk < wg.vEnd);
        n.sibilantMask[m] = inWing || inIntEdge ? 1 : 0;
      }
      n.waveformPeaks = rawEnv.map((_, m) => {
        const e0 = rawEnv[m > 0 ? m - 1 : m];
        const e1 = rawEnv[m];
        const e2 = rawEnv[m + 1 < maskLen ? m + 1 : m];
        return 0.22 * e0 + 0.56 * e1 + 0.22 * e2;
      });

      if (n.contour.length >= 2) {
        const oldCont = n.contour;
        const newContLen = Math.max(16, Math.min(240, totalWingFrames));
        const remapped: PitchContourPoint[] = [];
        for (let c = 0; c < newContLen; c++) {
          const u = newContLen > 1 ? c / (newContLen - 1) : 0;
          const tSec = newStart + u * newSpan;
          const vu = Math.max(0, Math.min(1, (tSec - vStartSec) / vSpan));
          const pos = vu * (oldCont.length - 1);
          const i0 = Math.floor(pos);
          const i1 = Math.min(oldCont.length - 1, i0 + 1);
          const frac = pos - i0;
          remapped.push({
            t: u,
            origDelta: oldCont[i0].origDelta * (1 - frac) + oldCont[i1].origDelta * frac,
            amp: oldCont[i0].amp * (1 - frac) + oldCont[i1].amp * frac,
          });
        }
        n.contour = remapped;
      }

      n.start = newStart;
      n.end = newEnd;
      n.origStart = newStart;
      n.origEnd = newEnd;
    }

    // Standalone pure breath / sibilant islands (>= 50ms, <= 700ms)
    let k = 0;
    let sibIdx = 1;
    while (k < nFrames) {
      if (!sibFlag[k] || claimed[k]) {
        k++;
        continue;
      }
      const s0 = k;
      let islandPeak = 0;
      while (k < nFrames && sibFlag[k] && !claimed[k]) {
        if (frames[k].rms > islandPeak) islandPeak = frames[k].rms;
        k++;
      }
      const len = k - s0;
      if (len >= 10 && len <= 140 && islandPeak >= breathFloorRms * 1.25) {
        const sbStart = Math.max(0, frames[s0].time - halfWinSec);
        const sbEnd = Math.min(duration, frames[Math.min(nFrames - 1, k - 1)].time + halfWinSec);
        let laneMidi = hasRegister ? regMidi : 58;
        let bestDist = 30;
        for (const vb of notes) {
          if (vb.isSibilant || vb.end - vb.start < 0.1) continue;
          const d = Math.min(Math.abs(vb.start - sbEnd), Math.abs(sbStart - vb.end));
          if (d < bestDist) {
            bestDist = d;
            laneMidi = vb.origMidi;
          }
        }
        if (bestDist === 30) {
          for (const vb of notes) {
            if (vb.isSibilant) continue;
            const d = Math.min(Math.abs(vb.start - sbEnd), Math.abs(sbStart - vb.end));
            if (d < bestDist) {
              bestDist = d;
              laneMidi = vb.origMidi;
            }
          }
        }
        const eLen = Math.max(16, Math.min(48, len));
        const normRef = Math.max(islandPeak, maxRms * 0.45);
        const sbPeaks = Array.from({ length: eLen }, (_, m) => {
          const idx = s0 + Math.floor((m * (len - 1)) / Math.max(1, eLen - 1));
          return Math.max(0.16, Math.min(0.8, frames[idx].rms / Math.max(0.00008, normRef)));
        });
        notes.push({
          id: `sib_${sibIdx++}_${Math.round(sbStart * 1000)}`,
          origStart: sbStart,
          origEnd: sbEnd,
          start: sbStart,
          end: sbEnd,
          origMidi: laneMidi,
          targetMidi: laneMidi,
          modulationPct: 100,
          driftPct: 100,
          formantShift: 0,
          gainDb: 0,
          sibilantGainDb: 0,
          transitionMs: 18,
          transitionSmoothPct: 0,
          isSibilant: true,
          sibilantMask: new Array<number>(eLen).fill(1),
          contour: Array.from({ length: 16 }, (_, c) => ({ t: c / 15, origDelta: 0, amp: 0.5 })),
          waveformPeaks: sbPeaks,
        });
      }
    }
    notes.sort((a, b) => a.start - b.start);
  }

  // Stitch only genuinely connected syllables (<= 90ms) so quiet pauses stay clean
  for (let i = 0; i + 1 < notes.length; i++) {
    const a = notes[i];
    const b = notes[i + 1];
    const gap = b.start - a.end;
    if (gap <= 0.09) {
      const minSeam = a.start + 0.015;
      const maxSeam = Math.max(minSeam, b.end - 0.015);
      const seam = Math.max(minSeam, Math.min(maxSeam, (a.end + b.start) * 0.5));
      a.end = seam;
      a.origEnd = seam;
      b.start = seam;
      b.origStart = seam;
    }
  }

  // Emit neutral unvoiced blank blobs (isGap = true, no pitch curve) for every empty region inside the clip
  const existingSorted = [...notes].sort((a, b) => a.start - b.start);
  const gapBlobs: PitchNote[] = [];
  let gapIdx = 1;
  const fallbackMidi = hasRegister ? regMidi : 60;
  const makeGapBlob = (gStart: number, gEnd: number, prevNote: PitchNote | null, nextNote: PitchNote | null) => {
    const span = gEnd - gStart;
    if (span < 0.01) return;
    let laneMidi = fallbackMidi;
    if (prevNote && nextNote) {
      laneMidi = 0.5 * (prevNote.origMidi + nextNote.origMidi);
    } else if (prevNote) {
      laneMidi = prevNote.origMidi;
    } else if (nextNote) {
      laneMidi = nextNote.origMidi;
    }
    const buckets = Math.max(12, Math.min(64, Math.round(span * 48)));
    const rawGapPeaks = buildWaveformPeaks(mono, sampleRate, gStart, gEnd, buckets);
    const normDenom = Math.max(maxRms * 0.45, 0.0008);
    // Readable capsule floor so completely silent & quiet regions remain clearly visible & editable
    const gapPeaks = rawGapPeaks.map((p) => Math.max(0.26, Math.min(0.54, p / normDenom)));
    gapBlobs.push({
      id: `gap_${gapIdx++}_${Math.round(gStart * 1000)}`,
      origStart: gStart,
      origEnd: gEnd,
      start: gStart,
      end: gEnd,
      origMidi: laneMidi,
      targetMidi: laneMidi,
      modulationPct: 100,
      driftPct: 100,
      formantShift: 0,
      gainDb: 0,
      transitionMs: 12,
      transitionSmoothPct: 0,
      isSibilant: false,
      isGap: true,
      contour: [
        { t: 0, origDelta: 0, amp: 0.1 },
        { t: 1, origDelta: 0, amp: 0.1 },
      ],
      waveformPeaks: gapPeaks,
    });
  };

  if (duration >= 0.01) {
    if (existingSorted.length === 0) {
      makeGapBlob(0, duration, null, null);
    } else {
      const voicedSorted = existingSorted.filter((n) => !n.isSibilant);
      const findNearestVoicedBefore = (t: number): PitchNote | null => {
        for (let j = voicedSorted.length - 1; j >= 0; j--) {
          if (voicedSorted[j].end <= t + 0.005) return voicedSorted[j];
        }
        return null;
      };
      const findNearestVoicedAfter = (t: number): PitchNote | null => {
        for (let j = 0; j < voicedSorted.length; j++) {
          if (voicedSorted[j].start >= t - 0.005) return voicedSorted[j];
        }
        return null;
      };

      if (existingSorted[0].start >= 0.01) {
        makeGapBlob(0, existingSorted[0].start, null, findNearestVoicedAfter(0));
      }
      let cursor = existingSorted[0].end;
      for (let i = 1; i < existingSorted.length; i++) {
        const cur = existingSorted[i];
        if (cur.start - cursor >= 0.01) {
          makeGapBlob(
            cursor,
            cur.start,
            findNearestVoicedBefore(cursor),
            findNearestVoicedAfter(cur.start)
          );
        }
        if (cur.end > cursor) cursor = cur.end;
      }
      if (duration - cursor >= 0.01) {
        makeGapBlob(cursor, duration, findNearestVoicedBefore(cursor), null);
      }
    }
  }

  if (gapBlobs.length > 0) {
    notes.push(...gapBlobs);
    notes.sort((a, b) => a.start - b.start);
  }

  // Compute global timeline waveform peaks for background reference strip
  const globalPeaks = buildWaveformPeaks(mono, sampleRate, 0, duration, 480);

  if (onProgress) onProgress(100);

  return {
    notes,
    duration,
    sampleRate,
    peaks: globalPeaks,
  };
}

/**
 * Full offline monophonic vocal analysis producing Melodyne-style note blobs.
 */
export function analyzeAudioBuffer(
  buffer: AudioBuffer,
  onProgress?: (pct: number) => void,
  options?: AnalysisOptions
): AudioAnalysisResult {
  const mono = extractMonoChannel(buffer);
  return analyzeMonoSamples(mono, buffer.sampleRate, buffer.duration, onProgress, options);
}
