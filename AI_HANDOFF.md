# MeLửa-dyne studio — AI Handoff Guide

> **Current Version**: `v1.2.17`  
> **Plugin Code**: `ML38`  
> **Bundle Slug**: `v1217`  
> **Repository**: `https://github.com/culuabase/Meluadyne-7`

Use this file to resume work seamlessly with **any** AI assistant. Read this before editing code.

---

## 1. Project Overview

**MeLửa-dyne studio (ToneBlob)** is an offline browser-based Melodyne-style monophonic vocal pitch editor (React 19 + Vite + TypeScript + Tailwind v4 + Web Audio API) paired with a C++ JUCE **ARA2 VST3** plugin build pipeline (for Cubase).

### Core Rules & Invariants
1. **Package manager**: Use **npm** only (do NOT commit `bun.lock` or `yarn.lock`).
2. **Dev server**: Runs on port `3000` (`0.0.0.0`) via `vite --port=3000 --host=0.0.0.0`.
3. **100% Offline Audio Analysis**: All pitch detection runs locally in a Web Worker (`src/audio/pitchWorker.ts` → `src/audio/pitchDetector.ts`). Never send audio to external servers.
4. **Dual C++ Trees Must Stay Synced**: `Source/` and `vst3/Source/` must stay **identical** (especially `PitchEngine.cpp`, because `src/utils/vstExporter.ts` bundles `vst3/Source/*?raw`).
5. **Version Sync**: Always bump versions using:
   ```bash
   npm run bump
   ```
   (or `node scripts/bump-version.mjs --minor` / `--set X.Y.Z`).
   It automatically updates:
   - `CMakeLists.txt` & `vst3/CMakeLists.txt` (`VERSION`, `PLUGIN_CODE`, `BUNDLE_ID`)
   - `Source/PluginEditor.cpp` & `vst3/Source/PluginEditor.cpp`
   - `build_windows.bat`, `vst3/build_windows.bat`, `build_macos.sh`, `vst3/build_macos.sh`
   - `README_GITHUB_BUILD.md`, `vst3/README_GITHUB_BUILD.md`
   - `package.json`
   - `src/utils/vstExporter.ts` (`LATEST_VST_VERSION`, `LATEST_PLUGIN_CODE`)
   - `.github/workflows/build-ara-vst3.yml`
   - `src/components/MelodyneMenuBar.tsx`
   - `public/sw.js` (`CACHE_NAME`)
   - `AI_HANDOFF.md` (`Current Version`, `Plugin Code`, `Bundle Slug`)
6. **Mandatory Handoff Update (Every Session)**: **ALWAYS update this `AI_HANDOFF.md` file** (Changelog, Key File Map when modules change, and Open Backlog) at the end of every feature or fix so the owner's next AI account can resume seamlessly.

---

## 2. Key File Map

| Path | Responsibility |
| --- | --- |
| `src/types/pitch.ts` | Core types: `PitchNote` (incl. `isSibilant` and `isGap`), `AnalysisOptions` (`separationSensitivity`), `PitchContourPoint`, `VibratoParams`, `CustomCurveNode` |
| `src/audio/pitchDetector.ts` | YIN + Viterbi pitch tracking, `separationSensitivity`-scaled segmentation & 14-pass coalescing, Gaussian contour smoothing, sibilant wings, blank gap blobs (`isGap: true`, `>= 10ms`, `0.26..0.54` capsule floor), `recomputeNoteSlice`, Melodyne-style `resliceAdjacentNotes` (`±18 st` contour clamp, amplitude-weighted center, mixed-gap boundary guard) |
| `src/audio/pitchWorker.ts` | Web Worker wrapper around `analyzeMonoSamples` (forwards `AnalysisOptions`) |
| `src/audio/renderer.ts` | Offline bidirectional-anchor TD-PSOLA + fine phase-aligned WSOLA synthesis, bit-exact bypass & symmetric overlapping split-seam crossfade, DC blocker, `evaluateVibratoState` (integrated phase locked between pitch & diaphragm swell), ultra-gentle localized `evaluateBoundaryGlideSemitones` (`8..54ms`, `pow(pct, 1.65)`, `weight <= 0.22`, `cos^2.2` ease), `evaluateDisplayedMidi`, `evaluateNotePitchOffset`, `sampleSibilantMask` |
| `src/components/PitchCanvas.tsx` | High-DPI HTML5 Canvas piano-roll, organic thermal blobs, blue out-of-scale blobs, gray sibilant blobs with purple zebra stripes, clearly visible neutral slate gap capsules (`isGap`, rounded thickness, hover tooltip `"Khoảng trống (không cao độ)"`), unclipped rust-crimson pitch curve, Vovious freehand curve editor, Melodyne-style draggable split seams across voiced/sibilant/gap boundaries (`move-split`, `col-resize`, double-click merge same-type), sleek golden transition arcs (localized zone tint, `%` hover badge, ultra-gentle `0.28`/`0.10` drag sensitivity, `3px` deadzone) |
| `src/components/TopBar.tsx` | Main toolbar & macros incl. upgraded **Vibrato** popover (`Rung gốc %`, `Phẳng` preset, live original+vibrato SVG preview scaled to selected note duration, instant **`Nghe thử`** audition) |
| `src/App.tsx` | Main state, `separationSensitivity` persistence & re-analysis, undo/redo history, macros (Pitch, Time, Leveling, Vibrato w/ `origModPct` + instant preview), split/merge, audio import/record/demo/WAV export, VST3 export modal |
| `src/utils/musicTheory.ts` | Scale definitions, snapping, Krumhansl-Schmuckler `detectKeyAndScale` |
| `src/utils/vstExporter.ts` | In-browser JSZip exporter bundling `vst3/` C++ source + GitHub Actions workflow |
| `src/components/MelodyneMenuBar.tsx` | Top menu bar with `MeLửa-dyne studio` logo, version badge, and **Algorithm → Giữ rung / Tách nốt** sensitivity slider |
| `Source/` & `vst3/Source/` | C++ JUCE ARA2 offline pitch engine & editor (`PitchEngine.h/.cpp` incl. `resliceAdjacentNotes` & `8..54ms` gentle glide, `AraDocument.cpp` stream v3, `PluginEditor.h/.cpp` incl. draggable `MoveSplit` handle, readable `isGap` capsules, and `0.28`/`0.10` golden transition arcs). **Both folders must stay byte-identical.** |
| `scripts/bump-version.mjs` | Automated semver + `PLUGIN_CODE` + `BUNDLE_ID` updater across Web, VST3, SW, CI, and this handoff file |

---

## 3. Blob Types & Invariants

Every `PitchNote` falls into one of three categories:
1. **Voiced Note** (`!isSibilant && !isGap`): Thermal magenta/orange/yellow blob (or blue when out-of-scale). Shows rust-crimson pitch curve (broken inside purple-striped `sibilantMask` zones). Participates in pitch/scale/key detection, macros, transpose, vibrato, and golden transition arcs.
2. **Sibilant / Breath** (`isSibilant && !isGap`): Gray blob with purple vertical stripes. No pitch curve, unshifted playback (`pitchRatio = 1.0`), controllable via sibilant gain.
3. **Blank / Empty Gap** (`isGap === true`): Calm translucent neutral slate blob spanning uncovered clip regions `>= 30ms` (leading, internal, trailing). Shows real low-level waveform peaks, **NO** pitch curve, **NO** purple stripes, **NO** out-of-scale coloring, **NO** pitch-target box, **NO** transition arcs. Unshifted passthrough in `renderer.ts`. Ignored by `detectKeyAndScale`, pitch macros, transpose, snap, flatten/restore, and vibrato.

---

## 4. Changelog (Recent Sessions)

### v1.2.17 (2026-12-23)
- **Further softened & synced golden transition arc across Web & Cubase VST3** (`src/audio/renderer.ts`, `src/components/PitchCanvas.tsx`, `Source/PitchEngine.cpp`, `Source/PluginEditor.cpp`, mirrored to `vst3/Source/`):
  - Reduced transition glide even further to strictly localized boundary edges (`8..54ms`, capped at `16%..20%` of note duration, `pow(pct, 1.65)` curve, `weight <= 0.22`, `pow(cosEase, 2.2)`) so pitch curves never distort or flatten.
  - Lowered drag sensitivity to `0.28%/px` (`Alt` fine `0.10%/px`, `3px` deadzone), tightened `transitionMs` to `6..28ms`, synced C++ hover zone tint + `%` badge + double-click reset to `0%`, and switched `Transition` drag undo to lazy `pushUndo()`.
- **Implemented Melodyne-style draggable Note Separation boundary in Cubase VST3** (`Source/PitchEngine.h`, `Source/PitchEngine.cpp`, `Source/PluginEditor.h`, `Source/PluginEditor.cpp`, mirrored to `vst3/Source/`):
  - Added `OfflinePitchEngine::resliceAdjacentNotes` (immutable snapshot reslice, amplitude-weighted pitch centering, `±18 st` contour clamp, mixed-gap boundary guard so dragging a gap↔note boundary never corrupts pitch).
  - Added `DragKind::MoveSplit` with `LeftRightResizeCursor`, silent dragging (no audition), amber `◄ | ►` handle (`"Dời · Đúp: Gộp"`), lazy `pushUndo()`, and live `"Chỗ cắt: Xs · LeftNote → RightNote"` tooltip.
  - Guarded `mergeAdjacentNotes` (both Web & C++) so double-click merge only merges same-type blobs (`a.isGap === b.isGap`), while seam dragging works across voiced, sibilant, and gap boundaries.
- **Made all empty/silent/unvoiced gap blobs clearly visible & editable (Web & Cubase VST3)** (`src/audio/pitchDetector.ts`, `src/components/PitchCanvas.tsx`, `Source/PitchEngine.cpp`, `Source/PluginEditor.cpp`, mirrored to `vst3/Source/`):
  - Lowered minimum gap emission threshold from `30ms` → `10ms` so zero uncovered regions are cut off.
  - Raised `envPeaks` floor for `isGap` blobs (`0.11..0.46` → `0.26..0.54`), removed skinny dog-bone I-beam flares (`seamMin = 0.28 * maxHalfH`), increased slate fill/outline contrast on both Dark & Classic themes, and skipped metallic pitch-target boxes on `isGap` blobs in C++ (matching Web).

### v1.2.16 (2026-12-23)
- **Softened & localized Pitch Tool golden transition arc (`transition-smooth`)** (`src/audio/renderer.ts`, `src/components/PitchCanvas.tsx`):
  - Replaced wide boundary bending (`maxSpan 0.36..0.45`, `weight 0.5`, linear ramp) with a strictly time-bounded boundary transition (`14..89ms`, capped at `22%..26%` of note duration), non-linear `pow(pct, 1.45)` curve, lower max pull weight (`0.36`), and squared cosine ease (`cos²`) so sustained note bodies, scoops, and vibrato stay intact.
  - Reduced vertical drag sensitivity drastically (`1.15 - 0.25*dx` → `0.38%/px`, `Alt` fine `0.14%/px`, `3px` deadzone) and tightened `transitionMs` mapping (`6..92ms` → `6..38ms`).
  - Matched visual `pullA`/`pullB` to the exact localized span, made idle golden arcs calmer, added subtle boundary-zone tint + dashed seam + `%` hover badge while hovering/dragging, and widened middle hit zone gently (`t ∈ [0.22, 0.78]`, `11px` radius).

### v1.2.15 (2026-12-22)
- **Upgraded TD-PSOLA / WSOLA note sound quality & seamless split boundaries** (`src/audio/renderer.ts`):
  - Bidirectional clean-anchor pitch-mark locking from highest-energy voiced midpoint with period smoothing (removes attack glitches and cyclic buzz).
  - Smooth continuous `inGrainRate` and `halfWin` blending across `pitchRatio = 1.0`, gentle 28 Hz DC blocker, and 256-sample fine ±1 phase-aligned WSOLA overlap.
  - Bit-exact zero-fade continuity across untouched split boundaries (`exactBypassLeft/Right`) and symmetric overlapping raised-cosine crossfading across edited split boundaries (`padLeft/padRight`), fixing the fade-to-zero dip/stutter at cuts.
  - Copied uncovered unvoiced regions at exact `1.0` gain (instead of `0.96`).
- **Upgraded Vibrato tool DSP & UI** (`src/audio/renderer.ts`, `src/components/TopBar.tsx`, `src/App.tsx`):
  - Replaced unstable `elapsedSec * rateMod` phase math with bounded integrated phase modulation shared identically between pitch vibrato and diaphragm amplitude swell (`evaluateVibratoState`), plus gentle duration scaling for short notes.
  - Added **Rung gốc bản thu (Modulation %)** slider (`0..200%`), active preset highlighting (incl. new **`Phẳng`** preset), accurate original+vibrato SVG preview scaled to the selected note's duration, and instant **`Nghe thử`** audition button.
- **Added Melodyne-style draggable Note Separation boundary** (`src/audio/pitchDetector.ts`, `src/components/PitchCanvas.tsx`):
  - Added `resliceAdjacentNotes` (and raised contour clamp to `±18 st` + amplitude-weighted pitch centering) to recompute both adjacent blobs smoothly from an immutable snapshot while keeping underlying audio unchanged.
  - Dragging any seam with the Split tool shows amber `◄ | ►` handle + live pitch-transition label (`Chỗ cắt: t · LeftNote → RightNote`), uses `col-resize` cursor, does not trigger audition sound, and preserves double-click merge (`Đúp: Gộp`).

### v1.2.14 (2026-12-22)
- **Synced full coalescing pass & `isGap` blank blobs to C++ VST3** (`Source/PitchEngine.h`, `Source/PitchEngine.cpp`, `Source/AraDocument.cpp`, `Source/PluginEditor.cpp`, mirrored identically to `vst3/Source/`):
  - Added `bool isGap = false;` to `NoteBlob` and bumped `AraDocument` stream version to `3` (backward-compatible with v1/v2).
  - Implemented the 14-pass vibrato/trill/sustained-wobble coalescing pass (Rule 2a triplet, Rule 1 micro-split, Rule 2b short oscillating cluster, Rule 3 sustained+wobble tail/head) with unvoiced frame bridge interpolation, relaxed spike tolerances, and 320 pts/note contour cap.
  - Added `isGap` blank-blob emission for uncovered clip regions `>= 30ms` with low-level peaks, full exclusion from pitch/scale/key/macro/merge/transition logic, and neutral slate rendering.
- **Added Vibrato Cohesion / Note Separation sensitivity slider** (`0..100`, default `50`) in `MelodyneMenuBar.tsx` → **Algorithm** menu (`Giữ rung / Tách nốt` + `Áp dụng & phân tích lại`), persisted in `localStorage` and wired through `pitchWorker.ts` → `pitchDetector.ts` (`AnalysisOptions`).
- **Added hover tooltip for `isGap` blank blobs**: `"Khoảng trống (không cao độ)"` in both Web (`src/components/PitchCanvas.tsx`) and C++ (`Source/PluginEditor.cpp` / `vst3/Source/PluginEditor.cpp`).

### v1.2.13 (2026-12-22)
- **Imported repo** from `https://github.com/culuabase/Meluadyne-2` into AI Studio (removed `bun.lock`, verified npm deps).
- **Fixed over-segmented vibrato & sustained passages ("chỗ ngân")** in `src/audio/pitchDetector.ts`:
  - Added `isLocalVibrato()` slope-reversal detection and energy-aware `jumpThresh` / `confirmNeeded` in online segmentation (prevents chopping sung vibrato every 20ms).
  - Added iterative `mergeVibratoAndSustainedSegments` coalescing pass before contour generation: merges micro-splits, oscillating `A-B-C` triplets, short vibrato fragment clusters, and sustained+wobble tails while interpolating tiny unvoiced frame bridges seamlessly (keeps real melody steps between long steady notes separate).
- **Improved pitch curve fidelity**:
  - Relaxed 7-tap outlier killer (`0.95 → 1.25 st`), edge spike guard (`1.6 → 1.8 st`), and soft ceiling (`3.2 → 3.8 st`).
  - Tuned zero-phase Gaussian smoothing from `18ms → 13.5ms` sigma for silky, true-amplitude vibrato curves.
  - Increased contour sampling resolution (`240 → 320` points/note).
  - Tightened `drawSingleCurvePath` seam bridging in `src/components/PitchCanvas.tsx` to skip ugly vertical cliffs on hard cuts.
- **Added blank gap blobs (`isGap: true`)** for empty/unvoiced regions inside the clip (`>= 30ms`) with neutral translucent slate rendering, real quiet waveform envelope, zero pitch curve, zero sibilant stripes, and full bypass/exclusion across `renderer.ts`, `PitchCanvas.tsx`, `musicTheory.ts`, and `App.tsx`.
- **Synced C++ VST3 engine** (`Source/PitchEngine.cpp` & `vst3/Source/PitchEngine.cpp`) with the vibrato-safe online segmentation thresholds and `13.5ms` Gaussian curve smoothing.
- **Added AI handoff guide** (`AI_HANDOFF.md` + `AGENTS.md`) wired into `scripts/bump-version.mjs` so version bumps auto-sync here too.

### v1.2.12 (prior)
- Zoom left/right direction fix, hold-to-audition, `Nốt gốc` toggle, golden transition arc `30%–70%` hit area, Krumhansl-Schmuckler key detection, `MeLửa-dyne studio` logo, localStorage/PropertiesFile persistence, non-rippling Time Tool, Split tool `Gộp` merge hover.

---

## 5. Next Ideas / Open Backlog for Future AI
- Mirror the remaining `v1.2.15` Web DSP/UI upgrades into C++ `Source/` & `vst3/Source/` (then `diff -rq Source vst3/Source`):
  - Bidirectional clean-anchor pitch-mark locking, smooth `inGrainRate`/`halfWin` crossfade across `pitchRatio = 1.0`, bit-exact split seam bypass + symmetric overlapping crossfade, and integrated vibrato phase math (`evaluateVibratoState`) in C++ renderer.
  - `Rung gốc (modulationPct)` slider + `Phẳng` preset + live preview in C++ vibrato UI.
- Wire the `separationSensitivity` slider (`0..100`) into the C++ JUCE editor/plugin parameters so Cubase ARA2 users can adjust vibrato cohesion vs melisma separation identically to the Web editor.
- Verify the C++ ARA2 VST3 build on Windows GitHub Actions after pushing/syncing to `https://github.com/culuabase/Meluadyne-7` (auto-sync & version bump workflow preserved in `.github/workflows/build-ara-vst3.yml`).
- Remember: **always update `AI_HANDOFF.md`**, run `npm run bump`, remove `bun.lock` if recreated, and verify `npm run lint` + `npm run build` at the end of every session.
