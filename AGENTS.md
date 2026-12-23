# AGENTS.md

Before making any edits to this repository, read **`AI_HANDOFF.md`** for the full architecture, invariants, current version, dual `Source/` + `vst3/Source/` sync rules, and recent changelog.

## Mandatory After Every Change
1. **ALWAYS update `AI_HANDOFF.md`** (Changelog, Key File Map if changed, and Open Backlog) so the next AI account can continue seamlessly without losing context.
2. Keep `Source/` and `vst3/Source/` **100% identical** whenever C++ files change.
3. Use **npm** only (delete `bun.lock` if any tool regenerates it).
4. Run:
```bash
npm run bump
```
(automatically updates versions across Web, VST3 CMake/C++, build scripts, `public/sw.js`, GitHub Actions, `README_GITHUB_BUILD.md`, and `AI_HANDOFF.md`).
5. Verify with `npm run lint` and `npm run build`.
