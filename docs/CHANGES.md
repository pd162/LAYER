# Extraction changes

- Selected the model, renderer, losses, grounding helpers, training loop, and
  checkpoint loader. Retained inherited names and checkpoint layouts.
- Removed model visualization/compression-report helpers and the renderer's
  standalone demo. These are not called by the retained training/inference path.
- Extracted checkpoint utilities from the old evaluation entry point into
  `scripts/checkpoint.py`; updated the trainer's resume import accordingly.
- Added a small image/query-only inference CLI and separate generic metric CLI.
- Replaced private storage remapping and sibling-project discovery with explicit
  repository-relative/local paths and environment overrides.
- Replaced font-binary discovery with `LAYER_FONT_PATH` and generic system fallbacks.
  No original font binaries are distributed.
- Made package exports lazy so rendering can be inspected without importing torch.
- Selected one layout-teacher Stage-I preset and one copy-auxiliary Stage-II preset,
  renamed them, and changed resource/output paths. Algorithm settings are retained.
- Added English documentation, synthetic format examples, CPU checks, a dependency
  inventory, full Apache-2.0 text, and explicit third-party attribution.
- Translated source comments, docstrings, messages, examples, and instruction
  prompts into English. Unicode compatibility rules retain their original values
  through escape sequences.
- Excluded source website/README, original data examples, launchers, visualization
  assets, unrelated baseline/data-conversion scripts, and all machine artifacts.

No training objective or core forward/generation computation was rewritten.
Files with source edits carry a supplementary-release notice. The original
source directory is not part of the archive and was not modified by extraction.
