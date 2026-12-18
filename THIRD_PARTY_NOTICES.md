# Third-party notices

This supplementary source is based on Render-of-Thought (RoT), an existing
public project: https://github.com/TencentBAC/RoT.
That link identifies the upstream dependency, not this submission's authors.
The inherited identifiers `CoTCompressor`, `RoT`, and `ROT_*` are retained for
source/checkpoint compatibility.

The supplied upstream copyright notice is reproduced unchanged in
`UPSTREAM_LICENSE.txt`: Copyright 2026 Yifan Wang.
The full Apache License, Version 2.0 is provided in `LICENSE`.
These third-party credits do not identify the authors of this submission.
Extraction and packaging modifications are listed in `docs/CHANGES.md`.

The source also builds on public Qwen vision-language model APIs and includes
a public Qwen implementation reference in `models/ocr_wrapper.py`. Historical
optional code supports DeepSeek-OCR. Training uses PyTorch, Transformers, PEFT,
and optionally DeepSpeed. These dependencies and separately obtained model
weights retain their own licenses. No third-party model weights, datasets, or
font binaries are distributed in this archive.
