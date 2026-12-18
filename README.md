# LAYER — Layout-Aware Latent Evidence Reasoning for OCR-Free Key Information Extraction

Core code accompanying **Layout-Aware Latent Evidence Reasoning for OCR-Free
Key Information Extraction**. This archive extracts the model, layout renderer,
grounding supervision, training loop, checkpoint loader, and OCR-free inference
from the supplied research source. It contains no submission author metadata,
private storage configuration, model weights, or benchmark documents.

The archive includes presets for the two training stages, an inference entry
point, and synthetic examples illustrating the expected data format.

## Code map

| Component | Location |
| --- | --- |
| Parallel latent prediction and two-pass answer training | `models/cot_compressor.py`: `forward`, `generate` |
| Latent projection head, trainable special embeddings, LoRA setup | `models/cot_compressor_v2.py`: `CoTCompressorV2` |
| Layout teacher rendering | `models/text_to_image.py`: `LayoutToImageRenderer` |
| Frozen visual pathway and image/query prefixes | `models/ocr_wrapper.py`: `OCRVisionEncoder` |
| LFA losses | `models/loss.py`: `StableLossFunctions` |
| Reliable field/OCR matching | `scripts/ocr_grounded_kie.py`: `build_field_grounding`, `build_field_block_alignment_targets` |
| CGCL | `models/cot_compressor.py`: `_compute_copy_aux_loss` |
| Two-stage training and checkpoint saving | `scripts/train.py` |
| Checkpoint reconstruction/loading | `scripts/checkpoint.py` |
| Image/query-only inference | `scripts/infer.py` |
| Generic JSON field metrics | `scripts/kie_metrics.py`, `scripts/score.py` |

Historical internal names are retained to avoid breaking checkpoint keys.
Public upstream credit is separated in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## CPU inspection

Use Python 3.10 or later, and run commands from this directory:

```bash
python -m pip install -r requirements-inspect.txt
python -m unittest discover -s tests -v
python -m scripts.make_example
```

The bundled `examples/document.png` and JSONL files are entirely synthetic.
These checks exercise matching, reliability gates, rendering, paths, and metrics;
they do not download a backbone or validate GPU training.

## Training environment

Training requires a suitable Linux/CUDA environment and locally downloaded model
weights. Install a matching CUDA build of PyTorch and torchvision, then the
remaining dependencies in `requirements.txt`. This dependency list is not an
exact environment lock from the original experiments.

The source uses Qwen3.5-specific Transformers classes, cache APIs, and an internal
Gated DeltaNet helper. Use a Transformers build that exposes these APIs. The public
[Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-2B#hugging-face-transformers)
provides installation guidance.

Set local resource paths explicitly:

```bash
export ROT_LLM_MODEL_PATH="/path/to/local/base_model"
export ROT_TRAIN_FILE="/path/to/train.jsonl"
export ROT_TEST_FILE="/path/to/test.jsonl"
export LAYER_FONT_PATH="/path/to/font-with-required-character-coverage.ttf"
```

The presets use a Qwen3.5-2B-style setup. No weights are bundled. The model path
must be a local directory, not a Hub identifier. For multilingual teacher text,
provide a font with the required glyphs; no font binaries are included. System
font fallback supports inspection, but changing fonts changes rendered targets.

Training records follow [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md). Paths inside
records should be absolute local paths or relative to this directory. Use OCR
metadata only for training. Dataset conversion, OCR execution, and dataset-specific
benchmark protocols are outside this core archive.

Stage I (frozen backbone, latent interface initialization):

```bash
python -m scripts.train --config configs/stage1.yaml --disable_run_subdir
```

Stage II (LoRA, latent bridge, answer loss and auxiliary supervision):

```bash
python -m scripts.train --config configs/stage2.yaml --disable_run_subdir \
  --stage1_checkpoint output/checkpoints/stage1/checkpoint_epoch_3
```

For distributed execution, select a GPU count appropriate for your machine and
use the supplied DeepSpeed configuration, for example:

```bash
deepspeed --num_gpus 2 scripts/train.py --config configs/stage1.yaml \
  --deepspeed_config configs/deepspeed_config.json --disable_run_subdir
```

For Stage II, use `configs/deepspeed_config_zero3_offload.json` with the Stage-II
arguments above. GPU counts here are command examples, not memory guarantees.
Adjust batch size and accumulation to your hardware and experimental protocol.

## OCR-free inference and scoring

```bash
python -m scripts.infer --config configs/stage2.yaml \
  --checkpoint output/checkpoints/stage2/checkpoint_epoch_3 \
  --stage1_checkpoint output/checkpoints/stage1/checkpoint_epoch_3 \
  --input examples/inference.jsonl --output output/predictions.jsonl
python -m scripts.score --predictions output/predictions.jsonl
```

Only `image` and `question` are supplied to `model.generate`. The entry point
does not read OCR annotations, pass grounding metadata, or repair predictions
using an answer schema. Optional ground truth is copied into output for offline
scoring after generation. The generic metric implementation reports JSON parse
rate and field-level matching, **not all benchmark-specific metrics or ANLS**.
The synthetic example demonstrates format only; it is not a quality benchmark.

## Release contents

The archive excludes historical launchers, experiment variants, website assets,
bundled fonts, real datasets, outputs, credentials, source-control history, and
machine metadata. `MANIFEST.sha256` records every submitted file except itself.
See [docs/CHANGES.md](docs/CHANGES.md) for source preparation changes.
