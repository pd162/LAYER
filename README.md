# LAYER: Layout-Aware Latent Evidence Reasoning for OCR-Free Key Information Extraction

<p align="center">
  <strong>ICLR 2027</strong><br>
  Jiahao Lyu · Daiqing Wu · Liang Li · Can Ma · Yu Zhou
</p>

<p align="center">
  📄 <a href="https://openreview.net/pdf?id=9IrVsGwao9">Paper</a> ·
  📖 <a href="https://openreview.net/forum?id=9IrVsGwao9">OpenReview</a> ·
  📊 <a href="#performance-highlights">Results</a> ·
  🚀 <a href="#quick-start">Quick Start</a> ·
  📝 <a href="#citation">Citation</a>
</p>

## 📰 News

- 🎉 **LAYER has been accepted to ICLR 2027!**
- We have released the core implementation, two-stage training configurations, and a synthetic document example.

## Abstract

A receipt may show a subtotal, tax, and a final total in the same column. To extract the total, a model must connect the right amount to its label using the page layout. How can we teach a vision-language model to make that connection without running OCR on every document?

**LAYER** uses OCR during training to teach the model where to find evidence for each requested field. Given a document image and a query, the model predicts a fixed number of latent tokens in parallel. It then uses those tokens alongside the image and query to generate a structured answer. **Inference requires only the image and query.**

## How LAYER Works

![LAYER architecture showing parallel latent prediction, layout-aware supervision, and structured answer generation](assets/LAYER-Figure2.png)

- **Layout-aware Feature Alignment (LFA)** renders OCR text at its original page positions and aligns the predicted latent tokens with visual features of the rendered page.
- **Confidence-Gated Contrastive Learning (CGCL)** links each answer value to the OCR regions that support it. A confidence gate filters uncertain matches during training.
- **Parallel latent prediction** gives the language model a fixed-length representation of the evidence, independent of how many OCR blocks appear on the page.

## Performance Highlights

LAYER improves pooled micro-F1 by **1.66–3.45 percentage points** over answer-only supervised fine-tuning (SFT) across three backbone sizes. The largest gain occurs on the smallest model.

| Backbone | Micro-F1 · SFT | Micro-F1 · LAYER | Gain | ANLS · SFT | ANLS · LAYER | Gain |
|:---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | 81.70 | **85.15** | +3.45 | 91.30 | **94.27** | +2.97 |
| Qwen3.5-2B | 85.87 | **87.81** | +1.94 | 94.36 | **95.92** | +1.56 |
| Qwen3.5-4B | 88.32 | **89.98** | +1.66 | 95.35 | **96.89** | +1.54 |

Scores are percentages and gains are percentage points. See [Table 3 of the paper](https://openreview.net/pdf?id=9IrVsGwao9#page=8) for the comparison.

## Quick Start

Clone the repository and run the CPU tests with Python 3.10 or later.

```bash
git clone https://github.com/pd162/LAYER.git
cd LAYER
python -m pip install -r requirements-inspect.txt
python -m unittest discover -s tests -v
```

The tests cover field matching, confidence gates, rendering, paths, and scoring. They run without model weights or a GPU.

### Example

The [sample receipt](examples/document.png) illustrates the input and expected output in [examples/inference.jsonl](examples/inference.jsonl).

**Query** — Extract store and total as a JSON object. Return only JSON.

```json
{"store": "SAMPLE STORE", "total": "12.50"}
```

See [examples/train.jsonl](examples/train.jsonl) for the same receipt with training annotations and [Data Format](docs/DATA_FORMAT.md) for the complete schema.

## Training

### Environment

Training requires a suitable Linux/CUDA environment and locally downloaded model
weights. Install a matching CUDA build of PyTorch and torchvision, then the
remaining dependencies in `requirements.txt`. This dependency list is not an
exact environment lock from the original experiments.

The source uses Qwen3.5-specific Transformers classes, cache APIs, and an internal
Gated DeltaNet helper. Use a Transformers build that exposes these APIs. The public
[Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-2B#hugging-face-transformers)
provides installation guidance.

```bash
python -m pip install -r requirements.txt
```

### Prepare the model and data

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
benchmark protocols are outside this repository.

### Stage I · Initialize the latent interface with a frozen backbone

```bash
python -m scripts.train --config configs/stage1.yaml --disable_run_subdir
```

### Stage II · Jointly train the latent bridge and LoRA adapters

```bash
python -m scripts.train --config configs/stage2.yaml --disable_run_subdir \
  --stage1_checkpoint output/checkpoints/stage1/checkpoint_epoch_3
```

### Distributed training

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


## Acknowledgments

LAYER builds on [Render-of-Thought](https://github.com/TencentBAC/RoT) and [Qwen3.5](https://huggingface.co/collections/Qwen/qwen35). We thank the authors for sharing their work. 

## Citation

If you use LAYER in your research, please cite our paper.

```bibtex
@inproceedings{lyu2027layer,
  title     = {Layout-Aware Latent Evidence Reasoning for {OCR}-Free Key Information Extraction},
  author    = {Lyu, Jiahao and Wu, Daiqing and Li, Liang and Ma, Can and Zhou, Yu},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=9IrVsGwao9}
}
```

## License

This repository is licensed under [Apache 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream credits and licensing details.
