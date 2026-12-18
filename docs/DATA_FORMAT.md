# Training and inference formats

Each line is one JSON object. `answer` is a serialized JSON **string**.

```json
{
  "id": "synthetic-001",
  "image": "examples/document.png",
  "question": "Extract store and total as JSON.",
  "answer": "{\"store\": \"SAMPLE STORE\", \"total\": \"12.50\"}",
  "cot": "SAMPLE STORE\n12.50",
  "meta": {
    "grounded_kie": {
      "ocr_blocks": [
        {"text": "SAMPLE STORE", "bbox_norm": [0.1, 0.1, 0.5, 0.2], "confidence": 1.0, "reading_order": 0},
        {"text": "12.50", "bbox_norm": [0.7, 0.7, 0.9, 0.8], "confidence": 1.0, "reading_order": 1}
      ],
      "grounded_fields": []
    }
  }
}
```

`bbox_norm` is `[left, top, right, bottom]` normalized by page width/height,
with values in `[0, 1]`. `confidence` is the OCR confidence and `reading_order`
uniquely identifies each block. To populate `grounded_fields`, call:

```python
from scripts.ocr_grounded_kie import build_grounded_meta
sample["meta"] = {"grounded_kie": build_grounded_meta(
    answer_text=sample["answer"], ocr_blocks=blocks
)}
```

The builder retains up to 128 blocks by default. It matches scalar answer values
to OCR strings using an initial threshold of 0.82; the training loss applies its
stricter confidence/uniqueness/span gates. An empty `grounded_fields` list disables
the copy supervision for that sample. Missing OCR blocks also remove meaningful
layout-teacher supervision; supply both for training. `cot` is the historical
name for OCR text and is not a model input during standard inference.

For inference, only `image` and `question` are required. `id` and `answer` are
optional. Do not include OCR in the query when evaluating the OCR-free setting.
The entry point ignores any training metadata even if present. The included
`examples/train.jsonl` is a complete generated training example, while
`examples/inference.jsonl` omits OCR text and grounding metadata.
