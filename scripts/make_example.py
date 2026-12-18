"""Create a wholly synthetic document and grounded training-format example."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from scripts.ocr_grounded_kie import build_grounded_meta


def main():
    root = Path(__file__).resolve().parents[1]
    directory = root / "examples"
    directory.mkdir(exist_ok=True)
    page = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default()
    entries = [("SYNTHETIC RECEIPT", 40, 40), ("SAMPLE STORE", 40, 100), ("12.50", 420, 340)]
    blocks = []
    for index, (text, x, y) in enumerate(entries):
        draw.text((x, y), text, fill="black", font=font)
        bbox = list(draw.textbbox((x, y), text, font=font))
        blocks.append({
            "text": text, "bbox": bbox,
            "bbox_norm": [bbox[0]/640, bbox[1]/480, bbox[2]/640, bbox[3]/480],
            "confidence": 1.0, "reading_order": index,
        })
    page.save(directory / "document.png")
    answer = json.dumps({"store": "SAMPLE STORE", "total": "12.50"})
    sample = {
        "id": "synthetic-001", "image": "examples/document.png",
        "question": "Extract store and total as a JSON object. Return only JSON.",
        "answer": answer, "cot": "\n".join(item[0] for item in entries),
        "meta": {"grounded_kie": build_grounded_meta(answer_text=answer, ocr_blocks=blocks)},
    }
    (directory / "train.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")
    inference = {key: sample[key] for key in ("id", "image", "question", "answer")}
    (directory / "inference.jsonl").write_text(json.dumps(inference) + "\n", encoding="utf-8")
    print("Created synthetic examples (not benchmark data).")


if __name__ == "__main__":
    main()
