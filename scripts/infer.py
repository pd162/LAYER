"""OCR-free inference: only document images and field queries reach the model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stage2.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stage1_checkpoint", required=True)
    parser.add_argument("--input", required=True, help="JSONL with image and question")
    parser.add_argument("--output", default="output/predictions.jsonl")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max_new_tokens must be positive")

    import yaml
    from scripts.runtime_paths import normalize_config_paths, resolve_repo_path
    from scripts.checkpoint import load_model

    with open(args.config, encoding="utf-8") as stream:
        config = normalize_config_paths(yaml.safe_load(stream))
    training = config["training"]
    # These optional historical branches are outside OCR-free inference.
    training["use_adaptive_routing"] = False
    training["use_copy_aux_loss"] = False
    training["use_field_block_alignment"] = False
    config.setdefault("data", {})["use_grounded_prompt"] = False
    model = load_model(
        resolve_repo_path(args.checkpoint), config, model_type="v2",
        stage1_checkpoint=resolve_repo_path(args.stage1_checkpoint), verbose=True,
    )
    input_path = Path(resolve_repo_path(args.input))
    output_path = Path(resolve_repo_path(args.output))
    if input_path == output_path:
        parser.error("Input and output must be different files")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(encoding="utf-8") as source, output_path.open("w", encoding="utf-8") as target:
        for index, line in enumerate(source):
            if not line.strip():
                continue
            record = json.loads(line)
            image_path = resolve_repo_path(record["image"])
            if not Path(image_path).is_file():
                raise FileNotFoundError(f"Missing image for sample {index}")
            prediction = model.generate(
                question_text=record["question"], image=image_path,
                max_new_tokens=args.max_new_tokens, temperature=0.0,
                max_vision_tokens=int(training["max_vision_tokens"]),
                sample_meta=None,
            )
            result = {"id": record.get("id", index), "prediction": prediction}
            # Ground truth is copied only for offline scoring after generation.
            if "answer" in record:
                result["ground_truth"] = record["answer"]
            target.write(json.dumps(result, ensure_ascii=False) + "\n")
            target.flush()


if __name__ == "__main__":
    main()
