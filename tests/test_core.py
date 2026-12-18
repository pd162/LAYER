"""CPU checks for supervision semantics and release portability; no model weights."""
import ast
import copy
import json
from pathlib import Path
import unittest

import yaml
from models.text_to_image import LayoutToImageRenderer
from scripts.kie_metrics import aggregate
from scripts.ocr_grounded_kie import build_grounded_meta, build_field_block_alignment_targets
from scripts.runtime_paths import ROOT_DIR, normalize_config_paths, resolve_repo_path


def block(text, order, confidence=1.0):
    return {"text": text, "reading_order": order, "confidence": confidence,
            "bbox_norm": [0.1, 0.1 + order * 0.2, 0.8, 0.2 + order * 0.2]}


def targets(answer, blocks, **kwargs):
    return build_field_block_alignment_targets(
        answer, {"grounded_kie": build_grounded_meta(answer_text=answer, ocr_blocks=blocks)},
        min_match_score=0.98, min_ocr_confidence=0.9,
        unique_match_only=True, skip_ambiguous_spans=True, **kwargs,
    )


class GroundingChecks(unittest.TestCase):
    def test_positive_span(self):
        answer = json.dumps({"total": "12.50"})
        found = targets(answer, [block("12.50", 0), block("OTHER", 1)])
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["positive_reading_order"], 0)
        self.assertEqual(answer[found[0]["span_start"]:found[0]["span_end"]], "12.50")

    def test_unique_before_strict_threshold(self):
        # Two candidates pass 0.82; only one passes 0.98. Still ambiguous.
        answer = json.dumps({"code": "ABCDEFGHIJ"})
        self.assertEqual(targets(answer, [block("ABCDEFGHIJ", 0), block("ABCDEFGHIJK", 1)]), [])

    def test_confidence_and_repeated_answer(self):
        self.assertEqual(targets('{"total":"12.50"}', [block("12.50", 0, 0.89)]), [])
        self.assertEqual(targets('{"a":"12.50","b":"12.50"}', [block("12.50", 0)]), [])
        self.assertEqual(targets('{"a":"12.50"}', []), [])

    def test_max_examples(self):
        answer = json.dumps({"a": "APPLE", "b": "BREAD", "c": "COFFEE"})
        found = targets(answer, [block("APPLE", 0), block("BREAD", 1), block("COFFEE", 2)], max_examples=2)
        self.assertEqual(len(found), 2)


class ReleaseChecks(unittest.TestCase):
    def test_render_preserves_regions(self):
        renderer = LayoutToImageRenderer(image_size=256, font_size=12, padding=0)
        blocks = [block("TOP", 0), {**block("BOTTOM", 1), "bbox_norm": [0.6, 0.7, 0.9, 0.9]}]
        image = renderer.render_blocks(blocks, image_size=256).convert("L")
        self.assertEqual(image.size, (256, 256))
        self.assertLess(image.crop((20, 20, 210, 65)).getextrema()[0], 255)
        self.assertLess(image.crop((150, 175, 245, 240)).getextrema()[0], 255)
        self.assertEqual(image.crop((0, 110, 256, 150)).getextrema(), (255, 255))

    def test_metrics_wrong_value_and_extra_field(self):
        score = aggregate(['{"a":"1","b":"WRONG","c":"EXTRA"}'], ['{"a":"1","b":"2"}'])
        self.assertAlmostEqual(score["micro_precision"], 1/3)
        self.assertAlmostEqual(score["micro_recall"], 1/2)
        self.assertAlmostEqual(score["micro_f1"], 0.4)
        self.assertEqual(aggregate(['invalid'], ['{"a":"1"}'])["micro_f1"], 0.0)

    def test_relative_paths_and_configs(self):
        self.assertEqual(resolve_repo_path("data/train.jsonl"), str(ROOT_DIR / "data/train.jsonl"))
        for filename in ("stage1.yaml", "stage2.yaml"):
            config = yaml.safe_load((ROOT_DIR / "configs" / filename).read_text())
            before = copy.deepcopy(config)
            normalized = normalize_config_paths(config)
            self.assertEqual(config, before)
            self.assertTrue(Path(normalized["deepspeed"]["config_file"]).is_file())
            self.assertTrue(config["training"]["use_visual_layout_teacher"])
        self.assertTrue(config["training"]["use_copy_aux_loss"])

    def test_syntax_and_local_import_closure(self):
        for path in ROOT_DIR.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            compile(source, path.relative_to(ROOT_DIR).as_posix(), "exec")
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(("scripts.", "models.")):
                    target = ROOT_DIR.joinpath(*node.module.split("."))
                    self.assertTrue(target.with_suffix(".py").is_file() or (target / "__init__.py").is_file(), node.module)


if __name__ == "__main__":
    unittest.main()
