"""Optional real Ultralytics preprocessing tests; skipped without training dependencies."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from test_pose_augmentation import make_dataset, prep


@unittest.skipUnless(importlib.util.find_spec("ultralytics") and importlib.util.find_spec("yaml"),
                     "Training dependencies not installed")
class TrainingTests(unittest.TestCase):
    def test_random_recipe_dataset_and_recipe_integrity(self) -> None:
        import train_pose

        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            output = parent / "prepared"
            prep.build_dataset(root, splits, output, None, previews=0, eval_angles=[],
                               recipe={"scale_range": [.8, 1.2], "blur_kernel_max": 3, "noise_fraction_max": .001})
            config = train_pose.check_dataset(output / "data.yaml")
            train_pose.check_preprocessing(output / "data.yaml", config)
            path = output / "augmentation_recipe.json"
            recipe = json.loads(path.read_text())
            recipe["multiplier"] += 1
            path.write_text(json.dumps(recipe))
            with self.assertRaisesRegex(ValueError, "recipe changed"):
                train_pose.check_dataset(output / "data.yaml")

    def test_rejected_view_coverage_and_eval_yaml_integrity(self) -> None:
        import train_pose

        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            label = root / "train/labels/clip_b_f00000.txt"
            rows = prep.read_labels(label, 640, 480)
            rows[0, 1:5] = [.5, .5, 1., 1.]
            label.write_text(prep.label_text(rows))
            output = parent / "prepared"
            prep.build_dataset(root, splits, output, [], previews=0, eval_angles=[45])
            config = train_pose.check_dataset(output / "data.yaml")
            train_pose.check_preprocessing(output / "data.yaml", config)
            views = train_pose.evaluation_views(output)
            empty = next(v for v in views if v["split"] == "val")
            self.assertEqual(empty["retained_count"], 0)
            kept = next(v for v in views if v["retained_count"])
            view_yaml = output / kept["data_yaml"]
            view_yaml.write_text(view_yaml.read_text() + "download: unexpected\n")
            with self.assertRaisesRegex(ValueError, "Evaluation YAML"):
                train_pose.check_dataset(output / "data.yaml")

    def test_worst_angle_uses_pose_metric_and_skips_empty_views(self) -> None:
        import train_pose

        results = [{"angle_ccw_degrees": 0, "source_count": 10, "retained_count": 10,
                    "status": "evaluated", "metrics": {"metrics/mAP50-95(P)": .6}},
                   {"angle_ccw_degrees": 45, "source_count": 10, "retained_count": 8,
                    "status": "evaluated", "metrics": {"metrics/mAP50-95(P)": .2}},
                   {"angle_ccw_degrees": 90, "source_count": 10, "retained_count": 0,
                    "status": "no_accepted_samples", "metrics": None}]
        worst = train_pose.worst_angle(results)
        self.assertEqual(worst["angle_ccw_degrees"], 45)
        self.assertEqual(worst["retained_count"], 8)
        self.assertEqual(worst["source_count"], 10)
        self.assertIsNone(train_pose.worst_angle(results[2:]))

    def test_forward_guard_and_checkpoint_portability(self) -> None:
        import io
        from types import SimpleNamespace

        import torch
        import train_pose

        trainer = SimpleNamespace(model=torch.nn.Identity(), geometry_forward_checks=0)
        train_pose.attach_forward_guard(trainer)
        trainer.model(torch.zeros(1, 3, 640, 640))
        self.assertEqual(trainer.geometry_forward_checks, 1)
        with self.assertRaisesRegex(ValueError, "640x640"):
            trainer.model(torch.zeros(1, 3, 320, 320))
        train_pose.attach_forward_guard(trainer)  # OOM retry must not accumulate hooks.
        self.assertEqual(len(trainer.model._forward_pre_hooks), 1)
        train_pose.detach_forward_guard(trainer)
        self.assertEqual(len(trainer.model._forward_pre_hooks), 0)
        torch.save(trainer.model, io.BytesIO())  # No runtime closure left inside a saved model.

    def test_actual_preprocessing_keeps_pixels_and_labels(self) -> None:
        import train_pose

        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            output = parent / "prepared"
            prep.build_dataset(root, splits, output, [45, 90], previews=0)
            config = train_pose.check_dataset(output / "data.yaml")
            train_pose.check_preprocessing(output / "data.yaml", config)
            # A one-pixel mutation with the same dimensions must be rejected by the training preflight.
            record = json.loads((output / "manifest.jsonl").read_text().splitlines()[0])
            image = output / record["image"]
            pixels = prep.read_image(image)
            pixels[0, 0] = 255
            image.unlink()
            prep.write_image(image, pixels)
            with self.assertRaisesRegex(ValueError, "changed since preparation"):
                train_pose.check_dataset(output / "data.yaml")


if __name__ == "__main__":
    unittest.main()
