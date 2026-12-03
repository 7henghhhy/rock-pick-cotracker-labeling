"""Random composed variants: synchronized geometry, replay, limits and provenance."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from test_pose_augmentation import make_dataset, prep

recipe_ops = prep.recipe_ops


class RecipeTests(unittest.TestCase):
    def test_recipe_mutations_do_not_change_global_defaults(self) -> None:
        first = recipe_ops.validate_recipe({})
        first["scale_range"][0] = .5
        self.assertEqual(recipe_ops.validate_recipe({})["scale_range"], [1, 1])

    def test_sampling_is_reproducible_and_within_ranges(self) -> None:
        recipe = recipe_ops.validate_recipe({"scale_range": [.8, 1.2], "blur_kernel_max": 5,
                                             "noise_fraction_max": .001, "translate_fraction": [.1, .1]})
        first = recipe_ops.sample_parameters(recipe, "video/frame.png", 1, 0)
        recipe_ops.sample_parameters(recipe, "other/frame.png", 2, 3)
        self.assertEqual(first, recipe_ops.sample_parameters(recipe, "video/frame.png", 1, 0))
        self.assertNotEqual(first, recipe_ops.sample_parameters(recipe, "video/frame.png", 2, 0))
        self.assertTrue(-180 <= first["angle_ccw_degrees"] <= 180)
        self.assertTrue(.8 <= first["scale"] <= 1.2)
        self.assertTrue(all(-64 <= x <= 64 for x in first["translate_pixels"]))
        self.assertIn(first["blur_kernel"], (1, 3, 5))

    def test_invalid_recipes_are_rejected(self) -> None:
        for value in ({"unknown": 3}, {"multiplier": 0}, {"multiplier": True},
                      {"blur_kernel_max": 2}, {"scale_range": [0, 1]},
                      {"brightness_fraction": [-2, .1]}, {"rotation_degrees": [20, -20]},
                      {"noise_fraction_max": float("nan")}, {"translate_fraction": [0, -1]}, []):
            with self.assertRaises(ValueError):
                recipe_ops.validate_recipe(value)

    def test_scaled_and_flipped_points_share_the_pixel_transform(self) -> None:
        pad, _ = prep.geometry(640, 480, 0)
        params = recipe_ops.identity_parameters(37)
        params.update(scale=.8, horizontal_flip=True, translate_pixels=[12, -9])
        matrix = recipe_ops.compose_matrix(pad, params)
        points = np.array([[280., 220.], [350., 270.]])
        output = prep.transform_points(points, matrix)
        self.assertAlmostEqual(np.linalg.norm(output[1] - output[0]), .8 * np.linalg.norm(points[1] - points[0]))
        np.testing.assert_allclose(prep.transform_points(output, np.linalg.inv(matrix)), points, atol=1e-10)
        # Both labels and image use this matrix; no left/right keypoint identity swapping.
        flip = recipe_ops.identity_parameters()
        flip["horizontal_flip"] = True
        point = prep.transform_points(np.array([[100., 200.]]), recipe_ops.compose_matrix(pad, flip))
        np.testing.assert_allclose(point, [[539, 280]])

    def test_brightness_is_additive_and_padding_stays_black(self) -> None:
        image = np.full((10, 10, 3), 100, np.uint8)
        support = np.zeros((10, 10), np.uint8)
        support[2:8, 2:8] = 255
        params = recipe_ops.identity_parameters()
        params["brightness_fraction"] = .1
        out = recipe_ops.photometric(image, support, params)
        np.testing.assert_array_equal(out[3, 3], [126, 126, 126])
        self.assertFalse(out[support == 0].any())
        np.testing.assert_array_equal(image, 100)  # Source is not edited in place.

    def test_noise_replay_and_blur(self) -> None:
        image = np.full((100, 100, 3), 100, np.uint8)
        support = np.full((100, 100), 255, np.uint8)
        support[:10] = 0
        params = recipe_ops.identity_parameters()
        params.update(noise_fraction=.5, noise_seed=123)
        a = recipe_ops.photometric(image, support, params)
        b = recipe_ops.photometric(image, support, params)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(a[:10].any())
        self.assertGreater(np.sum(a[10:] == 255), 100)
        image[:] = 0
        image[50, 50] = 255
        params = recipe_ops.identity_parameters()
        params["blur_kernel"] = 3
        blurred = recipe_ops.photometric(image, support, params)
        self.assertLess(blurred[50, 50, 0], 255)
        self.assertGreater(blurred[49, 50, 0], 0)


class RandomBuildTests(unittest.TestCase):
    def test_three_x_keeps_original_and_two_composed_variants(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            recipe = recipe_ops.validate_recipe({"scale_range": [.8, 1.2], "blur_kernel_max": 3})
            first = parent / "first"
            summary = prep.build_dataset(root, splits, first, None, previews=0, eval_angles=[], recipe=recipe)
            self.assertEqual(summary["output_counts"], {"train": 3, "val": 1, "test": 1})
            self.assertEqual(summary["missing_train_variants"], 0)
            records = [json.loads(x) for x in (first / "manifest.jsonl").read_text().splitlines()]
            train = [r for r in records if r["split"] == "train"]
            self.assertEqual([r["variant_index"] for r in train], [0, 1, 2])
            self.assertEqual(train[0]["scale"], 1)
            self.assertEqual(train[0]["angle_ccw_degrees"], 0)
            self.assertEqual(json.loads((first / "augmentation_recipe.json").read_text()), recipe)
            for record in train:
                source = prep.read_image(first / record["original_image"])
                h, w = source.shape[:2]
                src_labels = prep.read_labels(first / record["original_label"], w, h)
                parameters = record["augmentation_parameters"]
                matrix, _ = prep.geometry(w, h, 0)
                matrix = recipe_ops.compose_matrix(matrix, parameters)
                expected = cv2.warpAffine(source, matrix[:2], (640, 640), borderMode=cv2.BORDER_CONSTANT)
                support = cv2.warpAffine(np.full((h, w), 255, np.uint8), matrix[:2], (640, 640))
                expected = recipe_ops.photometric(expected, support, parameters)
                np.testing.assert_array_equal(expected, prep.read_image(first / record["image"]))
                self.assertEqual(prep.label_text(prep.transform_labels(src_labels, w, h, matrix)),
                                 (first / record["label"]).read_text())
                np.testing.assert_allclose(matrix, record["source_to_output"])
            second = parent / "second"
            prep.build_dataset(root, splits, second, None, previews=0, eval_angles=[], recipe=recipe)
            self.assertEqual((first / "manifest.jsonl").read_bytes(), (second / "manifest.jsonl").read_bytes())
            for record in records:
                self.assertEqual(prep.sha256(first / record["image"]), prep.sha256(second / record["image"]))

    def test_noop_duplicates_are_bounded_and_report_shortfall(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            recipe = recipe_ops.validate_recipe({"rotation_degrees": [0, 0], "brightness_fraction": [0, 0],
                                                "max_attempts_per_variant": 2})
            summary = prep.build_dataset(root, splits, parent / "prepared", None, previews=0, eval_angles=[], recipe=recipe)
            self.assertEqual(summary["output_counts"]["train"], 1)
            self.assertEqual(summary["requested_train_outputs"], 3)
            self.assertEqual(summary["duplicates_skipped"], 4)
            self.assertEqual(summary["missing_train_variants"], 2)

    def test_invalid_mode_fails_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            out = parent / "prepared"
            with self.assertRaisesRegex(ValueError, "not both"):
                prep.build_dataset(root, splits, out, [45], recipe=recipe_ops.DEFAULT_RECIPE)
            self.assertFalse(out.exists())

    def test_multiplier_one_is_a_preprocessed_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            summary = prep.build_dataset(root, splits, parent / "prepared", None, previews=0, eval_angles=[45],
                                         recipe={"multiplier": 1})
            self.assertEqual(summary["output_counts"], {"train": 1, "val": 1, "test": 1})
            self.assertEqual(sum(summary["evaluation_output_counts"].values()), 2)


if __name__ == "__main__":
    unittest.main()
