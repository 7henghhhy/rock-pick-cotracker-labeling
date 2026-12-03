"""Geometry and dataset integration checks; synthetic data, no tracking/network/GPU."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_pose_dataset as prep


def make_source(root: Path, name: str, color: int = 100, width: int = 640, height: int = 480) -> Path:
    image = root / "train/images" / f"{name}_f00000.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    labels = root / "train/labels"
    labels.mkdir(parents=True, exist_ok=True)
    pixels = np.full((height, width, 3), color, np.uint8)
    points = np.array([[280, 215], [310, 215], [350, 215], [315, 240], [315, 280]], dtype=float)
    for point in points:
        cv2.circle(pixels, tuple(point.astype(int)), 3, (0, 0, 255), -1)
    prep.write_image(image, pixels)
    box = [0, 315 / width, 245 / height, 100 / width, 100 / height]
    row = np.r_[box, np.column_stack([points / [width, height], np.full(5, 2)]).ravel()]
    (labels / f"{name}_f00000.txt").write_text(prep.label_text(row[None]))
    return image


def make_dataset(parent: Path) -> tuple[Path, Path]:
    root = parent / "raw"
    for index, name in enumerate(("clip_a", "clip_b", "clip_c")):
        make_source(root, name, 100 + index * 30)
    splits = parent / "splits.csv"
    prep.index_sources(root, splits)
    with splits.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row, split in zip(rows, prep.SPLITS):
        row["split"] = split
    with splits.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "group", "split"])
        writer.writeheader()
        writer.writerows(rows)
    return root, splits


class GeometryTests(unittest.TestCase):
    def test_padding_does_not_resize_pixels_or_points(self) -> None:
        image = np.random.default_rng(42).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        matrix, padding = prep.geometry(640, 480, 0)
        out = cv2.warpAffine(image, matrix[:2], (640, 640), borderMode=cv2.BORDER_CONSTANT)
        self.assertEqual(padding, [0, 80, 0, 80])
        np.testing.assert_array_equal(out[80:560], image)
        self.assertFalse(out[:80].any())
        self.assertFalse(out[560:].any())
        np.testing.assert_allclose(prep.transform_points(np.array([[10, 20]]), matrix), [[10, 100]])

    def test_portrait_and_odd_padding(self) -> None:
        _, pad = prep.geometry(480, 640, 0)
        self.assertEqual(pad, [80, 0, 80, 0])
        _, pad = prep.geometry(639, 477, 0)
        self.assertEqual(pad, [0, 81, 1, 82])
        with self.assertRaises(ValueError):
            prep.geometry(641, 480, 0)

    def test_pixel_and_point_rotation_share_opencv_convention(self) -> None:
        image = np.zeros((480, 640, 3), np.uint8)
        image[200, 400] = (255, 255, 255)
        matrix, _ = prep.geometry(640, 480, 90)
        result = cv2.warpAffine(image, matrix[:2], (640, 640))
        x, y = np.round(prep.transform_points(np.array([[400., 200.]]), matrix)[0]).astype(int)
        np.testing.assert_array_equal(result[y, x], [255, 255, 255])

    def test_distances_inverse_and_invisible_slots(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = make_source(root, "clip")
            rows = prep.read_labels(image.parent.parent / "labels/clip_f00000.txt", 640, 480)
            rows[0, 7] = 1  # labeled but occluded: retain identity and visibility 1.
            rows[0, 17:20] = [0, 0, 0]
            source = rows[0, 5:].reshape(5, 3)
            active = source[:, 2] > 0
            source_points = source[active, :2] * [640, 480]
            for angle in (0, 45, 90, 137, 180, 270):
                matrix, _ = prep.geometry(640, 480, angle)
                out = prep.transform_labels(rows, 640, 480, matrix)
                points = out[0, 5:].reshape(5, 3)
                transformed = points[active, :2] * 640
                np.testing.assert_array_equal(points[:, 2], source[:, 2])
                np.testing.assert_array_equal(points[-1], [0, 0, 0])
                np.testing.assert_allclose(prep.transform_points(transformed, np.linalg.inv(matrix)), source_points, atol=1e-10)
                np.testing.assert_allclose(np.linalg.norm(transformed[:, None] - transformed, axis=-1),
                                           np.linalg.norm(source_points[:, None] - source_points, axis=-1), atol=1e-10)

    def test_outside_box_rejects_whole_variant(self) -> None:
        rows = np.array([[0, .5, .5, 1, 1] + [0, 0, 0] * 5], dtype=float)
        matrix, _ = prep.geometry(640, 480, 45)
        with self.assertRaisesRegex(ValueError, "target_box_outside_canvas"):
            prep.transform_labels(rows, 640, 480, matrix)

    def test_multiple_instances_and_negative_image(self) -> None:
        rows = np.array([[0, .5, .5, .1, .1] + [.5, .5, 2] * 5] * 2)
        matrix, _ = prep.geometry(640, 480, 45)
        self.assertEqual(prep.transform_labels(rows, 640, 480, matrix).shape, (2, 20))
        self.assertEqual(prep.transform_labels(np.empty((0, 20)), 640, 480, matrix).shape, (0, 20))

    def test_invalid_labels_fail_instead_of_silent_repair(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            label = Path(temp) / "bad.txt"
            for text in ("0 0.5", " ".join(["nan"] * 20),
                         prep.label_text(np.array([[1, .5, .5, .5, .5] + [.5, .5, 2] * 5])),
                         prep.label_text(np.array([[0, .5, .5, .5, .5] + [.5, .5, 3] * 5]))):
                label.write_text(text)
                with self.assertRaises(ValueError):
                    prep.read_labels(label, 640, 480)


class DatasetTests(unittest.TestCase):
    def test_full_export_roundtrip_and_source_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            before = {str(p): prep.sha256(p) for p in root.rglob("*") if p.is_file()}
            out = parent / "prepared"
            summary = prep.build_dataset(root, splits, out, [45, 90, -90, 360], previews=2)
            self.assertEqual(summary["output_counts"], {"train": 4, "val": 1, "test": 1})
            self.assertTrue(summary["complete"])
            self.assertEqual(before, {str(p): prep.sha256(p) for p in root.rglob("*") if p.is_file()})
            records = [json.loads(x) for x in (out / "manifest.jsonl").read_text().splitlines()]
            for row in records:
                image = prep.read_image(out / row["image"])
                self.assertEqual(image.shape, (640, 640, 3))
                prep.read_labels(out / row["label"], 640, 640)
                self.assertEqual(prep.sha256(out / row["original_image"]), row["image_sha256"])
                self.assertEqual(prep.sha256(out / row["original_label"]), row["label_sha256"])
                np.testing.assert_allclose(np.array(row["output_to_source"]) @ np.array(row["source_to_output"]),
                                           np.eye(3), atol=1e-10)
                self.assertEqual(image[0, 0].tolist(), [0, 0, 0])
            self.assertNotIn("path:", (out / "data.yaml").read_text())
            self.assertEqual(len(list((out / "previews").glob("*.png"))), 8)
            with self.assertRaises(FileExistsError):
                prep.build_dataset(root, splits, out, [45])

    def test_rejections_are_logged_without_losing_original(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            p = root / "train/labels/clip_a_f00000.txt"
            row = prep.read_labels(p, 640, 480)
            row[0, 1:5] = [.5, .5, 1., 1.]
            p.write_text(prep.label_text(row))
            out = parent / "prepared"
            summary = prep.build_dataset(root, splits, out, [45])
            self.assertEqual(summary["rejected_count"], 1)
            self.assertEqual(summary["output_counts"]["train"], 1)
            self.assertIn("target_box_outside_canvas", (out / "rejected.jsonl").read_text())

    def test_group_leakage_and_byte_duplicate_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            with splits.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            rows[1]["group"] = rows[0]["group"]
            with splits.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["image", "group", "split"])
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "Group"):
                prep.load_assignments(root, splits)
            rows[1]["group"] = "other"
            with splits.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["image", "group", "split"])
                writer.writeheader()
                writer.writerows(rows)
            (root / rows[1]["image"]).write_bytes((root / rows[0]["image"]).read_bytes())
            with self.assertRaisesRegex(ValueError, "Identical image bytes"):
                prep.load_assignments(root, splits)

    def test_bad_csv_creates_no_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            splits.write_text(splits.read_text().replace(",train", ","))
            out = parent / "prepared"
            with self.assertRaises(ValueError):
                prep.build_dataset(root, splits, out, [45])
            self.assertFalse(out.exists())

    def test_index_no_overwrite_and_missing_label(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            with self.assertRaises(FileExistsError):
                prep.index_sources(root, splits)
            (root / "train/labels/clip_a_f00000.txt").unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                prep.discover(root)


class AutomaticSplitTests(unittest.TestCase):
    def test_forty_videos_get_32_4_4_groups(self) -> None:
        sizes = {f"video_{i:02d}": 10 for i in range(40)}
        allocation, report = prep.allocate_groups(sizes, [80, 10, 10], 42)
        self.assertEqual(report["group_counts"], {"train": 32, "val": 4, "test": 4})
        self.assertEqual(report["image_counts"], {"train": 320, "val": 40, "test": 40})
        self.assertEqual(set(allocation), set(sizes))

    def test_reproducible_independent_of_discovery_order(self) -> None:
        sizes = {f"video_{i:02d}": i + 1 for i in range(20)}
        first, report = prep.allocate_groups(sizes, [80, 10, 10], 42)
        repeated, _ = prep.allocate_groups(dict(reversed(list(sizes.items()))), [80, 10, 10], 42)
        different, _ = prep.allocate_groups(sizes, [80, 10, 10], 13)
        self.assertEqual(first, repeated)
        self.assertNotEqual(first, different)
        self.assertEqual(sum(report["image_counts"].values()), sum(sizes.values()))

    def test_unequal_video_sizes_can_still_balance_images(self) -> None:
        # Eight train groups must collectively contain 80 frames, one val/test group 10 each.
        sizes = {"large_a": 10, "large_b": 10, "large_c": 45,
                 **{f"small_{i}": 5 for i in range(7)}}
        _, report = prep.allocate_groups(sizes, [80, 10, 10], 42)
        self.assertEqual(report["image_counts"], {"train": 80, "val": 10, "test": 10})

    def test_small_dataset_and_invalid_parameters(self) -> None:
        _, report = prep.allocate_groups({"a": 100, "b": 10, "c": 1}, [80, 10, 10], 42)
        self.assertEqual(report["group_counts"], {"train": 1, "val": 1, "test": 1})
        self.assertNotEqual(report["image_fractions"], report["target_fractions"])
        for sizes, ratios in (({"a": 1, "b": 1}, [80, 10, 10]),
                              ({"a": 0, "b": 1, "c": 1}, [80, 10, 10]),
                              ({"a": 1, "b": 1, "c": 1}, [80, 0, 20]),
                              ({"a": 1, "b": 1, "c": 1}, [80, float("nan"), 10])):
            with self.assertRaises(ValueError):
                prep.allocate_groups(sizes, ratios, 42)

    def test_zip_folders_stay_whole_through_build(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root = parent / "raw"
            for i in range(10):
                # Deliberately different filename prefixes: the ZIP folder, not filename, defines the group.
                make_source(root / f"zip_{i:02d}", "first", 30 + 2 * i)
                make_source(root / f"zip_{i:02d}", "second", 31 + 2 * i)
            before = {str(p): prep.sha256(p) for p in root.rglob("*") if p.is_file()}
            csv_path = parent / "auto.csv"
            report = prep.auto_split_sources(root, csv_path, [80, 10, 10], 42)
            self.assertEqual(report["image_counts"], {"train": 16, "val": 2, "test": 2})
            rows = prep.load_assignments(root, csv_path)
            for group in {r["group"] for r in rows}:
                self.assertEqual(len({r["split"] for r in rows if r["group"] == group}), 1)
            repeat_csv = parent / "repeat.csv"
            prep.auto_split_sources(root, repeat_csv, [80, 10, 10], 42)
            self.assertEqual(csv_path.read_bytes(), repeat_csv.read_bytes())
            output = parent / "prepared"
            summary = prep.build_dataset(root, csv_path, output, [45], previews=0)
            self.assertEqual(summary["output_counts"], {"train": 32, "val": 2, "test": 2})
            self.assertEqual(json.loads((output / "split_report.json").read_text()), report)
            self.assertEqual(before, {str(p): prep.sha256(p) for p in root.rglob("*") if p.is_file()})
            with self.assertRaises(FileExistsError):
                prep.auto_split_sources(root, csv_path, [80, 10, 10], 42)

    def test_flat_exports_require_explicit_grouping(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, _ = make_dataset(parent)
            out = parent / "auto.csv"
            with self.assertRaisesRegex(ValueError, "one ZIP/video per immediate subfolder"):
                prep.auto_split_sources(root, out, [80, 10, 10], 42)
            self.assertFalse(out.exists())
            self.assertFalse(out.with_suffix(".summary.json").exists())

    def test_two_zip_inputs_fail_without_creating_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root = parent / "raw"
            for i in range(2):
                make_source(root / f"zip_{i}", "clip", 50 + i)
            out = parent / "auto.csv"
            with self.assertRaisesRegex(ValueError, "at least 3"):
                prep.auto_split_sources(root, out, [80, 10, 10], 42)
            self.assertFalse(out.exists())


class EvaluationViewTests(unittest.TestCase):
    def test_train_is_union_and_held_out_views_are_separate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            output = parent / "prepared"
            summary = prep.build_dataset(root, splits, output, [15, 90], previews=0, eval_angles=[0, 45, 360, -315])
            rows = [json.loads(x) for x in (output / "manifest.jsonl").read_text().splitlines()]
            train = [r for r in rows if r["split"] == "train"]
            self.assertEqual({r["angle_ccw_degrees"] for r in train}, {0, 15, 90})
            self.assertTrue(all(not r["evaluation_only"] and r["image"].startswith("train/images/") for r in train))
            self.assertEqual(summary["output_counts"], {"train": 3, "val": 1, "test": 1})
            for split in ("val", "test"):
                primary = [r for r in rows if r["split"] == split and not r["evaluation_only"]]
                rotated = [r for r in rows if r["split"] == split and r["evaluation_only"]]
                self.assertEqual([r["angle_ccw_degrees"] for r in primary], [0])
                self.assertEqual([r["angle_ccw_degrees"] for r in rotated], [45])
                self.assertTrue(rotated[0]["image"].startswith(f"evaluation/{split}/"))
                self.assertEqual(primary[0]["source_id"], rotated[0]["source_id"])
            views = json.loads((output / "evaluation_views.json").read_text())
            self.assertEqual(len(views), 2)
            self.assertTrue(all(v["source_count"] == v["retained_count"] == 1 for v in views))
            self.assertNotIn("evaluation/", (output / "data.yaml").read_text())

    def test_empty_rotation_view_reports_rejections_without_invalid_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            path = root / "train/labels/clip_b_f00000.txt"
            rows = prep.read_labels(path, 640, 480)
            rows[0, 1:5] = [.5, .5, 1., 1.]
            path.write_text(prep.label_text(rows))
            output = parent / "prepared"
            summary = prep.build_dataset(root, splits, output, [], previews=0, eval_angles=[45])
            views = json.loads((output / "evaluation_views.json").read_text())
            val = next(v for v in views if v["split"] == "val")
            self.assertEqual((val["source_count"], val["retained_count"], val["rejected_count"]), (1, 0, 1))
            self.assertIsNone(val["data_yaml"])
            self.assertEqual(summary["output_counts"]["val"], 1)
            self.assertTrue(json.loads((output / "rejected.jsonl").read_text())["evaluation_only"])

    def test_diagnostic_rotations_can_be_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root, splits = make_dataset(parent)
            output = parent / "prepared"
            summary = prep.build_dataset(root, splits, output, [], previews=0, eval_angles=[])
            self.assertEqual(summary["output_counts"], {"train": 1, "val": 1, "test": 1})
            self.assertEqual(summary["evaluation_output_counts"], {})
            self.assertEqual(json.loads((output / "evaluation_views.json").read_text()), [])


if __name__ == "__main__":
    unittest.main()
