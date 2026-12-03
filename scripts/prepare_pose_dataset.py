#!/usr/bin/env python3
"""Prepare fixed-scale, black-padded YOLO Pose data from CoTracker exports.

Run with --help, or see docs/local_training.md. Source files are never overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys

import cv2
import numpy as np

import augmentation_recipe as recipe_ops

SIZE = 640
KEYPOINTS = ["blunt-end", "metal-intersection", "sharp-end", "metal-handle-intersection", "handle"]
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_ANGLES = (45, 90, 135, 180, 225, 270, 315)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_image(path: Path) -> np.ndarray:
    # Do not apply an EXIF rotation different from the saved annotation coordinates.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    # Exclusive creation also works with non-ASCII paths on Windows.
    with path.open("xb") as stream:
        stream.write(encoded.tobytes())


def read_labels(path: Path, width: int, height: int) -> np.ndarray:
    """Validate normalized 20-field labels; return rows without changing point identities."""
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = np.array([float(x) for x in line.split()], dtype=np.float64)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: non-numeric label") from exc
        if row.shape != (20,) or not np.isfinite(row).all():
            raise ValueError(f"{path}:{number}: expected 20 finite numbers")
        if row[0] != 0 or np.any(row[1:5] < 0) or np.any(row[1:5] > 1) or np.any(row[3:5] <= 0):
            raise ValueError(f"{path}:{number}: expected class 0 and a positive normalized box")
        points = row[5:].reshape(5, 3)
        if not np.isin(points[:, 2], [0, 1, 2]).all():
            raise ValueError(f"{path}:{number}: visibility must be 0, 1 or 2")
        if np.any(points[:, :2] < 0) or np.any(points[:, :2] > 1):
            raise ValueError(f"{path}:{number}: keypoints must be normalized to [0,1]")
        box = box_corners(row, width, height)
        tolerance = 0.002  # Accept rounding of source YOLO text at the image border.
        if (box < -tolerance).any() or (box > [width + tolerance, height + tolerance]).any():
            raise ValueError(f"{path}:{number}: box extends outside source image")
        active = points[:, 2] > 0
        pixels = points[active, :2] * [width, height]
        if (pixels >= [width, height]).any():
            raise ValueError(f"{path}:{number}: labeled keypoint outside source pixel domain")
        if len(pixels) and ((pixels < box[0] - tolerance).any() or (pixels > box[2] + tolerance).any()):
            raise ValueError(f"{path}:{number}: labeled keypoint outside its object box")
        rows.append(row)
    return np.array(rows, dtype=np.float64).reshape(-1, 20)


def box_corners(row: np.ndarray, width: int, height: int) -> np.ndarray:
    cx, cy, bw, bh = row[1:5] * [width, height, width, height]
    return np.array([[cx - bw / 2, cy - bh / 2], [cx + bw / 2, cy - bh / 2],
                     [cx + bw / 2, cy + bh / 2], [cx - bw / 2, cy + bh / 2]])


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def geometry(width: int, height: int, angle: float) -> tuple[np.ndarray, list[int]]:
    if not 0 < width <= SIZE or not 0 < height <= SIZE:
        raise ValueError(f"{width}x{height} does not fit {SIZE}x{SIZE}; resizing is forbidden")
    left, top = (SIZE - width) // 2, (SIZE - height) // 2
    pad = np.array([[1., 0., left], [0., 1., top], [0., 0., 1.]])
    rotation = np.eye(3)
    rotation[:2] = cv2.getRotationMatrix2D(((SIZE - 1) / 2, (SIZE - 1) / 2), angle, 1.0)
    return rotation @ pad, [left, top, SIZE - width - left, SIZE - height - top]


def transform_labels(rows: np.ndarray, width: int, height: int, matrix: np.ndarray) -> np.ndarray:
    """Reject the whole variant if any target may be truncated; preserve every instance."""
    output = rows.copy()
    for row, target in zip(rows, output):
        corners = transform_points(box_corners(row, width, height), matrix)
        # A transformed source box is conservative for object completeness. Allow edge rounding only.
        if (corners < -0.002).any() or (corners > SIZE + 0.002).any():
            raise ValueError("target_box_outside_canvas")
        low, high = np.clip(corners.min(axis=0), 0, SIZE), np.clip(corners.max(axis=0), 0, SIZE)
        target[1:3] = (low + high) / (2 * SIZE)
        target[3:5] = (high - low) / SIZE
        src = row[5:].reshape(5, 3)
        dst = target[5:].reshape(5, 3)
        active = src[:, 2] > 0
        pixels = transform_points(src[active, :2] * [width, height], matrix)
        if (pixels < 0).any() or (pixels >= SIZE).any():
            raise ValueError("labeled_keypoint_outside_canvas")
        dst[active, :2] = pixels / SIZE
        dst[~active] = 0  # v=0 is not a real location; original bytes remain in originals/.
    return output


def label_text(rows: np.ndarray) -> str:
    return "".join(" ".join(format(x, ".12g") for x in row) + "\n" for row in rows)


def discover(root: Path) -> dict[str, Path]:
    """Find images directly inside any images/ directory and matching labels/ siblings."""
    root = root.resolve(strict=True)
    pairs = {}
    for image in sorted(root.rglob("*")):
        if image.is_file() and image.parent.name == "images" and image.suffix.lower() in EXTENSIONS:
            resolved = image.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f"Source symlink escapes input directory: {image}")
            label = image.parent.parent / "labels" / f"{image.stem}.txt"
            if not label.is_file() or not label.resolve().is_relative_to(root):
                raise ValueError(f"Missing/invalid label: {label}")
            pairs[image.relative_to(root).as_posix()] = label
    if not pairs:
        raise ValueError("No image/label pairs found. Extract ZIPs first; expected */images and */labels.")
    return pairs


def index_sources(root: Path, destination: Path) -> None:
    pairs = discover(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "group", "split"])
        writer.writeheader()
        for image in pairs:
            # This is a suggestion only; clips from one session must share the same edited group.
            clip = re.sub(r"_f\d+$", "", Path(image).stem)
            writer.writerow({"image": image, "group": clip, "split": ""})
    print(f"Indexed {len(pairs)} images → {destination}\nEdit group and split (train/val/test) before build.")


def load_assignments(root: Path, splits_file: Path) -> list[dict]:
    root = root.resolve(strict=True)
    pairs = discover(root)
    with splits_file.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"image", "group", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("Split CSV needs image,group,split columns")
        assignments = [{k: row[k].strip() for k in ("image", "group", "split")} for row in reader]
    return validate_assignments(root, pairs, assignments)


def validate_assignments(root: Path, pairs: dict[str, Path], assignments: list[dict]) -> list[dict]:
    """Shared source/label/leakage preflight for manual and automatic assignments."""
    root = root.resolve(strict=True)
    seen, groups, image_hashes = set(), {}, {}
    for item in assignments:
        image, group, split = item["image"], item["group"], item["split"]
        if image not in pairs or image in seen or not group or split not in SPLITS:
            raise ValueError(f"Invalid/duplicate CSV assignment: {item}")
        if group in groups and groups[group] != split:
            raise ValueError(f"Group {group!r} spans multiple splits")
        groups[group] = split
        seen.add(image)
        item["label"] = pairs[image].relative_to(root).as_posix()
        item["image_sha256"] = sha256(root / image)
        item["label_sha256"] = sha256(pairs[image])
        digest = item["image_sha256"]
        if digest in image_hashes and image_hashes[digest] != split:
            raise ValueError(f"Identical image bytes span splits: {image}")
        image_hashes[digest] = split
        decoded = read_image(root / image)
        h, w = decoded.shape[:2]
        geometry(w, h, 0)  # Preflight dimensions and every label before creating output.
        read_labels(pairs[image], w, h)
    if seen != set(pairs):
        raise ValueError("Split CSV must assign every discovered image exactly once; re-run index for changed inputs")
    counts = Counter(x["split"] for x in assignments)
    if not counts["train"] or not counts["val"]:
        raise ValueError("At least one train and one val source are required, from disjoint groups")
    return sorted(assignments, key=lambda x: (SPLITS.index(x["split"]), x["image"]))


def allocate_groups(group_sizes: dict[str, int], ratios: list[float], seed: int) -> tuple[dict[str, str], dict]:
    """Seeded group allocation with fixed group quotas and a size-balance search.

    Only group sizes are inspected, never images, labels or model results. Search is a
    reproducible heuristic over 256 shuffled group orders, not a guarantee of optimal ratios.
    """
    if len(ratios) != 3 or not all(math.isfinite(x) and x > 0 for x in ratios):
        raise ValueError("Provide three finite positive ratios in train/val/test order, e.g. 80 10 10")
    if len(group_sizes) < 3 or any(size <= 0 for size in group_sizes.values()):
        raise ValueError("Automatic 3-way split needs at least 3 nonempty ZIP/video folders")
    total_ratio = sum(ratios)
    if not math.isfinite(total_ratio):
        raise ValueError("Ratio sum must be finite")
    targets = [x / total_ratio for x in ratios]
    if not all(x > 0 for x in targets):
        raise ValueError("Ratio magnitudes are too different to normalize safely")
    n = len(group_sizes)
    quotas = [n * x for x in targets]
    counts = [math.floor(x) for x in quotas]
    remainder_order = sorted(range(3), key=lambda i: (-(quotas[i] - counts[i]), i))
    for i in remainder_order[:n - sum(counts)]:
        counts[i] += 1
    # Small datasets still need a real held-out val and test group, even if ratios must deviate.
    for i in range(3):
        if counts[i] == 0:
            donor = max((j for j in range(3) if counts[j] > 1), key=lambda j: (counts[j] - quotas[j], counts[j]))
            counts[donor] -= 1
            counts[i] = 1
    rng = random.Random(seed)
    total_images = sum(group_sizes.values())
    best_score, best = math.inf, {}
    for _ in range(256):
        order = sorted(group_sizes)
        rng.shuffle(order)
        candidate, image_counts = {}, [0, 0, 0]
        start = 0
        for i, split in enumerate(SPLITS):
            for group in order[start:start + counts[i]]:
                candidate[group] = split
                image_counts[i] += group_sizes[group]
            start += counts[i]
        score = sum((image_counts[i] / total_images - targets[i]) ** 2 / targets[i] for i in range(3))
        if score < best_score:
            best_score, best = score, candidate
    images = {split: sum(size for group, size in group_sizes.items() if best[group] == split) for split in SPLITS}
    report = {"schema_version": 1, "grouping": "immediate ZIP/video subfolder", "seed": seed,
              "algorithm": "largest-remainder group quotas; best of 256 seeded size-balanced shuffles",
              "python_version": sys.version, "target_fractions": dict(zip(SPLITS, targets)),
              "total_groups": n, "total_images": total_images, "group_counts": dict(zip(SPLITS, counts)),
              "image_counts": images, "image_fractions": {s: images[s] / total_images for s in SPLITS},
              "groups": {g: {"split": best[g], "images": group_sizes[g]} for g in sorted(best)}}
    return best, report


def auto_split_sources(root: Path, destination: Path, ratios: list[float], seed: int) -> dict:
    root, destination = root.resolve(strict=True), destination.resolve()
    report_path = destination.with_suffix(".summary.json")
    if destination.suffix.lower() != ".csv":
        raise ValueError("Automatic split --output must end in .csv")
    for path in (destination, report_path):
        if path.exists():
            raise FileExistsError(f"Split output already exists; choose a new CSV path: {path}")
    pairs = discover(root)
    groups = {}
    for image in pairs:
        parts = Path(image).parts
        if len(parts) < 3 or parts[0].lower() in {"train", "val", "valid", "test", "images", "labels"}:
            raise ValueError("Automatic split expects one ZIP/video per immediate subfolder: "
                             "raw/<zip-name>/train/images/<file>. "
                             "Keep each ZIP separate, or use index and a manual session CSV.")
        groups[image] = parts[0]
    allocation, report = allocate_groups(dict(Counter(groups.values())), ratios, seed)
    assignments = [{"image": image, "group": groups[image], "split": allocation[groups[image]]} for image in pairs]
    # Reject bad labels or exact-byte leakage before writing either output.
    assignments = validate_assignments(root, pairs, assignments)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "group", "split"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(assignments)
    report["csv_sha256"] = sha256(destination)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    for split in SPLITS:
        print(f"{split}: {report['group_counts'][split]}/{report['total_groups']} videos; "
              f"{report['image_counts'][split]}/{report['total_images']} original images "
              f"({report['image_fractions'][split]:.1%}); target {report['target_fractions'][split]:.0%}")
    print(f"Automatic split complete (seed={seed}) → {destination}\nCounts and video assignments → {report_path}")
    return report


def preview(image: np.ndarray, rows: np.ndarray, caption: str) -> np.ndarray:
    output = image.copy()
    colors = [(0, 255, 255), (0, 200, 0), (0, 0, 255), (255, 150, 0), (255, 0, 255)]
    for row in rows:
        box = box_corners(row, SIZE, SIZE).round().astype(int)
        cv2.rectangle(output, tuple(box[0]), tuple(box[2]), (0, 255, 0), 1)
        for i, (x, y, visibility) in enumerate(row[5:].reshape(5, 3)):
            if visibility > 0:
                xy = tuple(np.round([x * SIZE, y * SIZE]).astype(int))
                cv2.circle(output, xy, 4, colors[i], -1)
                cv2.putText(output, str(i), (xy[0] + 5, xy[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, .5, colors[i], 1)
    cv2.putText(output, caption, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    return output


def canonical_angles(angles: list[float]) -> list[float]:
    if not all(math.isfinite(x) for x in angles):
        raise ValueError("Angles must be finite")
    return sorted({round(float(x) % 360, 9) % 360 for x in angles} - {0.0})


def angle_tag(angle: float) -> str:
    return f"r{angle:013.9f}"


def dataset_yaml(val_path: str = "val/images", test_path: str | None = None) -> str:
    config = f"train: train/images\nval: {val_path}\n"
    if test_path:
        config += f"test: {test_path}\n"
    return config + ("kpt_shape: [5, 3]\nflip_idx: [0, 1, 2, 3, 4]\nnames:\n  0: rock_pick\n"
                     "kpt_names:\n  0: " + json.dumps(KEYPOINTS) + "\n")


def build_dataset(root: Path, splits_file: Path, destination: Path, angles: list[float] | None, previews: int = 12,
                  eval_angles: list[float] | None = None, recipe: dict | None = None) -> dict:
    root, destination = root.resolve(strict=True), destination.resolve()
    if destination.is_relative_to(root) or root.is_relative_to(destination):
        raise ValueError("Output and input directories must be separate, neither inside the other")
    if destination.exists():
        raise FileExistsError(f"Output already exists; choose a new directory: {destination}")
    if previews < 0:
        raise ValueError("Preview count must be nonnegative")
    if angles is not None and recipe is not None:
        raise ValueError("Choose fixed angles or a random recipe, not both")
    if angles is None:
        recipe = recipe_ops.validate_recipe({} if recipe is None else recipe)
    # Always keep one padded, unrotated variant. Canonicalization removes duplicate rotations.
    rotations = [0.0] + canonical_angles(angles or [])
    evaluation_angles = canonical_angles(list(DEFAULT_ANGLES) if eval_angles is None else eval_angles)
    assignments = load_assignments(root, splits_file)
    destination.mkdir(parents=True, exist_ok=False)
    summary = {"schema_version": 3, "complete": False, "canvas": [SIZE, SIZE],
               "keypoints": KEYPOINTS, "train_angles_ccw_degrees": rotations if recipe is None else None,
               "augmentation_mode": "fixed_angles" if recipe is None else "random_composed",
               "augmentation_recipe": recipe,
               "augmentation_recipe_sha256": recipe_ops.recipe_hash(recipe) if recipe is not None else None,
               "evaluation_angles_ccw_degrees": evaluation_angles,
               "source_counts": dict(Counter(x["split"] for x in assignments)),
               "output_counts": {}, "rejected_count": 0, "duplicates_skipped": 0, "missing_train_variants": 0,
               "versions": {"python": sys.version, "numpy": np.__version__, "opencv": cv2.__version__},
               "script_sha256": sha256(Path(__file__))}
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if recipe is not None:
        (destination / "augmentation_recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    for split in SPLITS:
        for directory in ("images", "labels"):
            (destination / split / directory).mkdir(parents=True)
    for directory in ("originals/images", "originals/labels", "valid_masks", "previews"):
        (destination / directory).mkdir(parents=True)
    shutil.copyfile(splits_file, destination / "splits.csv")
    split_report = splits_file.with_suffix(".summary.json")
    if split_report.is_file():
        report = json.loads(split_report.read_text(encoding="utf-8"))
        if report.get("csv_sha256") == sha256(splits_file):
            shutil.copyfile(split_report, destination / "split_report.json")
    counts, evaluation_counts, preview_counts, rejections = Counter(), Counter(), Counter(), Counter()
    views = []
    for split in ("val", "test"):
        for angle in evaluation_angles if summary["source_counts"].get(split, 0) else []:
            directory = f"evaluation/{split}/{angle_tag(angle)}"
            for subdirectory in ("images", "labels"):
                (destination / directory / subdirectory).mkdir(parents=True)
            views.append({"split": split, "angle_ccw_degrees": angle, "images_dir": directory + "/images",
                          "source_count": summary["source_counts"][split]})
    with (destination / "manifest.jsonl").open("x", encoding="utf-8") as manifest, \
            (destination / "rejected.jsonl").open("x", encoding="utf-8") as rejected:
        for number, item in enumerate(assignments, 1):
            source, label = root / item["image"], root / item["label"]
            # Detect source changes between preflight and export rather than silently recording a wrong hash.
            if sha256(source) != item["image_sha256"] or sha256(label) != item["label_sha256"]:
                raise ValueError(f"Source changed during preparation: {source}")
            image = read_image(source)
            h, w = image.shape[:2]
            rows = read_labels(label, w, h)
            safe_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", source.stem)[:60]
            identity = hashlib.sha256(item["image"].encode()).hexdigest()[:16]
            source_id = f"{safe_stem}_{identity}"
            original_image = f"originals/images/{source_id}{source.suffix.lower()}"
            original_label = f"originals/labels/{source_id}.txt"
            shutil.copyfile(source, destination / original_image)
            shutil.copyfile(label, destination / original_label)
            completed_slots, fingerprints = set(), set()
            source_recipe = recipe if item["split"] == "train" else None
            source_angles = rotations[1:] if item["split"] == "train" else evaluation_angles
            for candidate in recipe_ops.candidates(source_angles, source_recipe, item["image"]):
                slot = candidate["variant_index"]
                if candidate["randomized"] and slot in completed_slots:
                    continue
                parameters = candidate["parameters"]
                angle = parameters["angle_ccw_degrees"]
                evaluation_only = item["split"] != "train" and angle != 0
                view_key = f"{item['split']}:{angle_tag(angle)}"
                pad_matrix, padding = geometry(w, h, 0)
                matrix = recipe_ops.compose_matrix(pad_matrix, parameters)
                try:
                    transformed = transform_labels(rows, w, h, matrix)
                except ValueError as exc:
                    if slot == 0:
                        raise  # A padded original should always fit; do not hide invalid source data.
                    rejected.write(json.dumps({"source": item["image"], "split": item["split"],
                                               "angle": angle, "evaluation_only": evaluation_only,
                                               "variant_index": slot, "attempt": candidate["attempt"],
                                               "parameters": parameters,
                                               "reason": str(exc)}) + "\n")
                    summary["rejected_count"] += 1
                    rejections[view_key] += 1
                    continue
                result = cv2.warpAffine(image, matrix[:2], (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
                # Full interpolation support, rather than pretending padded pixels were observed.
                support = cv2.warpAffine(np.full((h, w), 255, np.uint8), matrix[:2], (SIZE, SIZE),
                                         flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                valid = np.where(support == 255, 255, 0).astype(np.uint8)
                result = recipe_ops.photometric(result, support, parameters)
                labels_out = label_text(transformed)
                fingerprint = recipe_ops.fingerprint(result, labels_out)
                if candidate["randomized"] and fingerprint in fingerprints:
                    summary["duplicates_skipped"] += 1
                    rejected.write(json.dumps({"source": item["image"], "split": item["split"],
                                               "variant_index": slot, "attempt": candidate["attempt"],
                                               "parameters": parameters, "reason": "duplicate_variant"}) + "\n")
                    continue
                fingerprints.add(fingerprint)
                completed_slots.add(slot)
                suffix = f"aug{slot:04d}" if candidate["randomized"] else angle_tag(angle)
                name = f"{source_id}_{suffix}"
                directory = f"evaluation/{item['split']}/{angle_tag(angle)}" if evaluation_only else item["split"]
                image_out = f"{directory}/images/{name}.png"
                label_out = f"{directory}/labels/{name}.txt"
                mask_out = f"valid_masks/{name}.png"
                write_image(destination / image_out, result)
                (destination / label_out).write_text(labels_out, encoding="utf-8")
                write_image(destination / mask_out, valid)
                record = {**item, "source_id": source_id, "source_size_wh": [w, h],
                          "original_image": original_image, "original_label": original_label,
                          "image": image_out, "label": label_out, "source_image": item["image"],
                          "source_label": item["label"], "angle_ccw_degrees": angle, "scale": parameters["scale"],
                          "variant_index": slot, "attempt": candidate["attempt"], "augmentation_parameters": parameters,
                          "augmentation_recipe_sha256": summary["augmentation_recipe_sha256"] if item["split"] == "train" else None,
                          "evaluation_only": evaluation_only,
                          "padding_ltrb_before_rotation": padding, "canvas_wh": [SIZE, SIZE],
                          "source_to_output": matrix.tolist(), "output_to_source": np.linalg.inv(matrix).tolist(),
                          "interpolation": "INTER_LINEAR", "border_bgr": [0, 0, 0],
                          "valid_mask": mask_out, "output_image_sha256": sha256(destination / image_out),
                          "output_label_sha256": sha256(destination / label_out)}
                manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                if evaluation_only:
                    evaluation_counts[view_key] += 1
                else:
                    counts[item["split"]] += 1
                preview_key = f"eval_{item['split']}" if evaluation_only else item["split"]
                if preview_counts[preview_key] < previews:
                    write_image(destination / "previews" / f"{preview_key}_{name}.png",
                                preview(result, transformed, f"{item['split']} | angle={angle:g} | {source.stem}"))
                    preview_counts[preview_key] += 1
            if source_recipe is not None:
                missing = source_recipe["multiplier"] - len(completed_slots)
                summary["missing_train_variants"] += missing
                if missing:
                    rejected.write(json.dumps({"source": item["image"], "split": "train", "missing": missing,
                                               "reason": "variant_attempts_exhausted"}) + "\n")
            if number % 100 == 0 or number == len(assignments):
                print(f"Sources {number}/{len(assignments)}; outputs {dict(counts)}; "
                      f"diagnostic images {sum(evaluation_counts.values())}; "
                      f"rejected {summary['rejected_count']}; {destination}", flush=True)
    # No 'path: .' so Ultralytics resolves split paths relative to this YAML after moving machines.
    test_path = "test/images" if counts["test"] else None
    (destination / "data.yaml").write_text(dataset_yaml(test_path=test_path), encoding="utf-8")
    for view in views:
        key = f"{view['split']}:{angle_tag(view['angle_ccw_degrees'])}"
        view.update(retained_count=evaluation_counts[key], rejected_count=rejections[key], data_yaml=None)
        if view["retained_count"]:
            view["data_yaml"] = f"eval_{view['split']}_{angle_tag(view['angle_ccw_degrees'])}.yaml"
            config = dataset_yaml(val_path=view["images_dir"] if view["split"] == "val" else "val/images",
                                  test_path=view["images_dir"] if view["split"] == "test" else test_path)
            (destination / view["data_yaml"]).write_text(config, encoding="utf-8")
    (destination / "evaluation_views.json").write_text(json.dumps(views, indent=2) + "\n", encoding="utf-8")
    summary.update(complete=True, output_counts=dict(counts), evaluation_output_counts=dict(evaluation_counts))
    summary["requested_train_outputs"] = summary["source_counts"]["train"] * (recipe["multiplier"] if recipe else len(rotations))
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Complete → {destination / 'data.yaml'}; inspect previews/ before training")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index", help="Discover pairs and write a split CSV template (no image changes)")
    index.add_argument("--input", required=True, type=Path, help="Extracted CoTracker export root")
    index.add_argument("--output", required=True, type=Path, help="New CSV path to edit before build")
    split = sub.add_parser("split", help="Automatically assign whole ZIP/video folders to train/val/test")
    split.add_argument("--input", required=True, type=Path, help="Root containing one extracted ZIP/video per child folder")
    split.add_argument("--output", required=True, type=Path, help="New CSV path; also writes <stem>.summary.json")
    split.add_argument("--ratios", nargs=3, type=float, default=[80, 10, 10], metavar=("TRAIN", "VAL", "TEST"),
                       help="Positive target weights, default: 80 10 10 (before augmentation)")
    split.add_argument("--seed", type=int, default=42, help="Reproducible whole-group allocation seed, default: 42")
    build = sub.add_parser("build", help="Create a new 640x640 dataset from explicit source group splits")
    build.add_argument("--input", required=True, type=Path)
    build.add_argument("--splits", required=True, type=Path, help="Automatic CSV from split, or edited CSV from index")
    build.add_argument("--output", required=True, type=Path, help="New directory outside input")
    mode = build.add_mutually_exclusive_group()
    mode.add_argument("--angles", nargs="*", type=float, default=None,
                      help="Use legacy fixed train rotations instead of the random recipe; empty flag keeps originals only")
    mode.add_argument("--recipe", type=Path,
                      help="JSON random augmentation recipe; default: configs/augmentation_roboflow.json")
    build.add_argument("--eval-angles", nargs="*", type=float, default=list(DEFAULT_ANGLES),
                       help="Fixed val/test diagnostic rotations, stored separately; empty flag disables them")
    build.add_argument("--previews", type=int, default=12, help="Maximum preview images per split")
    args = parser.parse_args()
    try:
        root = args.input.expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f"Input is not a directory: {root}")
        destination = args.output.expanduser().resolve()
        if args.command == "index":
            index_sources(root, destination)
        elif args.command == "split":
            auto_split_sources(root, destination, args.ratios, args.seed)
        else:
            recipe = None
            if args.angles is None:
                recipe_path = args.recipe or Path(__file__).resolve().parents[1] / "configs/augmentation_roboflow.json"
                recipe = recipe_ops.load_recipe(recipe_path.expanduser().resolve(strict=True))
            build_dataset(root, args.splits.expanduser().resolve(strict=True), destination,
                          args.angles, args.previews, args.eval_angles, recipe)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\nIf an incomplete output exists, keep it for diagnosis and choose a new output directory.\n")


if __name__ == "__main__":
    main()
