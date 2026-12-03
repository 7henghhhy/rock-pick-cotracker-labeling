#!/usr/bin/env python3
"""Local YOLO Pose training with exactly 640x640 data and no extra spatial augmentation."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml

from prepare_pose_dataset import SIZE, SPLITS, angle_tag, read_image, read_labels, recipe_ops, sha256


def evaluation_views(root: Path) -> list[dict]:
    path = root / "evaluation_views.json"
    if not path.is_file():
        return []  # v1/v2 prepared datasets have original held-out views only.
    views = json.loads(path.read_text(encoding="utf-8"))
    seen = set()
    if not isinstance(views, list):
        raise ValueError("evaluation_views.json must contain a list")
    for view in views:
        split, angle = view["split"], view["angle_ccw_degrees"]
        if split not in {"val", "test"} or not math.isfinite(angle) or not 0 < angle < 360:
            raise ValueError("Invalid held-out rotation view")
        key = (split, angle)
        if key in seen or view["images_dir"] != f"evaluation/{split}/{angle_tag(angle)}/images":
            raise ValueError("Duplicate view or invalid evaluation image directory")
        seen.add(key)
        if any(not isinstance(view[k], int) or view[k] < 0 for k in ("source_count", "retained_count", "rejected_count")):
            raise ValueError("Invalid evaluation view counts")
        if view["retained_count"] + view["rejected_count"] != view["source_count"]:
            raise ValueError("Evaluation coverage counts disagree")
        expected_yaml = f"eval_{split}_{angle_tag(angle)}.yaml" if view["retained_count"] else None
        if view["data_yaml"] != expected_yaml:
            raise ValueError("Invalid evaluation YAML path")
    return views


def check_dataset(data_file: Path) -> dict:
    """Fail early if an incomplete/modified/non-square export is supplied."""
    data_file = data_file.resolve(strict=True)
    root = data_file.parent
    config = yaml.safe_load(data_file.read_text(encoding="utf-8"))
    if config.get("kpt_shape") != [5, 3] or config.get("names") != {0: "rock_pick"}:
        raise ValueError("Expected this tool's class-0, five-keypoint YOLO Pose dataset")
    if any(key in config for key in ("download", "path")):
        raise ValueError("Expected portable generated data.yaml without path/download directives")
    for split in ("train", "val"):
        if config.get(split) != f"{split}/images":
            raise ValueError(f"Invalid generated {split} path")
    if "test" in config and config["test"] != "test/images":
        raise ValueError("Invalid generated test path")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if not summary.get("complete") or summary.get("canvas") != [SIZE, SIZE]:
        raise ValueError("Dataset export is incomplete or has a different canvas")
    if summary.get("augmentation_mode") == "random_composed":
        saved_recipe = recipe_ops.load_recipe(root / "augmentation_recipe.json")
        if (saved_recipe != summary.get("augmentation_recipe") or
                recipe_ops.recipe_hash(saved_recipe) != summary.get("augmentation_recipe_sha256")):
            raise ValueError("Augmentation recipe changed since preparation")
    expected, groups, source_hashes = set(), {}, {}
    counts = {split: 0 for split in SPLITS}
    view_counts = Counter()
    views = evaluation_views(root)
    known_views = {f"{v['split']}:{angle_tag(v['angle_ccw_degrees'])}": v for v in views}
    with (root / "manifest.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            split = record["split"]
            if split not in SPLITS or record["image"] in expected:
                raise ValueError("Invalid/duplicate manifest record")
            if (split == "train" and summary.get("augmentation_mode") == "random_composed" and
                    record.get("augmentation_recipe_sha256") != summary.get("augmentation_recipe_sha256")):
                raise ValueError("Manifest and augmentation recipe hash disagree")
            image_path, label_path = root / record["image"], root / record["label"]
            is_evaluation = record.get("evaluation_only", False)
            key = f"{split}:{angle_tag(record['angle_ccw_degrees'])}"
            directory = root / "evaluation" / split / angle_tag(record["angle_ccw_degrees"]) if is_evaluation else root / split
            if is_evaluation and key not in known_views:
                raise ValueError("Manifest references an unknown evaluation view")
            if not is_evaluation and split != "train" and record["angle_ccw_degrees"] != 0:
                raise ValueError("Primary val/test sets must retain original orientations")
            if (image_path.parent != directory / "images" or
                    label_path.parent != directory / "labels" or
                    image_path.suffix != ".png" or label_path.stem != image_path.stem):
                raise ValueError("Manifest paths do not follow generated image/label layout")
            for path in (image_path, label_path):
                if not path.resolve().is_relative_to(root):
                    raise ValueError("Dataset symlink escapes its root")
            if (sha256(image_path) != record["output_image_sha256"] or
                    sha256(label_path) != record["output_label_sha256"]):
                raise ValueError(f"Dataset changed since preparation: {image_path}")
            image = read_image(image_path)
            if image.shape != (SIZE, SIZE, 3):
                raise ValueError(f"Expected 640x640x3, got {image.shape}: {image_path}")
            read_labels(label_path, SIZE, SIZE)
            for mapping, source_key in ((groups, record["group"]), (source_hashes, record["image_sha256"])):
                if source_key in mapping and mapping[source_key] != split:
                    raise ValueError("Source leakage across dataset splits")
                mapping[source_key] = split
            expected.add(record["image"])
            if is_evaluation:
                view_counts[key] += 1
            else:
                counts[split] += 1
    actual = {p.relative_to(root).as_posix() for split in SPLITS for p in (root / split / "images").iterdir()
              if p.is_file()}
    actual.update(p.relative_to(root).as_posix() for p in root.glob("evaluation/*/*/images/*") if p.is_file())
    if expected != actual or any(counts[s] != summary["output_counts"].get(s, 0) for s in SPLITS):
        raise ValueError("Manifest, summary and image directory contents disagree")
    if not counts["train"] or not counts["val"]:
        raise ValueError("Train and val must both be nonempty")
    for key, view in known_views.items():
        if (view_counts[key] != view["retained_count"] or
                view_counts[key] != summary.get("evaluation_output_counts", {}).get(key, 0) or
                view["source_count"] != counts[view["split"]]):
            raise ValueError("Evaluation manifest and coverage report disagree")
        if view["data_yaml"]:
            expected_config = {**config, view["split"]: view["images_dir"]}
            view_yaml = root / view["data_yaml"]
            if not view_yaml.resolve().is_relative_to(root) or yaml.safe_load(view_yaml.read_text()) != expected_config:
                raise ValueError("Evaluation YAML does not match its isolated held-out view")
    print(f"Dataset verified: primary {counts}, {sum(view_counts.values())} held-out rotation images; "
          "every image is 640x640, hashes and five-point labels checked.")
    return config


def training_options(args: argparse.Namespace) -> dict:
    return dict(data=str(args.data), model=str(args.model), project=str(args.project), name=args.name,
                device=args.device, epochs=args.epochs, batch=args.batch, workers=args.workers,
                imgsz=SIZE, rect=False, multi_scale=False, cache=False, amp=False, compile=False,
                mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0, degrees=0.0,
                translate=0.0, scale=0.0, shear=0.0, perspective=0.0, fliplr=0.0, flipud=0.0,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, bgr=0.0, close_mosaic=0,
                deterministic=True, seed=args.seed, plots=True, exist_ok=False, pretrained=False)


def fixed_dataset(dataset, hyp):
    """Use only the library's identity-size LetterBox and label formatter for train AND val.

    Rebuilding transforms with augment=False removes optional Albumentations as well as YOLO spatial ops.
    Clearing rect prevents validation's default extra half-stride padding from changing the canvas.
    """
    dataset.augment = False
    dataset.rect = False
    dataset.transforms = dataset.build_transforms(hyp=hyp)
    return dataset


def verify_sample(sample: dict) -> None:
    import torch

    if tuple(sample["img"].shape) != (3, SIZE, SIZE):
        raise ValueError(f"DataLoader changed spatial size: {tuple(sample['img'].shape)}")
    original = read_image(Path(sample["im_file"]))
    expected = torch.from_numpy(np.ascontiguousarray(original[:, :, ::-1].transpose(2, 0, 1)))
    if not torch.equal(sample["img"].cpu(), expected):
        raise ValueError("DataLoader changed image geometry or colors")
    rows = read_labels(Path(sample["im_file"]).parent.parent / "labels" / (Path(sample["im_file"]).stem + ".txt"), SIZE, SIZE)
    if len(rows):
        # The library may remove duplicate rows: account for that without changing geometric expectations.
        unique = np.unique(rows, axis=0)
        boxes = sample["bboxes"].cpu().numpy()
        points = sample["keypoints"].cpu().numpy()
        if len(unique) != len(boxes):
            raise ValueError("DataLoader changed instance count")
        expected_rows = unique[np.lexsort(unique[:, 1:5].T[::-1])]
        actual_rows = np.column_stack([boxes, points.reshape(-1, 15)])
        actual_rows = actual_rows[np.lexsort(actual_rows[:, :4].T[::-1])]
        if not np.allclose(actual_rows, expected_rows[:, 1:], atol=2e-6, rtol=0):
            raise ValueError("DataLoader changed boxes/keypoints beyond float32 rounding")


def check_preprocessing(data_file: Path, config: dict) -> None:
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset

    hyp = get_cfg(overrides={"imgsz": SIZE, "task": "pose", "rect": False})
    paths = [(split, config[split]) for split in SPLITS if split in config]
    paths.extend((f"{v['split']} angle={v['angle_ccw_degrees']:g}", v["images_dir"])
                 for v in evaluation_views(data_file.parent) if v["retained_count"])
    for title, path in paths:
        dataset = YOLODataset(img_path=str(data_file.parent / path), imgsz=SIZE,
                              batch_size=1, augment=False, hyp=hyp, rect=False, cache=False,
                              stride=32, pad=0.0, data=config, task="pose")
        fixed_dataset(dataset, hyp)
        for i in range(len(dataset)):
            verify_sample(dataset[i])
        print(f"{title}: checked {len(dataset)} actual DataLoader samples; pixels, shape, boxes and points unchanged.")


def make_trainer_class():
    from ultralytics.models.yolo.pose import PoseTrainer

    class FixedScalePoseTrainer(PoseTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.geometry_forward_checks = 0
            self.add_callback("on_train_batch_start", attach_forward_guard)
            self.add_callback("on_train_batch_end", detach_forward_guard)

        def build_dataset(self, img_path, mode="train", batch=None):
            return fixed_dataset(super().build_dataset(img_path, mode, batch), self.args)

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            if tuple(batch["img"].shape[1:]) != (3, SIZE, SIZE):
                raise ValueError(f"Unexpected training tensor: {tuple(batch['img'].shape)}")
            return batch

    return FixedScalePoseTrainer


def attach_forward_guard(trainer) -> None:
    if getattr(trainer, "geometry_guard", None) is not None:
        trainer.geometry_guard.remove()  # e.g. the library retried a batch after CUDA OOM.

    def check_forward(module, inputs):
        value = inputs[0]
        image = value["img"] if isinstance(value, dict) else value
        if tuple(image.shape[-2:]) != (SIZE, SIZE):
            raise ValueError(f"Network forward must receive 640x640, got {tuple(image.shape)}")
        trainer.geometry_forward_checks += 1

    trainer.geometry_guard = trainer.model.register_forward_pre_hook(check_forward)


def detach_forward_guard(trainer) -> None:
    # Hooks are only live during batches: do not serialize runtime closures into portable .pt weights.
    trainer.geometry_guard.remove()
    trainer.geometry_guard = None


def worst_angle(results: list[dict]) -> dict | None:
    metric = "metrics/mAP50-95(P)"
    available = [r for r in results if r.get("status") == "evaluated" and
                 metric in r["metrics"] and math.isfinite(r["metrics"][metric])]
    if not available:
        return None
    worst = min(available, key=lambda r: (r["metrics"][metric], r["angle_ccw_degrees"]))
    return {"angle_ccw_degrees": worst["angle_ccw_degrees"], "pose_mAP50_95": worst["metrics"][metric],
            "retained_count": worst["retained_count"], "source_count": worst["source_count"]}


def evaluate_model(args: argparse.Namespace) -> None:
    from ultralytics.models.yolo.pose import PoseValidator

    class FixedScalePoseValidator(PoseValidator):
        def build_dataset(self, img_path, mode="val", batch=None):
            return fixed_dataset(super().build_dataset(img_path, mode, batch), self.args)

        def preprocess(self, batch):
            result = super().preprocess(batch)
            if tuple(result["img"].shape[1:]) != (3, SIZE, SIZE):
                raise ValueError("Validation input changed from 640x640")
            return result

    root = args.project / args.name
    root.mkdir(parents=True, exist_ok=False)
    summary = json.loads((args.data.parent / "summary.json").read_text(encoding="utf-8"))
    original_count = summary["output_counts"][args.evaluate]
    views = [{"split": args.evaluate, "angle_ccw_degrees": 0.0, "data_yaml": args.data.name,
              "source_count": original_count, "retained_count": original_count, "rejected_count": 0}]
    views.extend(v for v in evaluation_views(args.data.parent) if v["split"] == args.evaluate)
    results = []
    for view in views:
        result = {k: view[k] for k in ("angle_ccw_degrees", "source_count", "retained_count", "rejected_count")}
        if not view["retained_count"]:
            result.update(status="no_accepted_samples", metrics=None)
            results.append(result)
            continue
        title = "original" if view["angle_ccw_degrees"] == 0 else angle_tag(view["angle_ccw_degrees"])
        validator = FixedScalePoseValidator(args={"data": str(args.data.parent / view["data_yaml"]),
                                                "task": "pose", "mode": "val", "imgsz": SIZE,
                                                "rect": False, "device": args.device, "batch": args.batch,
                                                "workers": args.workers, "project": str(root), "name": title,
                                                "split": args.evaluate, "plots": True})
        metrics = validator(model=str(args.model))
        (Path(validator.save_dir) / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        result.update(status="evaluated", metrics=metrics)
        results.append(result)
    report = {"split": args.evaluate, "complete": True, "metric_for_worst_angle": "metrics/mAP50-95(P)",
              "views": results, "worst_angle": worst_angle(results),
              "note": "Views share source videos; samples are correlated. Compare retained/rejected counts across angles."}
    (root / "rotation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (root / "metrics.json").write_text(json.dumps(results[0]["metrics"], indent=2) + "\n", encoding="utf-8")
    print(f"{args.evaluate} original + {len(views) - 1} angle views evaluated → {root / 'rotation_report.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Generated data.yaml")
    parser.add_argument("--model", type=Path, help="Existing local pose .pt weights or model .yaml (no implicit download)")
    parser.add_argument("--project", type=Path, default=Path("runs/pose"), help="Training output parent directory")
    parser.add_argument("--name", default="rockpick_640", help="New run directory name")
    parser.add_argument("--device", default="0", help="One NVIDIA GPU index, e.g. 0; cpu for a smoke test")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0, help="0 is portable to Windows; increase after first successful run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true", help="Audit exported data and actual library preprocessing; no training")
    parser.add_argument("--evaluate", choices=["val", "test"],
                        help="Evaluate local .pt weights on original and fixed-angle held-out views instead of training")
    args = parser.parse_args()
    # Local execution; turn off optional automatic installs, networking and remote loggers.
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    try:
        args.data = args.data.expanduser().resolve(strict=True)
        config = check_dataset(args.data)
        # Keep integration settings local to this exported dataset, not the user's global YOLO profile.
        os.environ["YOLO_CONFIG_DIR"] = str(args.data.parent / ".training_runtime")
        import torch
        import ultralytics
        from ultralytics import settings

        if ultralytics.__version__ != "8.4.210":
            raise ValueError("This preprocessing adapter is verified with ultralytics==8.4.210; install requirements-training.txt")
        settings.update({key: False for key in ("sync", "wandb", "comet", "mlflow", "neptune", "clearml", "hub",
                                                "dvc", "raytune", "tensorboard")
                         if key in settings})
        check_preprocessing(args.data, config)
        if args.check_only:
            return
        if args.model is None:
            raise ValueError("Provide --model /path/to/existing_pose_weights.pt (or local architecture YAML)")
        args.model = args.model.expanduser().resolve(strict=True)
        if args.model.suffix.lower() not in {".pt", ".yaml", ".yml"}:
            raise ValueError("Model must be local .pt or .yaml/.yml")
        if args.device != "cpu" and (not args.device.isdigit() or not torch.cuda.is_available() or
                                     int(args.device) >= torch.cuda.device_count()):
            raise ValueError("Select one available NVIDIA GPU index, or cpu for a smoke test; check CUDA PyTorch installation")
        if args.epochs <= 0 or args.batch <= 0 or args.workers < 0:
            raise ValueError("epochs/batch must be positive; workers must be nonnegative")
        if Path(args.name).name != args.name or args.name in {"", ".", ".."}:
            raise ValueError("--name must be one directory name")
        args.project = args.project.expanduser().resolve()
        if (args.project / args.name).exists():
            raise FileExistsError("Run output already exists; choose a new --name")
        if args.evaluate:
            if args.evaluate not in config or args.model.suffix != ".pt":
                raise ValueError("Evaluation needs a configured split and local .pt weights")
            evaluate_model(args)
            return
        trainer = make_trainer_class()(overrides=training_options(args))
        trainer.train()
        audit = {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                 "data_summary_sha256": sha256(args.data.parent / "summary.json"),
                 "manifest_sha256": sha256(args.data.parent / "manifest.jsonl"),
                 "initial_model_sha256": sha256(args.model), "forward_checks": trainer.geometry_forward_checks,
                 "geometry": "fixed 640x640; no online spatial or color augmentation; forward hook checked"}
        (Path(trainer.save_dir) / "geometry_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(f"Training completed → {trainer.save_dir}; weights/best.pt and weights/last.pt")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
