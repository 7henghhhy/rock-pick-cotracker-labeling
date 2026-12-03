# Rock Pick Labeling and Local Training

Label rock pick videos with CoTracker, prepare augmented YOLO Pose datasets locally, and train a five-keypoint model on an NVIDIA GPU. The Python tools replace Roboflow's splitting, preprocessing, and augmentation steps.

```text
Video → CoTracker notebook → exported images + labels → split → augment → train → evaluate
```

## Setup

Use Python 3.12 and a separate environment:

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Install CUDA-enabled **PyTorch and torchvision** using the [official installer](https://pytorch.org/get-started/locally/), then:

```bash
python -m pip install -r requirements-training.txt
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

For dataset preparation without training, install `requirements-augmentation.txt` instead; no GPU or PyTorch is needed.

## Export and organize data

Run [the CoTracker notebook](rock-pick-cotracker-labeling.ipynb) in Google Colab. Download the ZIPs from Drive and extract each into its own folder:

```text
data/raw/
  video_01/train/images/clip_a_f00000.jpg
  video_01/train/labels/clip_a_f00000.txt
  video_02/train/images/clip_b_f00000.jpg
  video_02/train/labels/clip_b_f00000.txt
  ...
```

Keep **one independent video per folder**, with at least three videos. Each image needs a matching five-keypoint YOLO Pose label. The notebook can accumulate multiple clips in its output directory: export from a fresh directory/session per video, or use [manual session grouping](docs/local_training.md#manual-session-grouping).

The fork's notebook exports 640×480 images. Older upstream exports retain the video resolution; images larger than 640 in either dimension need a separate preparation decision before using this pipeline. See [notebook compatibility](docs/local_training.md#notebook-export-and-compatibility).

## Prepare the dataset

Run from the repository root:

```bash
python scripts/prepare_pose_dataset.py split --input data/raw --output data/splits.csv --ratios 80 10 10 --seed 42
python scripts/prepare_pose_dataset.py build --input data/raw --splits data/splits.csv --output data/prepared --recipe configs/augmentation_roboflow.json
```

- Split whole videos into **80/10/10** train/val/test; image ratios can vary with video length.
- Pad images to **640×640** without resizing. A 640×480 input gets 80 black pixels above and below.
- Retain every padded train original, plus up to **two random variants** per image: ±180° rotation and ±15% additive brightness, with unit scale by default.
- Keep primary val/test unrotated; generate separate fixed-angle diagnostic views.
- Transform boxes and keypoints with the images; reject truncated targets and record generation shortfalls.

Inspect `data/prepared/previews/`. The output also contains `data.yaml`, source backups, transformation matrices, and reports. Existing output directories are not overwritten.

## Train and evaluate

Place compatible local pose weights in `weights/yolo11n-pose.pt`. The script does not download missing weights. Use initial weights that have not seen the held-out source videos.

```bash
# Verify data and actual Ultralytics preprocessing
python scripts/train_pose.py --data data/prepared/data.yaml --check-only

# Check the GPU environment with one epoch
python scripts/train_pose.py --data data/prepared/data.yaml --model weights/yolo11n-pose.pt --device 0 --epochs 1 --batch 4 --name smoke

# Start a separate training run
python scripts/train_pose.py --data data/prepared/data.yaml --model weights/yolo11n-pose.pt --device 0 --epochs 100 --batch 4 --name rockpick
```

Weights and metrics are saved in `runs/pose/rockpick/`. The custom adapter keeps model inputs at **640×640** and disables additional online augmentation. Reduce `--batch` if GPU memory is insufficient; tune on val before the final test evaluation:

```bash
python scripts/train_pose.py --data data/prepared/data.yaml --model runs/pose/rockpick/weights/best.pt --evaluate test --device 0 --project runs/eval --name rockpick_test
```

Read `rotation_report.json` for original/per-angle metrics and coverage. Live inference must use the same deterministic padding; calibration and arm control are separate work.

## Details and checks

- [Usage guide](docs/local_training.md): notebook compatibility, all inputs/outputs, options, scaling comparisons, and inference coordinates.
- [Roboflow comparison](docs/roboflow_comparison.md): documented generation logic and implementation differences.

With training dependencies installed, run `python -m unittest discover -s tests -v`.

Validation covers synthetic exports, actual Ultralytics preprocessing, and a small CPU training run. Real-data accuracy and target NVIDIA/CUDA performance remain to be measured. Training uses pinned `ultralytics==8.4.210`; review its [license terms](https://www.ultralytics.com/license).
