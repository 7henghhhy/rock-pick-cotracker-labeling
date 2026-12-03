# Local Pose Dataset Preparation and NVIDIA Training

Run all commands from the repository root. Python 3.12 is recommended. The entry points are `scripts/prepare_pose_dataset.py` and `scripts/train_pose.py`.

## Required inputs

| Input | Location or format | Purpose |
| --- | --- | --- |
| Exported CoTracker images | Extract into `data/raw/`; each dimension must be at most 640 pixels | Source pixels; 640×480 is a common supported input |
| Matching annotations | Same-stem `.txt` files in a sibling `labels/` directory | Normalized YOLO Pose labels, not raw CoTracker tensors or COCO JSON |
| Source video identity | One exported ZIP per immediate subfolder of `data/raw/` | Keep all frames and variants from a video in one split |
| Initial pose model | A real local `.pt` file, such as `weights/yolo11n-pose.pt`, or an architecture YAML | Transfer learning or training from scratch |
| NVIDIA training environment | CUDA-enabled PyTorch and torchvision | Local GPU training with `--device 0` |

Each object must have one line containing 20 numbers:

```text
class cx cy box_width box_height x0 y0 v0 x1 y1 v1 x2 y2 v2 x3 y3 v3 x4 y4 v4
```

Class must be `0`. Box and point coordinates are normalized to the saved source image. Visibility is `0`, `1`, or `2`. The five point identities, in order, are `blunt-end`, `metal-intersection`, `sharp-end`, `metal-handle-intersection`, and `handle`.

An empty `.txt` is a confirmed negative sample. A missing label file is an error. Do not substitute missing annotations with empty labels.

```text
data/raw/
  video_01/train/images/clip_a_f00000.jpg
  video_01/train/labels/clip_a_f00000.txt
  video_02/train/images/clip_b_f00000.jpg
  video_02/train/labels/clip_b_f00000.txt
  video_03/train/images/clip_c_f00000.jpg
  video_03/train/labels/clip_c_f00000.txt
```

Download ZIPs from Google Drive and extract them yourself; the script does not open ZIPs or download Drive files. Keep each video in its own immediate subfolder. Do not merge the ZIPs' internal `train` folders. The script recursively finds directories named `images`, with image files directly inside and matching labels in a sibling `labels` directory. Nested subdirectories inside `images` are not supported.

Old exported `data.yaml` files do not determine the new split. Do not put previously augmented data or generated outputs back into `data/raw/`. Labels must describe the saved images; labels for uncropped video frames cannot be paired with already cropped images. The notebook in this repository translates annotations into the saved crop coordinates.

## Notebook export and compatibility

Use the notebook from this fork for new exports. Its current Cell 2 saves 640×480 crops at the decoded video's pixel scale. `MAX_SIDE=640` limits the temporary tracker input; it does not resize the saved image.

- `CENTER_ON_KEYPOINTS = False` uses an image-centered crop and is the default. `True` centers the crop on the visible-keypoint bounding box, clamped to the frame edges.
- Inputs smaller than the export crop receive black padding. Larger inputs lose pixels outside the crop. Points outside the saved crop become invisible.
- Click points on the original frame. The notebook translates them to the saved crop before normalizing labels.
- Keep one crop mode per dataset. After changing it, rerun Cell 2 and export that mode's separate output folder before ending the Colab session.
- Cell 5 retains frames with at least `MIN_VISIBLE` points. Run Cell 6 before packaging: it removes the current clip's frames with fewer than all five visible points. Manually listed bad frames are removed there too.
- Inspect the export for tracking errors, truncated targets, and varied target positions. Keypoint-centered cropping is optional and can reduce position variety.

### ZIP boundaries and extracted layout

Cell 7 archives **the entire `OUT` directory**, not just the current clip. The notebook's original instructions allow processing several clips before downloading. Neither the notebook nor the Python script proves that an archive contains only one independent video.

For the automatic one-video-per-folder split, start with a fresh output directory/session for each video, run Cells 5 and 6, and export before adding another video. Rerunning Cell 2 alone does not clear files. Do not repeatedly download cumulative archives and treat them as independent videos: repeated source frames can trigger cross-split duplicate checks or keep related data under different group names.

If an existing ZIP contains several related clips, keep it as one session group, or use the manual CSV to assign related clips together. An archive with several independent clips can also remain a conservative larger group, but group counts then represent archives/sessions rather than individual videos. Do not split a continuous recording across train/val/test merely to reach exact proportions.

The ZIP contains `train/images/`, `train/labels/`, and `data.yaml` at its root. Extract it into a unique immediate subfolder such as `data/raw/video_01/`; the Python script finds these image/label pairs without a format conversion.

### Older upstream notebook exports

The upstream notebook saves frames at the video's original dimensions. Its `MAX_SIDE=640` affects tracking only. Existing 640×480 exports are compatible; exports exceeding 640 in either dimension are rejected by the local fixed-canvas preparation script.

For larger existing exports, choose an explicit crop or resize policy with matching label transformations before preparation, or re-export using this fork's notebook. The current script intentionally does neither automatically. Cropping can remove information; resizing changes pixel scale. Keep the originals while making that decision.

### YAML and coordinate boundaries

The notebook's source `data.yaml` points both train and val at `train/images`; it is an export descriptor, not a valid independent train/val split. The preparation script ignores it, applies the CSV assignments, and writes a new `data/prepared/data.yaml`. Train using this new YAML.

Five point identities and 20-value class-0 labels match the Python reader. No relabeling or keypoint reordering is required. The prepared manifest maps **exported image coordinates** to padded/augmented coordinates and back. The notebook does not export per-frame crop offsets or original video dimensions as metadata, so that manifest alone cannot map a cropped point back to the original video frame. Retain videos and any crop metadata separately when that mapping is needed.

## Install dependencies

Create an environment separate from ROS:

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell. First install CUDA-enabled PyTorch and torchvision using the appropriate command from the [official installer](https://pytorch.org/get-started/locally/), then run:

```bash
python -m pip install -r requirements-training.txt
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

CUDA should report `True` on the training computer. For CPU-only data preparation, only `python -m pip install -r requirements-augmentation.txt` is needed.

The training adapter requires `ultralytics==8.4.210`; other versions are rejected. Revalidate the adapter before upgrading. Ultralytics software and model weights are subject to their [license terms](https://www.ultralytics.com/license).

## Automatically split videos

```bash
python scripts/prepare_pose_dataset.py split --input data/raw --output data/splits.csv --ratios 80 10 10 --seed 42
```

| Argument | Input or behavior |
| --- | --- |
| `--input` | Extracted source root; one immediate subfolder per video |
| `--output` | New, completed CSV; a sibling `<stem>.summary.json` report is also written |
| `--ratios` | Positive train/val/test weights; default `80 10 10` |
| `--seed` | Split seed; default `42` |

The CSV is ready to use with `build`; no per-image editing is needed. Existing CSV or report files cause the command to stop rather than overwrite an established split.

The algorithm assigns whole videos using group-count quotas. With 40 videos, these are 32 train, 4 val, and 4 test. It evaluates 256 seeded whole-group shuffles and selects the candidate whose source-image counts are closer to the requested proportions, while retaining those group quotas. It uses group sizes, not labels or model results, to choose the split. It is a balancing heuristic, not a mathematical optimum.

At least three independent videos are required, and each split receives at least one. With only three videos the result is 1/1/1. Unequal video lengths can make image ratios differ from 80/10/10. The report records target and actual ratios, group assignments, image counts, and the seed. Image/label validity and identical image bytes across splits are checked before writing.

The CSV has this structure; the assignments below are illustrative:

```csv
image,group,split
video_01/train/images/clip_a_f00000.jpg,video_01,train
video_02/train/images/clip_b_f00000.jpg,video_02,val
video_03/train/images/clip_c_f00000.jpg,video_03,test
```

Keep the same CSV for augmentation comparisons. Do not try different seeds to select the best test score. Automatic grouping assumes one independent video per ZIP; it cannot recognize adjacent clips from the same session or re-encoded duplicates.

### Manual session grouping

If multiple ZIPs belong to one recording session, generate a manual template:

```bash
python scripts/prepare_pose_dataset.py index --input data/raw --output data/manual_splits.csv
```

This command infers suggested group names from `<clip>_f<frame>` filenames and leaves `split` blank. Edit `group` so all clips from a related session share a group, and fill every `split` with `train`, `val`, or `test`. Do not change `image`. A group cannot span multiple splits. Pass this CSV to `build` instead of the automatic CSV.

## Build an augmented dataset

```bash
python scripts/prepare_pose_dataset.py build --input data/raw --splits data/splits.csv --output data/prepared --recipe configs/augmentation_roboflow.json --eval-angles 45 90 135 180 225 270 315 --previews 12
```

| Argument | Input or behavior |
| --- | --- |
| `--input` | Same original image/label root used for splitting |
| `--splits` | Completed automatic or manual CSV |
| `--output` | New directory; must not contain the input or be inside it |
| `--recipe` | Random augmentation JSON; defaults to `configs/augmentation_roboflow.json` when neither mode is specified |
| `--angles` | Optional fixed training angles; mutually exclusive with `--recipe`; an empty list creates the unaugmented baseline |
| `--eval-angles` | Fixed held-out diagnostic angles; defaults to 45, 90, 135, 180, 225, 270, 315; pass the flag without numbers to disable these views |
| `--previews` | Maximum previews per category; default `12` |

All output images are 640×640. A 640×480 input receives 80 black pixels above and below; a 480×640 input receives 80 on each side. Other supported dimensions are centered, with any odd extra pixel on the right/bottom. Inputs exceeding 640 in either dimension are rejected, never automatically resized or cropped.

Train is the union of every unrotated padded source image and its successfully generated variants. The default recipe requests up to two variants per source, each combining a random rotation in [−180°, +180°] and additive brightness in [−15%, +15%] of 255. These ranges are a local starting point, not verified settings from the previous Roboflow project.

Each variant has at most 20 attempts. Reject and retry if any object box corner or active keypoint leaves the canvas, or if both the resulting pixels and labels exactly duplicate another version of the same source. Report any shortfall; do not copy originals to fill it. All source originals remain included, even when some sources are duplicates within a split. Thus `multiplier=3` is a maximum including the original, not a guaranteed final count.

Primary val/test retain original orientations and deterministic padding. Their fixed-angle diagnostic images are stored separately under `evaluation/`. They never enter train or the primary val path used for selecting `best.pt`.

Images, box corners, and keypoints share one affine matrix: padding, flips, rotation/isotropic scale around `(319.5, 319.5)`, then translation. Image sampling uses that combined matrix. Boxes become axis-aligned enclosing boxes. Unit scale preserves Euclidean point distances mathematically; explicit scale changes distances by the sampled factor. Pixel interpolation is not losslessly reversible. Visibility `1`/`2` is preserved; inactive points become `(0,0,0)` in generated labels. Original label bytes remain backed up.

### Recipe fields

Copy and edit a JSON recipe, then pass its path to `--recipe`:

| Field | Default | Meaning |
| --- | --- | --- |
| `schema_version` | `1` | Recipe format version |
| `multiplier` | `3` | Maximum total versions per source, including one original; `1` creates a baseline |
| `seed` | `42` | Augmentation seed, separate from the split seed |
| `max_attempts_per_variant` | `20` | Retry limit for boundary rejection or exact duplicates |
| `rotation_degrees` | `[-180,180]` | Counterclockwise angle range; negative is clockwise |
| `scale_range` | `[1,1]` | Positive isotropic scale range; `1` preserves scale |
| `translate_fraction` | `[0,0]` | Maximum x/y translations as fractions of 640; sampled symmetrically |
| `horizontal_flip_probability` | `0` | Horizontal mirror probability; point identities remain attached to the same parts |
| `vertical_flip_probability` | `0` | Vertical mirror probability |
| `brightness_fraction` | `[-0.15,0.15]` | Additive pixel offset, multiplied by 255 |
| `blur_kernel_max` | `1` | Largest odd Gaussian kernel, from 1 to 25; `1` disables blur |
| `noise_fraction_max` | `0` | Maximum salt-and-pepper pixel fraction; `0.001` means up to about 0.1% |

Enabled operations are sampled per variant and applied as geometry → brightness → blur → noise. Synthetic padding remains black after photometric operations. Sampling is deterministic per source, variant slot, and attempt within the same environment; actual sampled parameters are also recorded for replay.

For a scale comparison, use `configs/augmentation_roboflow_scale.json`, which only changes `scale_range` to `[0.8,1.2]`:

```bash
python scripts/prepare_pose_dataset.py build --input data/raw --splits data/splits.csv --output data/prepared_scale --recipe configs/augmentation_roboflow_scale.json
```

Keep split, evaluation angles, seed, multiplier, initial weights, and training budget fixed. Compare generation coverage as well as model accuracy. Downsampling can lose localization detail; inverse coordinates cannot restore that detail. For eye-in-hand point centering, also measure point error, jitter, missed detections, and eventual alignment residual.

For fixed training rotations, use `--angles 45 90 135 180 225 270 315` instead of a recipe. For a padding-only baseline, pass `--angles` without numbers. Do not combine `--angles` and `--recipe`.

## Dataset outputs

| Path within the prepared directory | Contents |
| --- | --- |
| `data.yaml` | Training entry point: class, keypoint order, and split paths |
| `train/images/`, `train/labels/` | Padded originals and successful train variants |
| `val/images/`, `val/labels/` | Primary validation set, original orientations |
| `test/images/`, `test/labels/` | Primary test set, original orientations; test is configured in YAML only when present |
| `evaluation/<split>/<angle>/images/` and `labels/` | Separate fixed-angle held-out views |
| `eval_*.yaml` | Internal YAML for one held-out view |
| `evaluation_views.json` | Source, retained, and rejected counts and YAML paths per view |
| `augmentation_recipe.json` | Applied random recipe; absent in fixed mode |
| `originals/images/`, `originals/labels/` | Byte-preserving source backups |
| `valid_masks/` | 255 for fully original interpolation support; 0 for padding/boundary mixtures |
| `previews/` | Rendered labels and point indices 0–4; never use these images for training |
| `manifest.jsonl` | Sources, groups, hashes, matrices, and sampled parameters for successful outputs |
| `rejected.jsonl` | Boundary rejection, duplicate attempts, and exhausted-variant shortfalls |
| `splits.csv` | Split assignment backup |
| `split_report.json` | Automatic report backup when its CSV hash matches |
| `summary.json` | Counts, recipe, dependency versions, requested/actual train totals, shortfalls, and completion state |

In the manifest, `source_to_output` maps source-image pixels to output-image pixels; `output_to_source` is its inverse. Random variants also include their variant index, attempt, recipe hash, actual scale, and complete sampled parameters.

Move the entire prepared directory to the NVIDIA computer, not just its train folder. YAML paths resolve relative to the prepared directory. Keep source videos, calibration, and prior crop offsets separately associated with their source identities; these are not automatically discovered or copied. Content discarded before this export cannot be recovered.

Inspect previews for padding, point order, and target completeness. A limited preview sample cannot replace reviewing real annotations.

## Verify before training

```bash
python scripts/train_pose.py --data data/prepared/data.yaml --check-only
```

This checks completion markers, hashes, 640×640 image sizes, labels, source-group separation, recipe integrity, and held-out view definitions. It then loads every primary and nonempty diagnostic sample through actual Ultralytics preprocessing and compares pixels, boxes, and points against the prepared data, allowing only floating-point rounding in labels.

This requires training dependencies, but no model file or GPU. It prints results and may create library `labels.cache` files and isolated `.training_runtime/` settings inside the prepared directory. Global YOLO settings are not changed. On failure, correct the sources and build a new dataset; do not edit hashes to bypass the check.

## Train on a local NVIDIA GPU

Obtain a compatible local pose `.pt` from the [official model documentation](https://docs.ultralytics.com/models/yolo11/), or use an existing five-point model. A local architecture YAML starts from random initialization. Missing weights are not downloaded automatically. Initial weights previously trained on held-out source videos invalidate an independent generalization evaluation.

Start with one epoch:

```bash
python scripts/train_pose.py --data data/prepared/data.yaml --model weights/yolo11n-pose.pt --device 0 --epochs 1 --batch 4 --workers 0 --project runs/pose --name smoke
```

Then use a new run name for training:

```bash
python scripts/train_pose.py --data data/prepared/data.yaml --model weights/yolo11n-pose.pt --device 0 --epochs 100 --batch 4 --workers 0 --project runs/pose --name rockpick_rotation
```

| Argument | Meaning or default |
| --- | --- |
| `--data` | Required generated primary `data.yaml` |
| `--model` | Required local pose `.pt` or architecture `.yaml`/`.yml` for training |
| `--device` | One NVIDIA GPU index, default `0`; `cpu` for smoke tests; multiple GPUs are not supported by this entry point |
| `--epochs` | Default `100`; use `1` first; tune using val |
| `--batch` | Default `4`; try `2` or `1` if memory is insufficient |
| `--workers` | Default `0`, portable to Windows; try `2`/`4` after a successful run |
| `--project` | Output parent, default `runs/pose` |
| `--name` | One new run-directory name, default `rockpick_640`; existing names are rejected |
| `--seed` | Training seed, default `42`; exact equivalence across GPUs/versions is not promised |

The custom adapter rebuilds train/val transforms without online augmentation and keeps inputs at 640×640. It disables additional rotation, scaling, translation, flips, perspective, Mosaic, mixing, and color augmentation. AMP is disabled initially, which can reduce speed and increase GPU memory use. A forward hook checks every training batch. Ordinary `yolo train` does not automatically retain these adapter guarantees.

Training writes `weights/best.pt`, `weights/last.pt`, `results.csv`, `args.yaml`, and `geometry_audit.json` under the run directory. The audit records versions, data/initial-model hashes, and the forward-check count. Save the environment too:

```bash
python -m pip freeze > runs/pose/rockpick_rotation/environment.txt
```

## Evaluate original and rotated held-out views

Tune on val, then perform the final comparison on the reserved test set:

```bash
python scripts/train_pose.py --data data/prepared/data.yaml --model runs/pose/rockpick_rotation/weights/best.pt --evaluate val --device 0 --project runs/eval --name rockpick_val
python scripts/train_pose.py --data data/prepared/data.yaml --model runs/pose/rockpick_rotation/weights/best.pt --evaluate test --device 0 --project runs/eval --name rockpick_test
```

Pass the primary `data.yaml`, not individual internal view YAMLs. Evaluation requires local `.pt` weights and the requested split. Each command evaluates the primary orientation and its nonempty fixed-angle views independently. Outputs include:

- `metrics.json`: primary-orientation metrics, also saved under `original/metrics.json`.
- One directory per nonempty angle, with its metrics and library-generated plots.
- `rotation_report.json`: all view metrics, source/retained/rejected counts, and the worst angle.

The worst angle has the lowest pose `metrics/mAP50-95(P)`, including 0°; ties select the smaller angle. An angle with no accepted samples is marked `no_accepted_samples`, receives no fabricated zero score, and is excluded from worst-angle selection.

Rotations from the same source are correlated samples, not independent videos. Boundary rejection can leave different subsets at different angles, so examine coverage as well as scores. Image-plane rotation does not replace real 3D viewpoint or occlusion data. More diagnostic angles increase evaluation time. Older prepared datasets without evaluation views are evaluated only in their original orientations.

## Real-time inference and validation limits

Use the same deterministic padding at inference. For 640×480 frames, pad above/below by 80; subtract `[0,80]` from predictions already expressed in 640×640 pixel coordinates to recover camera-frame coordinates. Only sufficiently confident points inside the real-image area should feed subsequent geometry/control. Do not enable training-time random augmentation during inference.

ROS integration, calibration, metric-distance estimation, and robotic-arm control are separate work. Preserving pixel distances does not provide a calibrated physical distance.

With PyTorch and training dependencies installed, run the complete notebook/toolkit suite:

```bash
python -m unittest discover -s tests -v
```

CPU-only preparation checks can be run without the notebook's PyTorch dependency:

```bash
python -m unittest discover -s tests -p test_pose_augmentation.py -v
python -m unittest discover -s tests -p test_augmentation_recipe.py -v
```

Development validation uses synthetic images, actual Ultralytics preprocessing, and a small CPU training run. Accuracy, throughput, and CUDA behavior have not yet been measured on the target NVIDIA computer or real dataset.

References: [OpenCV geometry](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html), [YOLO Pose labels](https://docs.ultralytics.com/datasets/pose/), [Ultralytics training](https://docs.ultralytics.com/modes/train/), and [Roboflow comparison](roboflow_comparison.md).
