# Roboflow and the Local Augmentation Tools

Reference review date: December 1, 2026. This document separates observed version metadata, documented Roboflow behavior, and the local implementation.

## What the previous Roboflow version confirmed

Read-only metadata for the previous project's version 53 reported:

- Preprocessing: `Fit (black edges) in`, 640×640.
- Counts: 2,041 train, 254 valid, and 258 test images; 2,553 total.
- No augmentation field in the API response. The enabled operations, ranges, and multiplier could not be confirmed. An absent field does not establish that no augmentation was used.

These are version metadata, not a full audit of the original ZIPs or training-time augmentation. Roboflow Fit may resize an image. Local preprocessing only pads supported source images and rejects larger inputs.

## Generation behavior

| Aspect | Earlier local fixed-angle mode | Current local random mode | Documented Roboflow behavior |
| --- | --- | --- | --- |
| Generation timing | Offline export | Offline export | Dataset-version generation |
| Originals | Retain padded sources | Retain padded sources | Multiplier includes preprocessed originals |
| Rotation | Explicit fixed angles | Random angles within a configured range; fixed mode remains available | Random rotation within configured limits |
| Count | Original plus specified angles | Configurable maximum; default 3× = original plus up to two variants | Augmentation Multiplier controls maximum generation |
| Combined operations | Rotation | Sample all enabled operations per variant | Sample and apply selected augmentations |
| Default local settings | Seven nonzero angles | ±180° rotation and ±15% additive brightness | User-selected; no universal recipe |
| Scale/position | Unit scale | Optional isotropic scale/translation; comparison profile uses scale 0.8–1.2 | Crop/resize options exist; local affine scale is not claimed to be identical |
| Flips/blur/noise | None | Configurable; disabled by default | Available as selectable operations |
| Annotation geometry | Shared matrix | Shared composed matrix; retain semantic point identities | Transform annotations with images |
| Deduplication | No separate deduplication | Exact image-and-label duplicates filtered within each source's variants; all source originals retained | Documentation describes duplicate filtering; full implementation is not public |
| Out-of-bounds targets | Reject variant | Reject and retry, with a bounded attempt count and reported shortfalls | Local handling is not claimed to reproduce proprietary target filtering |
| Val/test | Original primary sets plus separate fixed-angle diagnostics | Same policy; random recipe applies only to train | Regular augmentation applies to train |
| Traceability | Source backups, matrices, hashes | Also recipe/hash, sampled parameters, variant slots, and attempt numbers | Generated data retained in a dataset version |

The tools follow documented generation concepts. They are **not a pixel-identical reproduction of Roboflow's proprietary engine or a confirmed reconstruction of version 53's augmentation settings**. Sampling, interpolation, boundaries, and deduplication can differ.

## Suggested starting experiment

Start with the default maximum 3× rotation-and-brightness recipe. Each source receives its own sampled angles; the entire dataset does not share only two angles. Keep fixed diagnostic angles for val/test and retain original primary sets.

For an eye-in-hand camera centering one rock pick point, evaluate point error, jitter, missed detections, and eventual alignment residual. Include real off-center targets in training.

For a scaling comparison, keep the split, seed, multiplier, initial weights, training budget, and held-out views fixed; change only the scale range. Record actual output counts and rejection rates because scale can affect target completeness. Live inference still uses deterministic padding without random augmentation.

## Official references

- [Image Augmentation](https://docs.roboflow.com/datasets/versions/dataset-versions/image-augmentation.md): preprocessing order, train-only augmentation, random combinations, multiplier including originals, and duplicate filtering.
- [Rotation](https://docs.roboflow.com/datasets/versions/dataset-versions/image-augmentation/augmentation-types/rotation-augmentation.md): angle limits.
- [Brightness](https://docs.roboflow.com/datasets/versions/dataset-versions/image-augmentation/augmentation-types/brightness-augmentation.md): random additive brightness.
- [Blur](https://docs.roboflow.com/datasets/versions/dataset-versions/image-augmentation/augmentation-types/blur-augmentation.md): Gaussian blur and odd kernels.
- [Preprocessing and Augmentation](https://roboflow.com/blog/why-preprocess-augment): annotation consistency and realistic transformations.
