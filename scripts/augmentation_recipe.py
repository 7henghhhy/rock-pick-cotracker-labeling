"""Documented Roboflow-style offline generation, implemented locally with OpenCV.

This is not Roboflow's proprietary augmentation engine or an exact pixel-level clone.
All sampled parameters are serializable for provenance and replay.
"""
from __future__ import annotations

import hashlib
from copy import deepcopy
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np

DEFAULT_RECIPE = {
    "schema_version": 1,
    "multiplier": 3,
    "seed": 42,
    "max_attempts_per_variant": 20,
    "rotation_degrees": [-180.0, 180.0],
    "scale_range": [1.0, 1.0],
    "translate_fraction": [0.0, 0.0],
    "horizontal_flip_probability": 0.0,
    "vertical_flip_probability": 0.0,
    "brightness_fraction": [-0.15, 0.15],
    "blur_kernel_max": 1,
    "noise_fraction_max": 0.0,
}


def validate_recipe(value: dict) -> dict:
    if not isinstance(value, dict) or set(value) - set(DEFAULT_RECIPE):
        raise ValueError("Recipe must be an object containing only documented augmentation keys")
    recipe = deepcopy(DEFAULT_RECIPE)
    recipe.update(deepcopy(value))
    for key in ("schema_version", "multiplier", "seed", "max_attempts_per_variant", "blur_kernel_max"):
        if type(recipe[key]) is not int:
            raise ValueError(f"Recipe {key} must be an integer")
    if recipe["schema_version"] != 1 or recipe["multiplier"] < 1 or recipe["max_attempts_per_variant"] < 1:
        raise ValueError("Recipe needs schema_version=1, multiplier>=1 and max_attempts_per_variant>=1")
    for key in ("rotation_degrees", "scale_range", "brightness_fraction", "translate_fraction"):
        pair = recipe[key]
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(type(x) not in (int, float) or not math.isfinite(x) for x in pair)):
            raise ValueError(f"Recipe {key} must be two finite numbers")
        if key != "translate_fraction" and pair[0] > pair[1]:
            raise ValueError(f"Recipe {key} minimum exceeds maximum")
        if key != "translate_fraction" and not math.isfinite(pair[1] - pair[0]):
            raise ValueError(f"Recipe {key} range is too large to sample safely")
    if recipe["scale_range"][0] <= 0:
        raise ValueError("scale_range must be strictly positive")
    if any(not 0 <= x <= 1 for x in recipe["translate_fraction"]):
        raise ValueError("translate_fraction holds maximum x/y translation fractions in [0,1]")
    if any(not -1 <= x <= 1 for x in recipe["brightness_fraction"]):
        raise ValueError("brightness_fraction must be within [-1,1]")
    for key in ("horizontal_flip_probability", "vertical_flip_probability", "noise_fraction_max"):
        x = recipe[key]
        if type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1:
            raise ValueError(f"Recipe {key} must be between 0 and 1")
    if recipe["blur_kernel_max"] not in range(1, 26, 2):
        raise ValueError("blur_kernel_max must be an odd integer from 1 to 25; 1 disables blur")
    return recipe


def load_recipe(path: Path) -> dict:
    return validate_recipe(json.loads(path.read_text(encoding="utf-8")))


def recipe_hash(recipe: dict) -> str:
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def identity_parameters(angle: float = 0.0) -> dict:
    return {"angle_ccw_degrees": angle, "scale": 1.0, "translate_pixels": [0.0, 0.0],
            "horizontal_flip": False, "vertical_flip": False, "brightness_fraction": 0.0,
            "blur_kernel": 1, "noise_fraction": 0.0, "noise_seed": 0}


def sample_parameters(recipe: dict, source: str, variant: int, attempt: int, size: int = 640) -> dict:
    # Independent per-source/slot/attempt RNG: changing discovery order does not shift other samples.
    payload = json.dumps([recipe["seed"], source, variant, attempt], separators=(",", ":")).encode()
    sample_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    rng = random.Random(sample_seed)
    return {"angle_ccw_degrees": rng.uniform(*recipe["rotation_degrees"]),
            "scale": rng.uniform(*recipe["scale_range"]),
            "translate_pixels": [rng.uniform(-x, x) * size for x in recipe["translate_fraction"]],
            "horizontal_flip": rng.random() < recipe["horizontal_flip_probability"],
            "vertical_flip": rng.random() < recipe["vertical_flip_probability"],
            "brightness_fraction": rng.uniform(*recipe["brightness_fraction"]),
            "blur_kernel": rng.choice(list(range(1, recipe["blur_kernel_max"] + 1, 2))),
            "noise_fraction": rng.uniform(0, recipe["noise_fraction_max"]),
            "noise_seed": rng.getrandbits(64), "sample_seed": sample_seed}


def candidates(angles: list[float], recipe: dict | None, source: str):
    yield {"variant_index": 0, "attempt": 0, "randomized": False,
           "parameters": identity_parameters()}
    if recipe is None:
        for index, angle in enumerate(angles, 1):
            yield {"variant_index": index, "attempt": 0, "randomized": False,
                   "parameters": identity_parameters(angle)}
    else:
        for index in range(1, recipe["multiplier"]):
            for attempt in range(recipe["max_attempts_per_variant"]):
                yield {"variant_index": index, "attempt": attempt, "randomized": True,
                       "parameters": sample_parameters(recipe, source, index, attempt)}


def compose_matrix(padding: np.ndarray, parameters: dict, size: int = 640) -> np.ndarray:
    flip = np.eye(3)
    if parameters["horizontal_flip"]:
        flip = np.array([[-1., 0., size - 1], [0., 1., 0.], [0., 0., 1.]]) @ flip
    if parameters["vertical_flip"]:
        flip = np.array([[1., 0., 0.], [0., -1., size - 1], [0., 0., 1.]]) @ flip
    rotate = np.eye(3)
    rotate[:2] = cv2.getRotationMatrix2D(((size - 1) / 2, (size - 1) / 2),
                                      parameters["angle_ccw_degrees"], parameters["scale"])
    translate = np.eye(3)
    translate[:2, 2] = parameters["translate_pixels"]
    return translate @ rotate @ flip @ padding


def photometric(image: np.ndarray, support: np.ndarray, parameters: dict) -> np.ndarray:
    result = image.copy()
    if parameters["brightness_fraction"]:
        result = np.clip(np.rint(result.astype(np.float32) + parameters["brightness_fraction"] * 255), 0, 255).astype(np.uint8)
    if parameters["blur_kernel"] > 1:
        k = parameters["blur_kernel"]
        result = cv2.GaussianBlur(result, (k, k), 0)
    if parameters["noise_fraction"]:
        rng = np.random.default_rng(parameters["noise_seed"])
        selected = rng.random(result.shape[:2]) < parameters["noise_fraction"]
        salt = rng.random(result.shape[:2]) < 0.5
        result[selected & salt] = 255
        result[selected & ~salt] = 0
    # Preserve synthetic padding as black even after additive brightness, blur or noise.
    result[support == 0] = 0
    return result


def fingerprint(image: np.ndarray, label_text: str) -> str:
    digest = hashlib.sha256(image.tobytes())
    digest.update(label_text.encode())
    return digest.hexdigest()
