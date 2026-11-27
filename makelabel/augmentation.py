"""Pixel-only effects for supervised segmentation datasets."""

import cv2
import numpy as np


MAX_AUGMENTATIONS = 20
AUGMENTATION_MODES = {
    "mixed": "全部效果（轮换）",
    "glare": "局部强光",
    "shadow": "局部阴影",
    "grid": "网格强光与阴影",
    "color": "色温、亮度与对比度",
    "camera": "轻微模糊、噪声与压缩",
}
EFFECTS = tuple(AUGMENTATION_MODES)[1:]


def validate_augmentation(count: int, mode: str) -> None:
    if type(count) is not int or not 0 <= count <= MAX_AUGMENTATIONS:
        raise ValueError(f"每张图的增强数量必须是 0～{MAX_AUGMENTATIONS} 的整数")
    if not isinstance(mode, str) or mode not in AUGMENTATION_MODES:
        raise ValueError("图像增强效果无效")


def augment_pixels(image: np.ndarray, mode: str, index: int, seed: int) -> tuple[np.ndarray, str]:
    """Return a BGR image with the same dimensions and pixel coordinates."""
    effect = EFFECTS[index % len(EFFECTS)] if mode == "mixed" else mode
    rng = np.random.default_rng(seed + index)
    pixels = image.astype(np.float32) / 255
    height, width = image.shape[:2]

    if effect in ("glare", "shadow"):
        x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
        y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
        center_x, center_y = rng.uniform(0.22, 0.78, 2)
        radius_x, radius_y = rng.uniform(0.15, 0.4, 2)
        distance = ((x - center_x) / radius_x) ** 2 + ((y - center_y) / radius_y) ** 2
        strength = np.exp(-distance * 1.6)[..., None] * rng.uniform(0.34, 0.68)
        if effect == "glare":
            pixels += (1 - pixels) * strength
        else:
            pixels *= 1 - strength
    elif effect == "grid":
        x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
        y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
        columns, rows = rng.integers(3, 8, 2)
        grid = np.cos(np.pi * (columns * x + rng.uniform(0, 2))) * np.cos(
            np.pi * (rows * y + rng.uniform(0, 2))
        )
        grid = np.tanh(2.5 * grid)[..., None]
        pixels += np.maximum(grid, 0) * (1 - pixels) * rng.uniform(0.16, 0.38)
        pixels += np.minimum(grid, 0) * pixels * rng.uniform(0.2, 0.44)
    elif effect == "color":
        temperature = rng.choice((-1, 1)) * rng.uniform(0.025, 0.08)
        gamma = rng.choice((-1, 1)) * rng.uniform(0.12, 0.28) + 1
        pixels = (pixels ** gamma - 0.5) * rng.uniform(0.88, 1.14) + 0.5
        pixels += np.array([temperature, 0, -temperature], dtype=np.float32)
    elif effect == "camera":
        pixels = cv2.GaussianBlur(pixels, (3, 3), rng.uniform(0.45, 0.95))
        noise = rng.standard_normal(pixels.shape, dtype=np.float32)
        pixels += noise * rng.uniform(0.008, 0.026)

    result = np.uint8(np.rint(np.clip(pixels, 0, 1) * 255))
    if effect == "camera":
        success, encoded = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(76, 94))])
        if not success:
            raise OSError("模拟 JPEG 压缩失败")
        result = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if result is None:
            raise OSError("模拟 JPEG 解码失败")
    if result.shape != image.shape:
        raise ValueError("增强后的图像尺寸与原图不一致")
    return result, effect
