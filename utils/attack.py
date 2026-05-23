import random
from typing import Any, List, Optional, Sequence

import albumentations as A
import cv2
import numpy as np
import torch


class ResizeRestore:

    def __init__(self, scale: float, interpolation: int = cv2.INTER_LINEAR):
        self.scale = float(scale)
        self.interpolation = interpolation

    def __call__(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        new_h = max(1, int(round(h * self.scale)))
        new_w = max(1, int(round(w * self.scale)))

        resized = cv2.resize(image, (new_w, new_h), interpolation=self.interpolation)
        restored = cv2.resize(resized, (w, h), interpolation=self.interpolation)
        return restored.astype(image.dtype, copy=False)


def _single(transform: A.BasicTransform) -> A.Compose:
    return A.Compose([transform], p=1.0)


_default_attacks: List[Any] = [
    ResizeRestore(scale=0.70, interpolation=cv2.INTER_LINEAR),
    ResizeRestore(scale=0.90, interpolation=cv2.INTER_LINEAR),
    _single(A.GaussNoise(std_range=(0.02, 0.02), mean_range=(0, 0), p=1.0)),
    _single(A.GaussNoise(std_range=(0.03, 0.03), mean_range=(0, 0), p=1.0)),
    _single(A.GaussNoise(std_range=(0.04, 0.04), mean_range=(0, 0), p=1.0)),
    _single(A.GaussNoise(std_range=(0.05, 0.05), mean_range=(0, 0), p=1.0)),
    _single(A.GaussNoise(std_range=(0.06, 0.06), mean_range=(0, 0), p=1.0)),
    _single(A.GaussNoise(std_range=(0.07, 0.07), mean_range=(0, 0), p=1.0)),
    _single(A.SaltAndPepper(amount=(0.01, 0.06), salt_vs_pepper=(0.4, 0.6), p=1.0)),
    _single(A.GaussianBlur(sigma_limit=(0.2, 0.2), blur_limit=(3, 3), p=1.0)),
    _single(A.GaussianBlur(sigma_limit=(0.4, 0.4), blur_limit=(3, 3), p=1.0)),
    _single(A.GaussianBlur(sigma_limit=(0.6, 0.6), blur_limit=(3, 3), p=1.0)),
    _single(A.GaussianBlur(sigma_limit=(0.8, 0.8), blur_limit=(3, 3), p=1.0)),
    _single(A.GaussianBlur(sigma_limit=(1, 1), blur_limit=(3, 3), p=1.0)),
    _single(A.MedianBlur(blur_limit=(3, 3), p=1.0)),
    _single(A.MedianBlur(blur_limit=(5, 5), p=1.0)),
    _single(A.MedianBlur(blur_limit=(7, 7), p=1.0)),
    _single(A.MedianBlur(blur_limit=(9, 9), p=1.0)),
    _single(A.Blur(blur_limit=(3, 3), p=1.0)),
    _single(A.Blur(blur_limit=(5, 5), p=1.0)),
    _single(A.Blur(blur_limit=(7, 7), p=1.0)),
    _single(A.Blur(blur_limit=(9, 9), p=1.0)),
    _single(A.ImageCompression(compression_type="jpeg", quality_range=(50, 50), p=1.0)),
    _single(A.ImageCompression(compression_type="jpeg", quality_range=(60, 60), p=1.0)),
    _single(A.ImageCompression(compression_type="jpeg", quality_range=(70, 70), p=1.0)),
    _single(A.ImageCompression(compression_type="jpeg", quality_range=(80, 80), p=1.0)),
    _single(A.ImageCompression(compression_type="jpeg", quality_range=(90, 90), p=1.0)),
]


_default_transform = _default_attacks


def _ensure_uint8_hwc(img_np: np.ndarray) -> np.ndarray:
    if img_np.dtype != np.uint8:
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    return img_np


def _resolve_attack_pool(transform: Optional[Any]) -> List[Any]:
    if transform is None:
        return list(_default_attacks)
    if isinstance(transform, Sequence) and not isinstance(transform, (str, bytes)):
        return list(transform)
    return [transform]


def _apply_attack_to_numpy(img_np: np.ndarray, attack: Any) -> np.ndarray:
    if isinstance(attack, ResizeRestore):
        out = attack(img_np)
    else:
        out = attack(image=img_np)
        if isinstance(out, dict):
            out = out["image"]
    return _ensure_uint8_hwc(out)


def _tensor_to_uint8_numpy(img: torch.Tensor) -> np.ndarray:
    return (img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(
        np.uint8
    )


def _numpy_to_tensor(
    img_np: np.ndarray, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    img_np = _ensure_uint8_hwc(img_np)
    return (
        torch.from_numpy(img_np.astype(np.float32) / 255.0)
        .permute(2, 0, 1)
        .to(device=device, dtype=dtype)
    )


def apply_attack2(
    batch_tensor: torch.Tensor,
    transform: Optional[Any] = None,
    p: float = 0.5,
    per_image: bool = True,
    device: Optional[torch.device] = None,
) -> torch.Tensor:

    if device is None:
        device = batch_tensor.device

    attack_pool = _resolve_attack_pool(transform)
    if not attack_pool or p <= 0:
        return batch_tensor

    assert batch_tensor.ndim == 4, "batch_tensor must be [B,C,H,W]"
    batch_size = batch_tensor.shape[0]

    if not per_image and np.random.rand() > p:
        return batch_tensor

    imgs_out = []

    shared_attack = None
    if not per_image:
        shared_attack = random.choice(attack_pool)

    for i in range(batch_size):
        img = batch_tensor[i]

        if per_image:
            if np.random.rand() > p:
                imgs_out.append(img.to(device=device, dtype=batch_tensor.dtype))
                continue
            attack = random.choice(attack_pool)
        else:
            attack = shared_attack

        img_np = _tensor_to_uint8_numpy(img)
        aug_np = _apply_attack_to_numpy(img_np, attack)
        aug_t = _numpy_to_tensor(aug_np, device=device, dtype=batch_tensor.dtype)
        imgs_out.append(aug_t)

    out = torch.stack(imgs_out, dim=0)
    return out.clamp(0.0, 1.0)
