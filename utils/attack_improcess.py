import albumentations as A
import numpy as np
import torch
from typing import Optional
import cv2


def _odd(k: float) -> int:
    k = int(round(k))
    return k + 1 if k % 2 == 0 else k


def build_attack_transform(attack_name: str, strength: float) -> Optional[A.Compose]:

    attack_name = (attack_name or "none").lower()
    s = strength

    if attack_name in ["none", "no", "off"]:
        return None

    if attack_name in ["gauss", "gaussian", "gaussnoise", "gaussian_noise"]:
        if s <= 1e-8:
            return None
        return A.Compose(
            [A.GaussNoise(std_range=(s, s), mean_range=(0, 0), p=1.0)], p=1.0
        )

    if attack_name in ["sp", "saltpepper", "salt_and_pepper"]:
        if s <= 1e-8:
            return None
        return A.Compose(
            [A.SaltAndPepper(amount=(s, s), salt_vs_pepper=(0.4, 0.6), p=1.0)], p=1.0
        )

    if attack_name in ["gblur", "gaussian_blur", "gaussianblur"]:
        sigma = s
        if sigma <= 1e-8:
            return None
        return A.Compose([A.GaussianBlur(sigma_limit=(sigma, sigma), p=1.0)], p=1.0)

    if attack_name in ["motion", "motion_blur"]:
        if s <= 0:
            return None
        return A.Compose(
            [A.MotionBlur(blur_limit=(9, 9), angle_range=(s, s), p=1.0)], p=1.0
        )

    if attack_name in ["mean", "mean_blur"]:
        if s < 3:
            return None
        return A.Compose([A.Blur(blur_limit=(s, s), p=1.0)], p=1.0)

    if attack_name in ["median", "median_blur"]:
        if s < 3:
            return None
        return A.Compose([A.MedianBlur(blur_limit=(s, s), p=1.0)], p=1.0)

    if attack_name in ["jpeg", "jpg", "compression"]:
        if s == 100 and s == 100:
            return None
        return A.Compose(
            [A.ImageCompression(compression_type="jpeg", quality_range=(s, s), p=1.0)],
            p=1.0,
        )

    raise ValueError(f"Unknown attack_name: {attack_name}")


def _apply_transform_to_numpy(img_np: np.ndarray, transform: A.Compose) -> np.ndarray:
    out = transform(image=img_np)["image"]
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def apply_attack2(
    batch_tensor: torch.Tensor,
    transform: Optional[A.Compose],
    p: float = 1.0,
    per_image: bool = True,
    device: Optional[torch.device] = None,
) -> torch.Tensor:

    if device is None:
        device = batch_tensor.device

    if transform is None or p <= 0:
        return batch_tensor

    if (per_image is False) and (np.random.rand() > p):
        return batch_tensor

    assert batch_tensor.ndim == 4, "batch_tensor must be [B,C,H,W]"
    B, C, H, W = batch_tensor.shape

    imgs_out = []
    for i in range(B):
        img = batch_tensor[i]
        if per_image and np.random.rand() > p:
            imgs_out.append(img.to(device))
            continue

        img_np = (
            img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255.0
        ).astype(np.uint8)

        aug_np = _apply_transform_to_numpy(img_np, transform)
        aug_t = torch.from_numpy(aug_np.astype(np.float32) / 255.0).permute(2, 0, 1)
        aug_t = aug_t.to(device=device, dtype=batch_tensor.dtype)
        imgs_out.append(aug_t)

    return torch.stack(imgs_out, dim=0).clamp(0.0, 1.0)
