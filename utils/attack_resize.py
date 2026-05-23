import torch
import kornia.geometry.transform as KT


def resize_attack(
    x: torch.Tensor,
    scale: float,
    interpolation: str = "bilinear",
    align_corners: bool = None,
    antialias: bool = False,
) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"x must be 4D tensor (B, C, H, W), but got shape={x.shape}")
    if scale <= 0:
        raise ValueError(f"scale must be > 0, but got {scale}")

    _, _, h, w = x.shape
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    x_scaled = KT.resize(
        x,
        size=(new_h, new_w),
        interpolation=interpolation,
        align_corners=align_corners,
        antialias=antialias,
    )

    out = KT.resize(
        x_scaled,
        size=(h, w),
        interpolation=interpolation,
        align_corners=align_corners,
        antialias=antialias,
    )

    return out.clamp(0.0, 1.0)
