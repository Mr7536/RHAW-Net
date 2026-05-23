import torch
import kornia.geometry.transform as KT


def rotate_attack(
    x: torch.Tensor,
    angle: float,
    interpolation: str = "nearest",
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"x must be 4D tensor (B, C, H, W), but got shape={x.shape}")

    b = x.shape[0]
    angle_tensor = torch.full((b,), float(angle), device=x.device, dtype=x.dtype)

    if interpolation == "nearest":
        out = KT.rotate(
            x,
            angle_tensor,
            mode="nearest",
            padding_mode=padding_mode,
        )
    else:
        out = KT.rotate(
            x,
            angle_tensor,
            mode=interpolation,
            padding_mode=padding_mode,
            align_corners=align_corners,
        )

    return out.clamp(0.0, 1.0)
