import torch
import kornia.geometry.transform as KT


def affine_attack(
    x: torch.Tensor,
    angle: float = 0.0,
    translate: tuple[float, float] = (0.0, 0.0),
    scale: tuple[float, float] = (1.0, 1.0),
    shear: tuple[float, float] = (0.0, 0.0),
    interpolation: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = True,
    clamp: bool = True,
) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"x must be 4D tensor (B, C, H, W), but got shape={x.shape}")
    if interpolation not in {"bilinear", "nearest"}:
        raise ValueError(
            f"interpolation must be 'bilinear' or 'nearest', but got {interpolation}"
        )

    if not x.is_floating_point():
        x = x.float()

    b, c, h, w = x.shape
    device, dtype = x.device, x.dtype

    tx_ratio, ty_ratio = translate
    sx, sy = scale
    shx_deg, shy_deg = shear

    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    center = torch.tensor([[cx, cy]], device=device, dtype=dtype).repeat(b, 1)

    translations = torch.tensor(
        [[tx_ratio * w, ty_ratio * h]], device=device, dtype=dtype
    ).repeat(b, 1)

    scale_tensor = torch.tensor([[sx, sy]], device=device, dtype=dtype).repeat(b, 1)

    angle_tensor = torch.full((b,), float(angle), device=device, dtype=dtype)

    shx = torch.full((b,), float(shx_deg), device=device, dtype=dtype)
    shy = torch.full((b,), float(shy_deg), device=device, dtype=dtype)
    shx = torch.deg2rad(shx)
    shy = torch.deg2rad(shy)

    A = KT.get_affine_matrix2d(
        translations=translations,
        center=center,
        scale=scale_tensor,
        angle=angle_tensor,
        sx=shx,
        sy=shy,
    )

    M = A[:, :2, :]

    out = KT.warp_affine(
        x,
        M,
        dsize=(h, w),
        mode=interpolation,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )

    return out.clamp(0.0, 1.0) if clamp else out
