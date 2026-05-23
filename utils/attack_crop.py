from typing import Optional, Sequence, Union

import torch


PairValue = Union[int, float, Sequence[Union[int, float]]]


def _as_pair(value: PairValue, name: str) -> tuple[float, float]:
    if isinstance(value, (int, float)):
        v = float(value)
        return v, v

    if len(value) != 2:
        raise ValueError(f"{name} must be a number or a pair, but got {value}")

    return float(value[0]), float(value[1])


def _fixed_position(position: str, max_top: int, max_left: int) -> tuple[int, int]:
    position = position.lower().replace("-", "_")

    if position in {"center", "centre"}:
        return max_top // 2, max_left // 2
    if position in {"top_left", "tl"}:
        return 0, 0
    if position in {"top_right", "tr"}:
        return 0, max_left
    if position in {"bottom_left", "bl"}:
        return max_top, 0
    if position in {"bottom_right", "br"}:
        return max_top, max_left

    raise ValueError(
        "position must be one of: center, random, top_left, top_right, "
        f"bottom_left, bottom_right; got {position}"
    )


def _random_position(
    max_top: int, max_left: int, device: torch.device
) -> tuple[int, int]:
    top = torch.randint(0, max_top + 1, (1,), device=device).item()
    left = torch.randint(0, max_left + 1, (1,), device=device).item()
    return int(top), int(left)


def crop_attack(
    x: torch.Tensor,
    crop_ratio: PairValue = 0.8,
    crop_size: Optional[PairValue] = None,
    position: str = "center",
    same_on_batch: bool = True,
    fill_value: float = 0.0,
    clamp: bool = True,
) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"x must be 4D tensor (B, C, H, W), but got shape={x.shape}")

    if not x.is_floating_point():
        x = x.float()

    b, _, h, w = x.shape

    if crop_size is None:
        ratio_h, ratio_w = _as_pair(crop_ratio, "crop_ratio")
        if not (0 < ratio_h <= 1 and 0 < ratio_w <= 1):
            raise ValueError(
                "crop_ratio must be in (0, 1], but got " f"({ratio_h}, {ratio_w})"
            )
        crop_h = max(1, int(round(h * ratio_h)))
        crop_w = max(1, int(round(w * ratio_w)))
    else:
        size_h, size_w = _as_pair(crop_size, "crop_size")
        crop_h = int(round(size_h))
        crop_w = int(round(size_w))
        if crop_h <= 0 or crop_w <= 0:
            raise ValueError(f"crop_size must be > 0, but got ({crop_h}, {crop_w})")
        if crop_h > h or crop_w > w:
            raise ValueError(
                f"crop_size ({crop_h}, {crop_w}) cannot be larger than image size ({h}, {w})"
            )

    max_top = h - crop_h
    max_left = w - crop_w
    pos = position.lower().replace("-", "_")
    out = x.clone()

    if same_on_batch:
        if pos == "random":
            top, left = _random_position(max_top, max_left, x.device)
        else:
            top, left = _fixed_position(pos, max_top, max_left)

        out[:, :, top : top + crop_h, left : left + crop_w] = fill_value
    else:
        for i in range(b):
            if pos == "random":
                top, left = _random_position(max_top, max_left, x.device)
            else:
                top, left = _fixed_position(pos, max_top, max_left)

            out[i : i + 1, :, top : top + crop_h, left : left + crop_w] = fill_value

    return out.clamp(0.0, 1.0) if clamp else out


def attack_crop(*args, **kwargs) -> torch.Tensor:
    return crop_attack(*args, **kwargs)
