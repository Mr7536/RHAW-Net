import torch
import torch.nn as nn
from typing import Optional
import kornia.augmentation as K
import kornia.geometry.transform as KT
import random


class ResizeRestore(nn.Module):
    def __init__(
        self,
        scale: float,
        interpolation: str = "bilinear",
        align_corners: Optional[bool] = False,
        antialias: bool = True,
    ):
        super().__init__()
        self.scale = float(scale)
        self.interpolation = interpolation
        self.align_corners = align_corners
        self.antialias = antialias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4, "input must be [B, C, H, W]"
        _, _, H, W = x.shape

        new_h = max(1, int(round(H * self.scale)))
        new_w = max(1, int(round(W * self.scale)))

        y = KT.resize(
            x,
            size=(new_h, new_w),
            interpolation=self.interpolation,
            align_corners=self.align_corners,
            antialias=self.antialias,
        )

        y = KT.resize(
            y,
            size=(H, W),
            interpolation=self.interpolation,
            align_corners=self.align_corners,
            antialias=self.antialias,
        )
        return y


class DifferentiableAttack(nn.Module):

    def __init__(self):
        super().__init__()

        self.attacks = nn.ModuleList(
            [
                ResizeRestore(
                    scale=0.70,
                    interpolation="bilinear",
                    align_corners=False,
                    antialias=True,
                ),
                ResizeRestore(
                    scale=0.90,
                    interpolation="bilinear",
                    align_corners=False,
                    antialias=True,
                ),
                K.RandomGaussianNoise(mean=0.0, std=0.02, p=1.0),
                K.RandomGaussianNoise(mean=0.0, std=0.03, p=1.0),
                K.RandomGaussianNoise(mean=0.0, std=0.04, p=1.0),
                K.RandomGaussianNoise(mean=0.0, std=0.05, p=1.0),
                K.RandomGaussianNoise(mean=0.0, std=0.06, p=1.0),
                K.RandomGaussianNoise(mean=0.0, std=0.07, p=1.0),
                K.RandomSaltAndPepperNoise(
                    amount=(0.01, 0.06), salt_vs_pepper=(0.4, 0.6), p=1.0
                ),
                K.RandomGaussianBlur(kernel_size=(3, 3), sigma=(0.2, 0.2), p=1.0),
                K.RandomGaussianBlur(kernel_size=(3, 3), sigma=(0.4, 0.4), p=1.0),
                K.RandomGaussianBlur(kernel_size=(3, 3), sigma=(0.6, 0.6), p=1.0),
                K.RandomGaussianBlur(kernel_size=(3, 3), sigma=(0.8, 0.8), p=1.0),
                K.RandomGaussianBlur(kernel_size=(3, 3), sigma=(1, 1), p=1.0),
                K.RandomMedianBlur(kernel_size=(3, 3), p=1.0),
                K.RandomMedianBlur(kernel_size=(5, 5), p=1.0),
                K.RandomMedianBlur(kernel_size=(7, 7), p=1.0),
                K.RandomMedianBlur(kernel_size=(9, 9), p=1.0),
                K.RandomBoxBlur(kernel_size=(3, 3), p=1.0),
                K.RandomBoxBlur(kernel_size=(5, 5), p=1.0),
                K.RandomBoxBlur(kernel_size=(7, 7), p=1.0),
                K.RandomBoxBlur(kernel_size=(9, 9), p=1.0),
                K.RandomJPEG(jpeg_quality=50, same_on_batch=False, keepdim=True, p=1.0),
                K.RandomJPEG(jpeg_quality=60, same_on_batch=False, keepdim=True, p=1.0),
                K.RandomJPEG(jpeg_quality=70, same_on_batch=False, keepdim=True, p=1.0),
                K.RandomJPEG(jpeg_quality=80, same_on_batch=False, keepdim=True, p=1.0),
                K.RandomJPEG(jpeg_quality=90, same_on_batch=False, keepdim=True, p=1.0),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        idx = torch.randint(
            low=0, high=len(self.attacks), size=(1,), device=x.device
        ).item()
        x = x.contiguous()
        return self.attacks[idx](x)


def apply_attack(
    batch_tensor: torch.Tensor,
    attack_module: Optional[nn.Module] = None,
    p: float = 0.5,
    per_image: bool = True,
):
    assert batch_tensor.ndim == 4, "batch_tensor must be [B,C,H,W]"
    B = batch_tensor.size(0)
    device = batch_tensor.device

    if attack_module is None:
        return batch_tensor
    out = batch_tensor

    if not per_image:
        if torch.rand(1, device=device) < p:
            out = attack_module(out)
        return out.clamp(0.0, 1.0)

    out_list = []
    for i in range(B):
        img = out[i : i + 1]
        if torch.rand(1, device=device) < p:
            attack = random.choice(attack_module.attacks)

            if isinstance(attack, K.RandomJPEG):

                img = attack(img.cpu()).to(device)
            else:
                img = attack(img)

        out_list.append(img)

    return torch.cat(out_list, dim=0).clamp(0.0, 1.0)
