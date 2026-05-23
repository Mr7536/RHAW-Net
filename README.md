# RHAW-Net

> I would like to express my sincere gratitude Associate Professor to Professor Xu Xi for his generous guidance and support throughout this work.

**RHAW-Net: A Recursive Optimization Heterogeneous Asymmetric Watermarking Network for Remote Sensing Images**

This repository contains the PyTorch implementation of **RHAW-Net**, a deep-learning-based watermarking framework for remote sensing images. The system hides a secret image or watermark into a cover remote sensing image and then reconstructs the hidden content from the generated container image.

## Overview

RHAW-Net is built from two heterogeneous and asymmetric neural networks:

- **Hiding Network (`Hnet`)**: embeds the secret image into the cover image and produces a visually similar container image.
- **Reveal Network (`Rnet`)**: extracts or reconstructs the secret image from the container image.

The recursive optimization idea is implemented by feeding the recovered secret back into the hiding network and applying a consistency constraint. This helps improve the stability of embedding and extraction under image degradation and attack transformations.

## Overall Architecture

The file `image1.png` illustrates the overall architecture of RHAW-Net:

![Overall architecture of RHAW-Net](image1.png)

Unlike conventional joint training methods that directly optimize the hiding network and reveal network together with a single forward embedding-extraction path, RHAW-Net introduces a recursive optimization strategy. After the first embedding and recovery process, the recovered secret is fed back into the hiding stage to form an additional optimization loop. This recursive constraint encourages the hiding network to generate more stable container images and helps the reveal network recover the watermark more reliably, especially when remote sensing images are affected by compression, noise, blur, resizing, or other attacks.

## Main Features

- ConvNeXt-Tiny backbone with UNet-style decoder.
- Asymmetric hiding and reveal networks.
- Residual embedding strategy for better visual fidelity.
- Recursive optimization for robust watermark reconstruction.
- Differentiable attack simulation with Kornia.
- Optional image-processing attacks with Albumentations and OpenCV.
- Evaluation with PSNR and MS-SSIM.
- Training logs, checkpoints, visualization images, and inference tools.

## Repository Structure

```text
RHAW-Net/
|-- data/
|   `-- ImageFolderDataset.py        # Image dataset loader
|-- models/
|   |-- HidingNet.py                 # Hiding network: cover + secret -> container
|   `-- RevaelNet.py                 # Reveal network: container -> recovered secret
|-- utils/
|   |-- transformed.py               # Local image transform utilities
|   |-- attack.py                    # Albumentations-based attack utilities
|   |-- attack_kornia.py             # Differentiable Kornia attacks for robust training
|   |-- attack_improcess.py          # Manually selected image-processing attacks
|   |-- attack_resize.py             # Resize attack
|   |-- attack_rotation.py           # Rotation attack
|   |-- attack_affine.py             # Affine attack
|   |-- attack_crop.py               # Cropping/occlusion attack
|   `-- plotModel.py                 # Model summary helper
|-- main1.py                         # Recursive optimization training script
|-- train_attack.py                  # Robust fine-tuning from existing checkpoints
|-- test_siginal_image.py            # Single-secret inference test
|-- test_mult_image.py               # Multi-secret inference test
|-- image1.png                       # Overall architecture of RHAW-Net
`-- README.md
```

## Environment

Recommended:

- Python 3.10+
- PyTorch with CUDA support
- NVIDIA GPU for training

Main dependencies:

```text
torch
torchvision
timm
tensorboardX
pytorch-msssim
kornia
albumentations
opencv-python
numpy
pillow
scikit-image
tqdm
torchinfo
```

Install common dependencies with:

```bash
pip install timm tensorboardX pytorch-msssim kornia albumentations opencv-python numpy pillow scikit-image tqdm torchinfo
```

Install PyTorch separately according to your CUDA version.

## Dataset Layout

The current scripts expect the dataset to be organized as:

```text
datasets/
|-- train/
|-- val/
|-- test/
`-- color_images/
```

Suggested usage:

- `datasets/train`: training remote sensing images.
- `datasets/val`: validation remote sensing images.
- `datasets/test`: cover images for inference.
- `datasets/color_images`: secret images or watermark images for testing.

The current `MyImageFolder` loader reads image files directly under the specified directory. It does not recursively scan nested class folders.

Example:

```text
datasets/train/000001.png
datasets/train/000002.png
datasets/val/000001.png
datasets/test/000001.png
datasets/color_images/w1.png
```

During training, each batch is split into two halves:

```python
this_batch_size = int(all_pics.size()[0] / 2)
cover_img = all_pics[0:this_batch_size]
secret_img = all_pics[this_batch_size:this_batch_size * 2]
```

Therefore:

- Use an even `--batchSize`.
- Keep only image files in the dataset directories.
- Consider adding `drop_last=True` to the `DataLoader` if the final batch may be incomplete.

## Network Design

### Hiding Network

File:

```text
models/HidingNet.py
```

`HidingNet` takes a 6-channel tensor formed by concatenating `cover` and `secret`. It predicts a small residual and adds it back to the cover image:

```python
residual = torch.tanh(self.final(x))
out = torch.clamp(cover + self.res_scale * residual, 0.0, 1.0)
```

This residual embedding strategy helps preserve the visual quality of the cover image.

### Reveal Network

File:

```text
models/RevaelNet.py
```

`RevaelNet` takes the 3-channel container image and reconstructs the secret image. Its final layer uses `Sigmoid`, so the output is constrained to `[0, 1]`.

## Loss Function

The training scripts mainly use a mixed MS-SSIM and Smooth L1 loss:

```python
loss_ssim = 1 - MS_SSIM(pred, target)
loss_l1 = SmoothL1Loss(pred, target)
loss = alpha * loss_ssim + (1 - alpha) * loss_l1
```

For recursive optimization, the code also includes a cycle consistency loss:

```text
sum_loss = Hloss + beta * Rloss + 0.1 * cycle_loss
```

## Training

### Recursive Training

Use `main1.py` for recursive optimization training:

```bash
python main1.py --batchSize 16 --niter 350 --lr 0.001 --beta 0.7 --remark _cycle
```

### Robust Fine-Tuning Script

`train_attack.py` is designed for robust fine-tuning from existing checkpoints. Before running it, update the hard-coded checkpoint paths:

```python
Hnet.load_state_dict(torch.load("...netH...pth"))
Rnet.load_state_dict(torch.load("...netR...pth"))
```

Then run:

```bash
python train_attack.py --batchSize 16 --niter 350 --lr 0.0001 --beta 0.3 --remark _attack
```

## Attack Simulation

### Differentiable Attacks

File:

```text
utils/attack_kornia.py
```

This module is mainly used during training. It includes:

- Resize-and-restore attack.
- Gaussian noise.
- Salt-and-pepper noise.
- Gaussian blur.
- Median blur.
- Box blur.
- JPEG compression.

Example:

```python
attack_module = DifferentiableAttack().cuda()

container_img_noise = apply_attack(
    container_img,
    attack_module=attack_module,
    p=0.5,
    per_image=True
)
```

### Image-Processing and Geometric Attacks

These utilities are mainly used for testing and ablation:

```text
utils/attack.py
utils/attack_improcess.py
utils/attack_resize.py
utils/attack_rotation.py
utils/attack_affine.py
utils/attack_crop.py
```

They support JPEG compression, noise, blur, resize, rotation, affine transformation, and crop/occlusion attacks.

## Inference and Evaluation

### Single-Secret Test

Script:

```text
test_siginal_image.py
```

This script uses one secret image and embeds it into every cover image in `datasets/test`.

Before running, update the paths at the bottom of the script:

```python
run_inference(
    test_cover_dir="datasets/test",
    secret_img_path="datasets/color_images/w1.png",
    Hnet_path="training/.../checkPoints/netH_....pth",
    Rnet_path="training/.../checkPoints/netR_....pth",
    save_dir="training/test_w1",
    image_size=256,
    batch_size=1
)
```

Run:

```bash
python test_siginal_image.py
```

Saved outputs include:

- `*_container.png`: watermarked/container image.
- `*_revealed.png`: recovered secret image.
- `*_differences.png`: enlarged difference between container and cover.
- `*_differences2.png`: enlarged difference between recovered and original secret.
- `metrics.txt`: evaluation results.

### Multi-Secret Test

Script:

```text
test_mult_image.py
```

This script evaluates all secret images in a folder:

```python
run_inference(
    test_cover_dir="datasets/test",
    secret_img_path="datasets/color_images",
    Hnet_path="training/.../checkPoints/netH_....pth",
    Rnet_path="training/.../checkPoints/netR_....pth",
    save_dir="training/test",
    image_size=256,
    batch_size=1
)
```

Run:

```bash
python test_mult_image.py
```

## Metrics

The evaluation scripts report:

| Metric | Meaning |
| --- | --- |
| `PSNR(container, cover)` | Visual fidelity of the watermarked image. |
| `MS-SSIM(container, cover)` | Structural similarity between container and cover. |
| `PSNR(recovered, secret)` | Reconstruction quality of the hidden secret. |
| `MS-SSIM(recovered, secret)` | Structural similarity between recovered and original secret. |

For watermarking in remote sensing images, high container quality is important because the watermarked image should preserve visual and spatial details of the original remote sensing image.

## Logs and Visualization

### TensorBoard

Training scripts use `tensorboardX.SummaryWriter`.

Start TensorBoard with:

```bash
tensorboard --logdir runs
```

## Important Notes

1. Several scripts contain hard-coded paths. Update them before training or testing.
2. Use an even `batchSize`, because each batch is split into cover and secret halves.
3. On Windows, set `--workers 0` if multiprocessing causes DataLoader issues.
4. If a checkpoint was trained with `DataParallel`, parameter names may start with `module.`. The test scripts already strip this prefix during loading.
5. `test_siginal_image.py` keeps the original filename spelling used in this project.
6. Some source-code comments may appear garbled in certain terminals because of encoding issues, but this does not normally affect execution.

## Suggested Workflow

1. Prepare remote sensing images under `datasets/train`, `datasets/val`, and `datasets/test`.
2. Prepare watermark or secret images under `datasets/color_images`.
3. Train a clean recursive model with `main1.py`.
4. Fine-tune a robust model with `train_attack.py`.
5. Evaluate with `test_siginal_image.py` or `test_mult_image.py`.

## Citation

If you found this code helpful, please cite the corresponding paper:

```text
RHAW-Net: A Recursive Optimization Heterogeneous Asymmetric Watermarking Network for Remote Sensing Images
```
