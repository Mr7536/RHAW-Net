import os
import torch
import numpy as np
from torch.utils.data import DataLoader
import torchvision.utils as vutils
from skimage.metrics import peak_signal_noise_ratio as psnr
from pytorch_msssim import ms_ssim
from PIL import Image

from models.HidingNet import HidingNet
from models.RevaelNet import RevaelNet

from data.ImageFolderDataset import MyImageFolder
import utils.transformed as transforms


def calc_metrics(pred, target):

    pred_t = pred.detach().cpu().clamp(0, 1)
    target_t = target.detach().cpu().clamp(0, 1)

    pred_np = pred_t.squeeze().permute(1, 2, 0).numpy()
    target_np = target_t.squeeze().permute(1, 2, 0).numpy()

    psnr_val = psnr(target_np, pred_np, data_range=1.0)

    ssim_val = ms_ssim(pred_t, target_t, data_range=1.0, size_average=False).item()

    return psnr_val, ssim_val


def load_single_image(path, image_size=256):
    transform = transforms.Compose(
        [
            transforms.Resize([image_size, image_size]),
            transforms.ToTensor(),
        ]
    )
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0)


def list_images(folder):
    exts = (".png", ".jpg", ".jpeg", ".bmp")
    return [
        os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts)
    ]


def save_image(tensor, path):
    vutils.save_image(tensor, path, normalize=True, padding=0)


def run_inference(
    test_cover_dir,
    secret_img_path,
    Hnet_path,
    Rnet_path,
    save_dir="test_results",
    image_size=256,
    batch_size=1,
):
    os.makedirs(save_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    Hnet = HidingNet(input_nc=6, output_nc=3).to(device)
    Rnet = RevaelNet(input_nc=3, output_nc=3).to(device)

    def load_with_module_strip(path, model):
        checkpoint = torch.load(path, map_location=device)
        state_dict = checkpoint
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        new_sd = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(new_sd, strict=False)
        print(f"Loaded {os.path.basename(path)}  (strict=False)")

    load_with_module_strip(Hnet_path, Hnet)
    load_with_module_strip(Rnet_path, Rnet)

    Hnet.eval()
    Rnet.eval()

    test_dataset = MyImageFolder(
        test_cover_dir,
        transforms.Compose(
            [
                transforms.Resize([image_size, image_size]),
                transforms.ToTensor(),
            ]
        ),
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    secret_list = list_images(secret_img_path)
    assert len(secret_list) > 0, "Secret 文件夹为空"

    metric_file = os.path.join(save_dir, "metrics.txt")
    f = open(metric_file, "w")
    f.write("===== Test Results =====\n\n")

    for s_idx, secret_path in enumerate(secret_list):

        secret_img = load_single_image(secret_path, image_size).to(device)

        psnr_c_sum = 0
        ssim_c_sum = 0
        psnr_s_sum = 0
        ssim_s_sum = 0

        for idx, cover in enumerate(test_loader):
            cover = cover.to(device)
            secret = secret_img.repeat(cover.size(0), 1, 1, 1)
            concat = torch.cat([cover, secret], dim=1)

            container = Hnet(concat)

            rev_secret = Rnet(container)

            psnr_c, ssim_c = calc_metrics(container[0:1], cover[0:1])
            psnr_s, ssim_s = calc_metrics(rev_secret[0:1], secret[0:1])

            psnr_c_sum += psnr_c
            psnr_s_sum += psnr_s
            ssim_c_sum += ssim_c
            ssim_s_sum += ssim_s

        num = len(test_loader)

        f.write(f"Secret {s_idx}: {os.path.basename(secret_path)}\n")
        f.write(f" PSNR(container) = {psnr_c_sum / num:.6f}\n")
        f.write(f" MS-SSIM(container) = {ssim_c_sum / num:.6f}\n")
        f.write(f" PSNR(secret) = {psnr_s_sum / num:.6f}\n")
        f.write(f" MS-SSIM(secret) = {ssim_s_sum / num:.6f}\n\n")

        print(
            f"[Secret {s_idx}] "
            f"PSNR_c={psnr_c_sum / num:.3f}, "
            f"PSNR_s={psnr_s_sum / num:.3f}, "
            f"SSIM_c={ssim_c_sum / num:.4f}, "
            f"SSIM_s={ssim_s_sum / num:.4f}"
        )

    f.close()
    print("====== 测试完成 ======")


if __name__ == "__main__":
    run_inference(
        test_cover_dir="datasets/test",
        secret_img_path="datasets/color_images",
        Hnet_path="training/2026-05-02-19_23/checkPoints/netH_epoch_217,sumloss=0.030392,Hloss=0.004792.pth",
        Rnet_path="training/2026-05-02-19_23/checkPoints/netR_epoch_217,sumloss=0.030392,Rloss=0.036571.pth",
        save_dir="training/test",
        image_size=256,
        batch_size=1,
    )
