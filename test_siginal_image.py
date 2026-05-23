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
from tqdm import tqdm

from utils.attack_improcess import build_attack_transform
from utils.attack_improcess import apply_attack2
from utils.attack_resize import resize_attack
from utils.attack_rotation import rotate_attack
from utils.attack_affine import affine_attack
from utils.attack_crop import crop_attack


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


def save_image(tensor, path):
    vutils.save_image(tensor, path, normalize=False, padding=0)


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

    secret_img = load_single_image(secret_img_path, image_size).to(device)

    metric_file = os.path.join(save_dir, "metrics.txt")
    f = open(metric_file, "w")
    f.write("===== Test Results =====\n\n")

    psnr_c_sum = 0
    ssim_c_sum = 0
    psnr_s_sum = 0
    ssim_s_sum = 0
    for idx, cover in enumerate(tqdm(test_loader, total=len(test_loader))):

        cover = cover.to(device)
        secret = secret_img.repeat(cover.size(0), 1, 1, 1)

        concat = torch.cat([cover, secret], dim=1)

        container = Hnet(concat)

        rev_secret = Rnet(container)
        differences = torch.abs(container - cover) * 10
        differences2 = torch.abs(rev_secret - secret) * 10

        psnr_c, ssim_c = calc_metrics(container[0:1], cover[0:1])
        psnr_s, ssim_s = calc_metrics(rev_secret[0:1], secret[0:1])

        psnr_c_sum = psnr_c_sum + psnr_c
        psnr_s_sum = psnr_s_sum + psnr_s
        ssim_c_sum = ssim_c_sum + ssim_c
        ssim_s_sum = ssim_s_sum + ssim_s

        save_image(container, f"{save_dir}/{idx:04d}_container.png")
        save_image(rev_secret, f"{save_dir}/{idx:04d}_revealed.png")
        save_image(differences, f"{save_dir}/{idx:04d}_differences.png")
        save_image(differences2, f"{save_dir}/{idx:04d}_differences2.png")

    f.close()

    print(
        "psnr(cover):",
        psnr_c_sum / 200,
        "psnr(secret):",
        psnr_s_sum / 200,
        "ssim(cover):",
        ssim_c_sum / 200,
        "ssim(secret):",
        ssim_s_sum / 200,
    )


if __name__ == "__main__":
    run_inference(
        test_cover_dir="datasets/test",
        secret_img_path="datasets/color_images/w1.png",
        Hnet_path="training/循环训练鲁棒实验/checkPoints/netH_epoch_281,sumloss=0.068781,Hloss=0.008863.pth",
        Rnet_path="training/循环训练鲁棒实验/checkPoints/netR_epoch_281,sumloss=0.068781,Rloss=0.059918.pth",
        save_dir="training/test_w1",
        image_size=256,
        batch_size=1,
    )
