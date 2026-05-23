import argparse
import os
import shutil
import socket
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.parallel
import torch.optim as optim
import torch.utils.data
import torchvision.utils as vutils
from tensorboardX import SummaryWriter

from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

import utils.transformed as transforms
from data.ImageFolderDataset import MyImageFolder
from models.HidingNet import HidingNet
from models.RevaelNet import RevaelNet
from pytorch_msssim import MS_SSIM


from utils.attack_kornia import apply_attack, DifferentiableAttack

attack_module = DifferentiableAttack().cuda()

DATA_DIR = "datasets/"


parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="train", help="train | val | test")
parser.add_argument(
    "--workers", type=int, default=8, help="number of data loading workers"
)
parser.add_argument("--batchSize", type=int, default=16, help="input batch size")
parser.add_argument("--imageSize", type=int, default=256, help="the number of frames")
parser.add_argument(
    "--niter", type=int, default=350, help="number of epochs to train for"
)
parser.add_argument(
    "--lr", type=float, default=0.001, help="learning rate, default=0.001"
)
parser.add_argument(
    "--decay_round",
    type=int,
    default=10,
    help="learning rate decay 0.5 each decay_round",
)
parser.add_argument(
    "--beta1", type=float, default=0.5, help="beta1 for adam. default=0.5"
)
parser.add_argument("--cuda", type=bool, default=True, help="enables cuda")
parser.add_argument("--ngpu", type=int, default=1, help="number of GPUs to use")
parser.add_argument(
    "--Hnet", default="", help="path to HidingNet (to continue training)"
)
parser.add_argument(
    "--Rnet", default="", help="path to RevaelNet (to continue training)"
)
parser.add_argument(
    "--trainpics", default="./training/", help="folder to output training images"
)
parser.add_argument(
    "--validationpics", default="./training/", help="folder to output validation images"
)
parser.add_argument(
    "--testPics", default="./training/", help="folder to output test images"
)
parser.add_argument(
    "--outckpts", default="./training/", help="folder to output checkpoints"
)
parser.add_argument("--outlogs", default="./training/", help="folder to output images")
parser.add_argument(
    "--outcodes", default="./training/", help="folder to save the experiment codes"
)
parser.add_argument("--beta", type=float, default=0.7, help="hyper parameter of beta")
parser.add_argument("--remark", default="", help="comment")


parser.add_argument(
    "--test",
    default="",
    help="test mode, you need give the test pics dirs in this param",
)

parser.add_argument(
    "--hostname",
    default=socket.gethostname(),
    help="the  host name of the running server",
)
parser.add_argument(
    "--debug", type=bool, default=False, help="debug mode do not create folders"
)
parser.add_argument(
    "--logFrequency",
    type=int,
    default=10,
    help="the frequency of print the log on the console",
)
parser.add_argument(
    "--resultPicFrequency",
    type=int,
    default=100,
    help="the frequency of save the resultPic",
)


def save_current_codes(des_path):
    main_file_path = os.path.realpath(__file__)
    cur_work_dir, mainfile = os.path.split(main_file_path)

    new_main_path = os.path.join(des_path, mainfile)
    shutil.copyfile(main_file_path, new_main_path)

    data_dir = cur_work_dir + "/data/"
    new_data_dir_path = des_path + "/data/"
    shutil.copytree(data_dir, new_data_dir_path)

    model_dir = cur_work_dir + "/models/"
    new_model_dir_path = des_path + "/models/"
    shutil.copytree(model_dir, new_model_dir_path)

    utils_dir = cur_work_dir + "/utils/"
    new_utils_dir_path = des_path + "/utils/"
    shutil.copytree(utils_dir, new_utils_dir_path)


def main():

    global opt, optimizerH, optimizerR, writer, logPath, schedulerH, schedulerR, val_loader, smallestLoss

    opt = parser.parse_args()

    if torch.cuda.is_available() and not opt.cuda:
        print("WARNING: You have a CUDA device, so you should probably run with --cuda")

    cudnn.benchmark = True

    if not opt.debug:
        try:
            cur_time = time.strftime("%Y-%m-%d-%H_%M", time.localtime())
            experiment_dir = cur_time + opt.remark
            opt.outckpts += experiment_dir + "/checkPoints"
            opt.trainpics += experiment_dir + "/trainPics"
            opt.validationpics += experiment_dir + "/validationPics"
            opt.outlogs += experiment_dir + "/trainingLogs"
            opt.outcodes += experiment_dir + "/codes"
            opt.testPics += experiment_dir + "/testPics"

            if not os.path.exists(opt.outckpts):
                os.makedirs(opt.outckpts)
            if not os.path.exists(opt.trainpics):
                os.makedirs(opt.trainpics)
            if not os.path.exists(opt.validationpics):
                os.makedirs(opt.validationpics)
            if not os.path.exists(opt.outlogs):
                os.makedirs(opt.outlogs)
            if not os.path.exists(opt.outcodes):
                os.makedirs(opt.outcodes)
            if (not os.path.exists(opt.testPics)) and opt.test != "":
                os.makedirs(opt.testPics)

        except OSError:
            print("==========make dir failed===================")

    logPath = opt.outlogs + "/%s_%d_log.txt" % (opt.dataset, opt.batchSize)

    save_current_codes(opt.outcodes)

    if opt.test == "":

        writer = SummaryWriter(comment="_" + opt.remark)

        traindir = os.path.join(DATA_DIR, "train")
        valdir = os.path.join(DATA_DIR, "val")

        train_dataset = MyImageFolder(
            traindir,
            transforms.Compose(
                [
                    transforms.Resize([opt.imageSize, opt.imageSize]),
                    transforms.ToTensor(),
                ]
            ),
        )
        val_dataset = MyImageFolder(
            valdir,
            transforms.Compose(
                [
                    transforms.Resize([opt.imageSize, opt.imageSize]),
                    transforms.ToTensor(),
                ]
            ),
        )
        assert train_dataset
        assert val_dataset
    else:
        opt.Hnet = "./checkPoint/netH_epoch_73,sumloss=0.000447,Hloss=0.000258.pth"
        opt.Rnet = "./checkPoint/netR_epoch_73,sumloss=0.000447,Rloss=0.000252.pth"
        testdir = opt.test
        test_dataset = MyImageFolder(
            testdir,
            transforms.Compose(
                [
                    transforms.Resize([opt.imageSize, opt.imageSize]),
                    transforms.ToTensor(),
                ]
            ),
        )
        assert test_dataset

    Hnet = HidingNet(input_nc=6, output_nc=3, pretrained=False)
    Hnet.cuda()

    if opt.Hnet != "":
        Hnet.load_state_dict(torch.load(opt.Hnet))
    if opt.ngpu > 1:
        Hnet = torch.nn.DataParallel(Hnet).cuda()

    Rnet = RevaelNet(input_nc=3, output_nc=3, pretrained=False)
    Rnet.cuda()

    if opt.Rnet != "":
        Rnet.load_state_dict(torch.load(opt.Rnet))
    if opt.ngpu > 1:
        Rnet = torch.nn.DataParallel(Rnet).cuda()

    ms_ssim_loss = MS_SSIM(data_range=1.0, size_average=True, channel=3).cuda()
    smoothL1_loss = nn.SmoothL1Loss(beta=0.02).cuda()

    def mixed_loss(pred, target, alpha=0.8):
        loss_ssim = 1 - ms_ssim_loss(pred, target)
        loss_L1 = smoothL1_loss(pred, target)

        return alpha * loss_ssim + (1 - alpha) * loss_L1

    criterion = mixed_loss

    if opt.test == "":

        optimizerH = optim.AdamW(
            Hnet.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999), weight_decay=0.01
        )
        optimizerR = optim.AdamW(
            Rnet.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999), weight_decay=0.01
        )

        schedulerH = ReduceLROnPlateau(optimizerH, mode="min", factor=0.5, patience=5)
        schedulerR = ReduceLROnPlateau(optimizerR, mode="min", factor=0.5, patience=10)

        train_loader = DataLoader(
            train_dataset,
            batch_size=opt.batchSize,
            shuffle=True,
            num_workers=int(opt.workers),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=opt.batchSize,
            shuffle=False,
            num_workers=int(opt.workers),
        )
        smallestLoss = 10000
        print_log(
            "#################  training is beginning #####################", logPath
        )

        for epoch in range(opt.niter):
            "train"
            train(train_loader, epoch, Hnet=Hnet, Rnet=Rnet, criterion=criterion)

            "validation"
            val_hloss, val_rloss, val_sumloss = validation(
                val_loader, epoch, Hnet=Hnet, Rnet=Rnet, criterion=criterion
            )
            "adjust learning rate"
            schedulerH.step(val_sumloss)
            schedulerR.step(val_rloss)

            if val_sumloss < globals()["smallestLoss"]:
                globals()["smallestLoss"] = val_sumloss

                torch.save(
                    Hnet.state_dict(),
                    "%s/netH_epoch_%d,sumloss=%.6f,Hloss=%.6f.pth"
                    % (opt.outckpts, epoch, val_sumloss, val_hloss),
                )
                torch.save(
                    Rnet.state_dict(),
                    "%s/netR_epoch_%d,sumloss=%.6f,Rloss=%.6f.pth"
                    % (opt.outckpts, epoch, val_sumloss, val_rloss),
                )
        writer.close()

    else:
        test_loader = DataLoader(
            test_dataset,
            batch_size=opt.batchSize,
            shuffle=False,
            num_workers=int(opt.workers),
        )
        test(test_loader, 0, Hnet=Hnet, Rnet=Rnet, criterion=criterion)
        print(
            "################## test is completed, the results are saved in the ./training/time/testPics/###########"
        )


def train(train_loader, epoch, Hnet, Rnet, criterion):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    Hlosses = AverageMeter()
    Rlosses = AverageMeter()
    SumLosses = AverageMeter()

    Hnet.train()
    Rnet.train()

    start_time = time.time()

    for i, data in enumerate(train_loader, 0):
        data_time.update(time.time() - start_time)

        all_pics = data
        this_batch_size = int(all_pics.size()[0] / 2)

        cover_img = all_pics[0:this_batch_size, :, :, :]
        secret_img = all_pics[this_batch_size : this_batch_size * 2, :, :, :]
        concat_img = torch.cat([cover_img, secret_img], dim=1)

        if opt.cuda:
            cover_img = cover_img.cuda()
            secret_img = secret_img.cuda()
            concat_img = concat_img.cuda()

        optimizerR.zero_grad()
        optimizerH.zero_grad()

        container_img = Hnet(concat_img)
        errH = criterion(container_img, cover_img)

        rev_secret_img = Rnet(container_img)
        errR = criterion(rev_secret_img, secret_img)

        concat_img_cycle = torch.cat([cover_img, rev_secret_img], dim=1)
        container_img2 = Hnet(concat_img_cycle)
        errCyc = criterion(container_img2, container_img)

        err_sum = errH + opt.beta * errR + 0.1 * errCyc
        err_sum.backward()
        optimizerH.step()
        optimizerR.step()

        Hlosses.update(errH.item(), this_batch_size)
        Rlosses.update(errR.item(), this_batch_size)
        SumLosses.update(err_sum.item(), this_batch_size)
        batch_time.update(time.time() - start_time)
        start_time = time.time()

        log = (
            "[%d/%d][%d/%d]\tLoss_H: %.4f Loss_R: %.4f Loss_sum: %.4f \tdatatime: %.4f \tbatchtime: %.4f"
            % (
                epoch,
                opt.niter,
                i,
                len(train_loader),
                Hlosses.val,
                Rlosses.val,
                SumLosses.val,
                data_time.val,
                batch_time.val,
            )
        )

        if i % opt.logFrequency == 0:
            print_log(log, logPath)
        else:
            print_log(log, logPath, console=False)

        if epoch % 1 == 0 and i % opt.resultPicFrequency == 0:
            save_result_pic(
                this_batch_size,
                cover_img,
                container_img.data,
                secret_img,
                rev_secret_img.data,
                epoch,
                i,
                opt.trainpics,
            )

    epoch_log = (
        "one epoch time is %.4f======================================================================"
        % (batch_time.sum)
        + "\n"
    )
    epoch_log = (
        epoch_log
        + "epoch learning rate: optimizerH_lr = %.8f      optimizerR_lr = %.8f"
        % (optimizerH.param_groups[0]["lr"], optimizerR.param_groups[0]["lr"])
        + "\n"
    )
    epoch_log = epoch_log + "epoch_Hloss=%.6f\tepoch_Rloss=%.6f\tepoch_sumLoss=%.6f" % (
        Hlosses.avg,
        Rlosses.avg,
        SumLosses.avg,
    )
    print_log(epoch_log, logPath)

    if not opt.debug:

        writer.add_scalar("lr/H_lr", optimizerH.param_groups[0]["lr"], epoch)
        writer.add_scalar("lr/R_lr", optimizerR.param_groups[0]["lr"], epoch)
        writer.add_scalar("lr/beta", opt.beta, epoch)

        writer.add_scalar("train/R_loss", Rlosses.avg, epoch)
        writer.add_scalar("train/H_loss", Hlosses.avg, epoch)
        writer.add_scalar("train/sum_loss", SumLosses.avg, epoch)


def validation(val_loader, epoch, Hnet, Rnet, criterion):
    print(
        "############################### validation begin ########################################################"
    )
    start_time = time.time()
    Hnet.eval()
    Rnet.eval()
    Hlosses = AverageMeter()
    Rlosses = AverageMeter()
    for i, data in enumerate(val_loader, 0):
        all_pics = data
        this_batch_size = int(all_pics.size()[0] / 2)

        cover_img = all_pics[0:this_batch_size, :, :, :]
        secret_img = all_pics[this_batch_size : this_batch_size * 2, :, :, :]
        concat_img = torch.cat([cover_img, secret_img], dim=1)

        if opt.cuda:
            cover_img = cover_img.cuda()
            secret_img = secret_img.cuda()
            concat_img = concat_img.cuda()

        container_img = Hnet(concat_img)
        errH = criterion(container_img, cover_img)
        Hlosses.update(errH.item(), this_batch_size)

        rev_secret_img = Rnet(container_img)
        errR = criterion(rev_secret_img, secret_img)
        Rlosses.update(errR.item(), this_batch_size)

        if i % 50 == 0:
            save_result_pic(
                this_batch_size,
                cover_img,
                container_img.data,
                secret_img,
                rev_secret_img.data,
                epoch,
                i,
                opt.validationpics,
            )

    val_hloss = Hlosses.avg
    val_rloss = Rlosses.avg
    val_sumloss = val_hloss + opt.beta * val_rloss

    val_time = time.time() - start_time
    val_log = (
        "validation[%d] val_Hloss = %.6f\t val_Rloss = %.6f\t val_Sumloss = %.6f\t validation time=%.2f"
        % (epoch, val_hloss, val_rloss, val_sumloss, val_time)
    )
    print_log(val_log, logPath)

    if not opt.debug:
        writer.add_scalar("validation/H_loss_avg", Hlosses.avg, epoch)
        writer.add_scalar("validation/R_loss_avg", Rlosses.avg, epoch)
        writer.add_scalar("validation/sum_loss_avg", val_sumloss, epoch)

    print(
        "########################################### validation end ########################################################"
    )
    return val_hloss, val_rloss, val_sumloss


def test(test_loader, epoch, Hnet, Rnet, criterion):
    print(
        "############################################### test begin ########################################################"
    )
    start_time = time.time()
    Hnet.eval()
    Rnet.eval()
    Hlosses = AverageMeter()
    Rlosses = AverageMeter()
    for i, data in enumerate(test_loader, 0):
        Hnet.zero_grad()
        Rnet.zero_grad()
        all_pics = data
        this_batch_size = int(all_pics.size()[0] / 2)

        cover_img = all_pics[0:this_batch_size, :, :, :]
        secret_img = all_pics[this_batch_size : this_batch_size * 2, :, :, :]

        concat_img = torch.cat([cover_img, secret_img], dim=1)

        if opt.cuda:
            cover_img = cover_img.cuda()
            secret_img = secret_img.cuda()
            concat_img = concat_img.cuda()

        container_img = Hnet(concat_img)
        errH = criterion(container_img, cover_img)
        Hlosses.update(errH.item(), this_batch_size)

        rev_secret_img = Rnet(container_img)

        errR = criterion(rev_secret_img, secret_img)
        Rlosses.update(errR.item(), this_batch_size)
        save_result_pic(
            this_batch_size,
            cover_img,
            container_img.data,
            secret_img,
            rev_secret_img.data,
            epoch,
            i,
            opt.testPics,
        )

    val_hloss = Hlosses.avg
    val_rloss = Rlosses.avg
    val_sumloss = val_hloss + opt.beta * val_rloss

    val_time = time.time() - start_time
    val_log = (
        "validation[%d] val_Hloss = %.6f\t val_Rloss = %.6f\t val_Sumloss = %.6f\t validation time=%.2f"
        % (epoch, val_hloss, val_rloss, val_sumloss, val_time)
    )
    print_log(val_log, logPath)

    print(
        "################################################# test end ########################################################"
    )
    return val_hloss, val_rloss, val_sumloss


def print_log(log_info, log_path, console=True):

    if console:
        print(log_info)

    if not opt.debug:

        if not os.path.exists(log_path):
            fp = open(log_path, "w")
            fp.writelines(log_info + "\n")
        else:
            with open(log_path, "a+") as f:
                f.writelines(log_info + "\n")


def save_result_pic(
    this_batch_size,
    originalLabelv,
    ContainerImg,
    secretLabelv,
    RevSecImg,
    epoch,
    i,
    save_path,
):
    if not opt.debug:
        originalFrames = originalLabelv.resize_(
            this_batch_size, 3, opt.imageSize, opt.imageSize
        )
        containerFrames = ContainerImg.resize_(
            this_batch_size, 3, opt.imageSize, opt.imageSize
        )
        secretFrames = secretLabelv.resize_(
            this_batch_size, 3, opt.imageSize, opt.imageSize
        )
        revSecFrames = RevSecImg.resize_(
            this_batch_size, 3, opt.imageSize, opt.imageSize
        )

        showContainer = torch.cat([originalFrames, containerFrames], 0)
        showReveal = torch.cat([secretFrames, revSecFrames], 0)

        resultImg = torch.cat([showContainer, showReveal], 0)
        resultImgName = "%s/ResultPics_epoch%03d_batch%04d.png" % (save_path, epoch, i)
        vutils.save_image(
            resultImg, resultImgName, nrow=this_batch_size, padding=1, normalize=False
        )


def apply_albumentations(batch_tensor, transform):
    imgs = []
    for img in batch_tensor.detach().cpu():
        img_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        aug_img = transform(image=img_np)["image"]
        aug_img = torch.from_numpy(aug_img.astype(np.float32) / 255.0).permute(2, 0, 1)
        imgs.append(aug_img)
    return torch.stack(imgs).to(batch_tensor.device)


class AverageMeter(object):

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


if __name__ == "__main__":
    main()
