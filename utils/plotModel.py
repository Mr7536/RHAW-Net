from models.HidingNet import HidingNet
from torchinfo import summary
import torch


model = HidingNet(input_nc=6, output_nc=3, pretrained=False)
summary(
    model,
    input_size=(1, 6, 256, 256),
    depth=5,
    col_names=["input_size", "output_size", "num_params", "trainable"],
)
