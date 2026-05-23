import torch
import torch.nn as nn
from timm import create_model

class RevaelNet(nn.Module):
    def __init__(self, input_nc=3, output_nc=3, pretrained=False):
        super().__init__()

        # ===== 1 ConvNeXt Encoder =====
        self.encoder = create_model(
            'convnext_tiny', pretrained=pretrained, features_only=True, in_chans=input_nc
        )
        enc_channels = self.encoder.feature_info.channels()  # [96, 192, 384, 768]

        self.up4 = UpBlock(in_ch=enc_channels[3], skip_ch=enc_channels[2], out_ch=enc_channels[2])
        self.up3 = UpBlock(in_ch=enc_channels[2], skip_ch=enc_channels[1], out_ch=enc_channels[1])
        self.up2 = UpBlock(in_ch=enc_channels[1], skip_ch=enc_channels[0], out_ch=enc_channels[0])
        self.up1 = PixelShuffleUp(
            in_ch=enc_channels[0], # 96
            out_ch=enc_channels[0] // 2 # 48
        )
        self.up0 = PixelShuffleUp(
            in_ch=enc_channels[0] // 2, # 48
            out_ch=enc_channels[0] // 4 # 24
        )

        self.final = nn.Sequential(
            nn.Conv2d(enc_channels[0] // 4, output_nc, kernel_size=3, stride=1, padding=1, padding_mode='reflect'),
            nn.Sigmoid()
        )

    def forward(self, x):
        feats = self.encoder(x)
        f1, f2, f3, f4 = feats[0], feats[1], feats[2], feats[3]

        x = self.up4(f4, f3)  # 8→16
        x = self.up3(x, f2)   # 16→32
        x = self.up2(x, f1)   # 32→64
        x = self.up1(x)       # 64→128
        x = self.up0(x)       # 128→256
        out = self.final(x)
        return out


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.has_skip = skip_ch > 0

        # Upsample+Conv
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode='reflect'),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

        if self.has_skip:
            self.conv = nn.Sequential(
                nn.Conv2d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1, padding_mode='reflect'),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, padding_mode='reflect'),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, padding_mode='reflect'),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
            )

    def forward(self, x, skip=None):
        x = self.up(x)
        if self.has_skip and skip is not None:
            skip = torch.nn.functional.interpolate(skip, size=x.size()[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x
    
class PixelShuffleUp(nn.Module):
    def __init__(self, in_ch, out_ch, scale=2):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch * (scale ** 2),
            kernel_size=3,
            stride=1,
            padding=1,
            padding_mode='reflect'
        )
        self.ps = nn.PixelShuffle(scale)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.conv(x)        
        x = self.ps(x)
        # x = self.bn(x)        
        x = self.act(x)
        return x


# model = RevaelNet(pretrained=False, input_nc=3, output_nc=3)
# x = torch.randn(1, 3, 256, 256)
# y = model(x)
# print(y.shape)  # torch.Size([1, 3, 256, 256])
