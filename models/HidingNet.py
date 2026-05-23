# encoding: utf-8
import torch
import torch.nn as nn
from timm import create_model

class HidingNet(nn.Module):
    def __init__(self, input_nc=6, output_nc=3, pretrained=False):
        super().__init__()

        # ===== 1 Encoder =====
        self.encoder = create_model(
            'convnext_tiny', pretrained=pretrained, features_only=True, in_chans=input_nc
        )
        enc_channels = self.encoder.feature_info.channels()  # [96, 192, 384, 768]

        # ===== 2 Decoder：=====
        self.up4 = UpBlock(in_ch=enc_channels[3], skip_ch=enc_channels[2], out_ch=enc_channels[2])  # 8*8/16*16
        self.up3 = UpBlock(in_ch=enc_channels[2], skip_ch=enc_channels[1], out_ch=enc_channels[1])  # 16*16/32*32
        self.up2 = UpBlock(in_ch=enc_channels[1], skip_ch=enc_channels[0], out_ch=enc_channels[0])  # 32*32/64*64 

        self.up1 = PixelShuffleUp(
            in_ch=enc_channels[0], # 96
            out_ch=enc_channels[0] // 2, # 48
            enable_detail=True,
            enable_spatial_attention=True,
            detail_scale_init=0.05,
            padding_mode='reflect',
        )
        self.up0 = PixelShuffleUp(
            in_ch=enc_channels[0] // 2, # 48
            out_ch=enc_channels[0] // 4, # 24
            enable_detail=True,
            enable_spatial_attention=False,
            detail_scale_init=0.01,
            padding_mode='replicate',
        )

        self.final = nn.Sequential(
            nn.Conv2d(enc_channels[0] // 4, output_nc, kernel_size=3, stride=1, padding=1, padding_mode='replicate'),
            # nn.GELU(), #
            # nn.Conv2d(3, output_nc, 3, 1, 1, padding_mode='replicate')
        )
        self.res_scale = 0.05

    def forward(self, x):
        cover = x[:, :3]

        feats = self.encoder(x)
        f1, f2, f3, f4 = feats[0], feats[1], feats[2], feats[3]

        # ===== Decoder =====
        x = self.up4(f4, f3)  # 8→16
        x = self.up3(x, f2)   # 16→32
        x = self.up2(x, f1)   # 32→64
        x = self.up1(x)       # 64→128
        x = self.up0(x)       # 128→256
        residual = torch.tanh(self.final(x))
        out = torch.clamp(cover + self.res_scale * residual, 0.0, 1.0)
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
                nn.Conv2d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1,padding_mode='reflect'),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1,padding_mode='reflect'),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1,padding_mode='reflect'),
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

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 8)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_attn = self.mlp(self.avg_pool(x))
        max_attn = self.mlp(self.max_pool(x))
        attn = avg_attn + max_attn
        return self.sigmoid(attn)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7)
        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            2, 1,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
            padding_mode='reflect'
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_map, max_map], dim=1)
        return self.sigmoid(self.conv(x_cat))


class PixelShuffleUp(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        scale=2,
        enable_detail=True,
        enable_spatial_attention=True,
        detail_scale_init=0.1,
        padding_mode='reflect',
    ):
        super().__init__()
        self.enable_detail = enable_detail
        self.enable_spatial_attention = enable_spatial_attention

        self.conv = nn.Conv2d(
            in_ch,
            out_ch * (scale ** 2),
            kernel_size=3,
            stride=1,
            padding=1,
            padding_mode=padding_mode
        )
        self.ps = nn.PixelShuffle(scale)

        self.local3 = nn.Conv2d(
            out_ch, out_ch,
            kernel_size=3, stride=1, padding=1,
            groups=out_ch, padding_mode=padding_mode
        )
        self.local5 = nn.Conv2d(
            out_ch, out_ch,
            kernel_size=5, stride=1, padding=2,
            groups=out_ch, padding_mode=padding_mode
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=1, stride=1, padding=0),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, padding_mode=padding_mode)
        )

        self.ca = ChannelAttention(out_ch, reduction=4)
        self.sa = SpatialAttention(kernel_size=7)

        self.gate = nn.Sequential(
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

        self.detail_scale = nn.Parameter(torch.tensor(detail_scale_init))

    def forward(self, x):
        base = self.ps(self.conv(x))   # [B, out_ch, H*2, W*2]

        if not self.enable_detail:
            return base

        d3 = self.local3(base)
        d5 = self.local5(base)
        detail = self.fuse(torch.cat([d3, d5], dim=1))

        detail = self.ca(detail) * detail

        if self.enable_spatial_attention:
            detail = self.sa(detail) * detail

        gate = self.gate(torch.cat([base, detail], dim=1))

        out = base + self.detail_scale * gate * detail
        return out


# model = HidingNet(pretrained=False, input_nc=6, output_nc=3)
# x = torch.randn(1, 6, 256, 256)
# y = model(x)
# print(y.shape)  # torch.Size([1, 3, 256, 256])
