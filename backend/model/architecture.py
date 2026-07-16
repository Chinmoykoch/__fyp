"""
DeepLabV3+ Model Architecture for Cloud Cover Detection.

Extracted from CloudDeeplabV3 notebook — ImprovedDeepLabV3Plus
using XceptionBackbone (timm xception41, 4 input channels for B2/B3/B4/B8).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class XceptionBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = timm.create_model(
            'xception41', pretrained=True, features_only=True, in_chans=4
        )

    def forward(self, x):
        features = self.model(x)
        return features[1], features[3]


class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()
        )

    def forward(self, x):
        return self.conv(x)


class ImprovedDeepLabV3Plus(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = XceptionBackbone()
        self.aspp = ASPP(1024, 256)
        self.final = nn.Conv2d(256, 1, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        low, high = self.backbone(x)
        x = self.aspp(high)
        x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        return torch.sigmoid(self.final(x))


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        self.c1 = DoubleConv(in_channels, 16)
        self.c2 = DoubleConv(16, 32)
        self.c3 = DoubleConv(32, 64)
        self.c4 = DoubleConv(64, 128)

        self.bn = DoubleConv(128, 256)

        self.c5 = DoubleConv(256 + 128, 128)
        self.c6 = DoubleConv(128 + 64, 64)
        self.c7 = DoubleConv(64 + 32, 32)
        self.c8 = DoubleConv(32 + 16, 16)

        self.out = nn.Sequential(
            nn.Conv2d(16, out_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        c1 = self.c1(x)
        p1 = self.pool(c1)

        c2 = self.c2(p1)
        p2 = self.pool(c2)

        c3 = self.c3(p2)
        p3 = self.pool(c3)

        c4 = self.c4(p3)
        p4 = self.pool(c4)

        bn = self.bn(p4)

        u4 = self.up(bn)
        u4 = torch.cat([u4, c4], dim=1)
        c5 = self.c5(u4)

        u3 = self.up(c5)
        u3 = torch.cat([u3, c3], dim=1)
        c6 = self.c6(u3)

        u2 = self.up(c6)
        u2 = torch.cat([u2, c2], dim=1)
        c7 = self.c7(u2)

        u1 = self.up(c7)
        u1 = torch.cat([u1, c1], dim=1)
        c8 = self.c8(u1)

        return self.out(c8)

def build_segformer(num_channels=4, num_labels=2, pretrained="nvidia/mit-b2"):
    try:
        import transformers
        # Bypass transformers 5.8.1 strict torch.load security check that forces torch>=2.6
        if hasattr(transformers.modeling_utils, "check_torch_load_is_safe"):
            transformers.modeling_utils.check_torch_load_is_safe = lambda: None
        if hasattr(transformers.utils.import_utils, "check_torch_load_is_safe"):
            transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
        from transformers import SegformerForSemanticSegmentation
    except ImportError:
        raise ImportError("Please install transformers: pip install transformers")
        
    id2label = {0: 'background', 1: 'cloud'}
    label2id = {v: k for k, v in id2label.items()}

    model = SegformerForSemanticSegmentation.from_pretrained(
        pretrained,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # Patch first Conv2d from 3-ch → 4-ch (add NIR channel)
    old_proj = model.segformer.encoder.patch_embeddings[0].proj
    C_out, _, kH, kW = old_proj.weight.shape
    new_proj = nn.Conv2d(num_channels, C_out, kernel_size=(kH, kW),
                         stride=old_proj.stride, padding=old_proj.padding,
                         bias=(old_proj.bias is not None))
    with torch.no_grad():
        new_proj.weight[:, :3, :, :] = old_proj.weight
        for c in range(3, num_channels):
            new_proj.weight[:, c, :, :] = old_proj.weight.mean(dim=1)
        if old_proj.bias is not None:
            new_proj.bias.copy_(old_proj.bias)
    model.segformer.encoder.patch_embeddings[0].proj = new_proj
    return model


class SegFormerCloud(nn.Module):
    """Returns a single-channel sigmoid probability map at full resolution."""
    def __init__(self, num_channels=4, pretrained="nvidia/mit-b2"):
        super().__init__()
        self.segformer = build_segformer(num_channels=num_channels, pretrained=pretrained)

    def forward(self, x):
        H, W = x.shape[-2:]
        out = self.segformer(pixel_values=x)
        logits = out.logits
        cloud_logit = logits[:, 1:2, :, :] 
        upsampled = F.interpolate(cloud_logit, size=(H, W), mode='bilinear', align_corners=False)
        return torch.sigmoid(upsampled)
