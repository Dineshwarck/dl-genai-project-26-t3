import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self,in_channels,out_channels):
        """
        A block consisting of two consecutive Convolutional layers,
        each followed by a BatchNorm and a ReLU activation.
        """
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels,out_channels,kernel_size=3,padding=1,bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels,out_channels,kernel_size=3,padding=1,bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self,x):
        return self.conv(x)
    

class AttentionBlock(nn.Module):
    """
    Additive Attention Gate (Oktay et al., 2018).
    Gates low-level encoder skip features x using coarse-level decoder features g,
    filtering out background surface reflections while preserving genuine defect activations.
    Trained 100% from scratch with no pre-trained weights.
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class ScratchUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=4, dropout_rate=0.3, with_classifier=True, with_attention=False):
        super().__init__()
        self.with_classifier = with_classifier
        self.with_attention = with_attention

        # --- Encoder (Downsampling) ---
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Bottleneck (Deepest Layer) & Regularization ---
        self.bottleneck = DoubleConv(512, 1024)
        self.dropout = nn.Dropout2d(p=dropout_rate) if dropout_rate > 0 else nn.Identity()

        # --- Multi-Scale MaxPool Auxiliary Classification Head ---
        # 1. Enc1 (64ch) & Enc2 (128ch): MaxPool captures peak activations of 1-pixel scratches without dilution!
        # 2. Bottleneck (1024ch): AvgPool captures global texture/area deformation!
        if with_classifier:
            self.max_pool_enc1 = nn.AdaptiveMaxPool2d((1, 1))
            self.max_pool_enc2 = nn.AdaptiveMaxPool2d((1, 1))
            self.avg_pool_b = nn.AdaptiveAvgPool2d((1, 1))
            # 64 + 128 + 1024 = 1216 channels
            self.cls_head = nn.Sequential(
                nn.Linear(1216, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.3),
                nn.Linear(256, out_channels),
            )

        # --- Decoder (Upsampling) ---
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(1024, 512)

        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512, 256)

        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128)

        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        # --- Additive Attention Gates (Optional, Trained 100% from Scratch) ---
        if with_attention:
            self.att4 = AttentionBlock(F_g=512, F_l=512, F_int=256)
            self.att3 = AttentionBlock(F_g=256, F_l=256, F_int=128)
            self.att2 = AttentionBlock(F_g=128, F_l=128, F_int=64)
            self.att1 = AttentionBlock(F_g=64, F_l=64, F_int=32)

        # --- FINAL LAYER ---
        # 1x1 Convolution to map 64 features to out_channels (e.g. 4 defect classes)
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x, return_cls=False):
        # 1. Encoder stages
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)

        e4 = self.enc4(p3)
        p4 = self.pool4(e4)

        # 2. Bottleneck with Dropout
        b = self.bottleneck(p4)
        b = self.dropout(b)

        # 3. Auxiliary Classification Logits (Multi-Scale Fusion)
        cls_logits = None
        if self.with_classifier and (return_cls or self.training):
            feat_e1 = self.max_pool_enc1(e1).flatten(1)
            feat_e2 = self.max_pool_enc2(e2).flatten(1)
            feat_b = self.avg_pool_b(b).flatten(1)
            feat = torch.cat([feat_e1, feat_e2, feat_b], dim=1)
            cls_logits = self.cls_head(feat)

        # 4. Decoder stages with skip connections (gated by Attention if enabled)
        d4 = self.upconv4(b)
        x4 = self.att4(g=d4, x=e4) if self.with_attention else e4
        d4_cat = torch.cat((d4, x4), dim=1)
        d4_out = self.dec4(d4_cat)

        d3 = self.upconv3(d4_out)
        x3 = self.att3(g=d3, x=e3) if self.with_attention else e3
        d3_cat = torch.cat((d3, x3), dim=1)
        d3_out = self.dec3(d3_cat)

        d2 = self.upconv2(d3_out)
        x2 = self.att2(g=d2, x=e2) if self.with_attention else e2
        d2_cat = torch.cat((d2, x2), dim=1)
        d2_out = self.dec2(d2_cat)

        d1 = self.upconv1(d2_out)
        x1 = self.att1(g=d1, x=e1) if self.with_attention else e1
        d1_cat = torch.cat((d1, x1), dim=1)
        d1_out = self.dec1(d1_cat)

        # 5. Final 1x1 convolution
        mask_logits = self.final_conv(d1_out)

        if return_cls or (self.training and cls_logits is not None):
            return mask_logits, cls_logits
        return mask_logits


class scSEBlock(nn.Module):
    """
    Concurrent Spatial and Channel Squeeze & Excitation (scSE) Block.
    (Roy et al., IEEE TMI 2018).
    - cSE: Squeezes spatial context to recalibrate channel-wise feature dependencies (defects vs background).
    - sSE: Squeezes channel context via 1x1 conv to highlight defect spatial regions.
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.cSE = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(channels // reduction, 4), kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels // reduction, 4), channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.sSE = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.cSE(x) + x * self.sSE(x)


class SEResBlock(nn.Module):
    """
    Residual Convolutional Block with scSE attention.
    - Identity shortcut solves gradient decay across deep scratch architectures.
    - Double 3x3 conv with BatchNorm and ReLU.
    - scSE dynamically boosts defect features while suppressing steel surface grain.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels else nn.Identity()

        self.scse = scSEBlock(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv(x)
        out = self.scse(out)
        return self.relu(out + residual)


class ASPPBottleneck(nn.Module):
    """Atrous Spatial Pyramid Pooling (ASPP) Bottleneck with multi-scale dilated convolutions."""
    def __init__(self, in_channels, out_channels, atrous_rates=(6, 12, 18)):
        super().__init__()
        self.b0 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=atrous_rates[0], dilation=atrous_rates[0], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=atrous_rates[1], dilation=atrous_rates[1], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=atrous_rates[2], dilation=atrous_rates[2], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.b4 = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.3)
        )

    def forward(self, x):
        h, w = x.shape[2], x.shape[3]
        out4 = nn.functional.interpolate(self.b4(x), size=(h, w), mode='bilinear', align_corners=True)
        return self.project(torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x), out4], dim=1))


class ResBlockWithscSE(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.scse = scSEBlock(out_channels)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        res = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.scse(out)
        return self.relu(out + res)


class ResAttentionUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=4):
        super().__init__()
        self.enc1 = ResBlockWithscSE(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = ResBlockWithscSE(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = ResBlockWithscSE(128, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = ResBlockWithscSE(256, 512)
        self.pool4 = nn.MaxPool2d(2, 2)

        self.bottleneck = ASPPBottleneck(512, 512)

        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.att4 = AttentionBlock(F_g=256, F_l=512, F_int=256)
        self.dec4 = ResBlockWithscSE(512 + 256, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.att3 = AttentionBlock(F_g=128, F_l=256, F_int=128)
        self.dec3 = ResBlockWithscSE(256 + 128, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.att2 = AttentionBlock(F_g=64, F_l=128, F_int=64)
        self.dec2 = ResBlockWithscSE(128 + 64, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.att1 = AttentionBlock(F_g=32, F_l=64, F_int=32)
        self.dec1 = ResBlockWithscSE(64 + 32, 32)

        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=1)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, out_channels)
        )

    def forward(self, x, return_cls=False):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        b = self.bottleneck(self.pool4(e4))

        d4 = self.up4(b)
        x4 = self.att4(g=d4, x=e4)
        d4 = self.dec4(torch.cat([d4, x4], dim=1))

        d3 = self.up3(d4)
        x3 = self.att3(g=d3, x=e3)
        d3 = self.dec3(torch.cat([d3, x3], dim=1))

        d2 = self.up2(d3)
        x2 = self.att2(g=d2, x=e2)
        d2 = self.dec2(torch.cat([d2, x2], dim=1))

        d1 = self.up1(d2)
        x1 = self.att1(g=d1, x=e1)
        d1 = self.dec1(torch.cat([d1, x1], dim=1))

        mask_logits = self.final_conv(d1)
        if return_cls:
            cls_logits = self.cls_head(b)
            return mask_logits, cls_logits
        return mask_logits

# Dedicated Scratch Classifier
class ChannelSE(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(in_channels, max(in_channels // reduction, 4), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(in_channels // reduction, 4), in_channels, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        return x * self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)


class SpatialSE(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.conv(x))


class Classifier_scSE(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.cse = ChannelSE(in_channels, reduction)
        self.sse = SpatialSE(in_channels)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cse(x) + self.sse(x)


class ClassifierResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.scse = Classifier_scSE(out_channels)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels else nn.Identity()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.scse(out)
        return self.relu(out + res)


class SurfaceDefectClassifier(nn.Module):
    """
    Dedicated 100% Scratch Multi-Label Classifier for Industrial Steel Sheets.
    
    Architectural Highlights:
      1. 5-Stage Residual Backbone with Spatial & Channel Squeeze-and-Excitation (scSE).
      2. Dual Global Pooling: Concatenates AdaptiveAvgPool2d (broad textures) 
         and AdaptiveMaxPool2d (sharp 1-pixel scratch spikes).
      3. Regularized Dense Classification Head with Dropout(0.4) and BatchNorm1d.
      4. Outputs 4 independent logits (Defects A, B, C, D) without softmax constraint
         (allows multi-label co-occurrence).
    """
    def __init__(self, in_channels: int = 3, num_classes: int = 4):
        super().__init__()

        # --- Stage 1 to 5: Feature Extraction ---
        # Input: (B, 3, 128, 800)
        self.stage1 = ClassifierResBlock(in_channels, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.stage2 = ClassifierResBlock(64, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.stage3 = ClassifierResBlock(128, 256)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.stage4 = ClassifierResBlock(256, 384)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.stage5 = ClassifierResBlock(384, 512)
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Dual Global Pooling (Avg + Max) ---
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

        pooled_dim = 512 * 2

        # --- Multi-Label Classification Head ---
        self.classifier = nn.Sequential(
            nn.Linear(pooled_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.stage1(x))
        x = self.pool2(self.stage2(x))
        x = self.pool3(self.stage3(x))
        x = self.pool4(self.stage4(x))
        x = self.pool5(self.stage5(x))

        avg_feat = self.avg_pool(x).flatten(1)
        max_feat = self.max_pool(x).flatten(1)
        combined_feat = torch.cat([avg_feat, max_feat], dim=1)

        logits = self.classifier(combined_feat)
        return logits

# ======================================================================
# MODEL 3: Pretrained ResNet-34 U-Net (Transfer Learning & Fine-Tuning)
# ======================================================================

class ResNetDecoderBlock(nn.Module):
    """
    Symmetrical U-Net Decoder Block for ResNet backbones:
    1. Upsamples coarse latent features by 2x via ConvTranspose2d
    2. Concatenates with fine-grained encoder skip connection
    3. Refines features via Double Conv (two 3x3 convs + BatchNorm + ReLU)

    """
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels // 2 + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Guard against any 1-pixel rounding discrepancy
        if x.size(2) != skip.size(2) or x.size(3) != skip.size(3):
            x = nn.functional.interpolate(x, size=(skip.size(2), skip.size(3)), mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class PretrainedResNet34UNet(nn.Module):
    """
    Pretrained ResNet-34 U-Net for Industrial Steel Surface Defect Segmentation.

    Architectural Specifications:
    - Encoder: ImageNet-pretrained ResNet-34 (Torchvision)
    - Multi-Scale Skips:
        * Skip 0 (Stem Conv): (B, 64, 64, 400) - Fine spatial edges
        * Skip 1 (ResNet Layer 1): (B, 64, 32, 200) - Micro-textures
        * Skip 2 (ResNet Layer 2): (B, 128, 16, 100) - Surface patterns
        * Skip 3 (ResNet Layer 3): (B, 256, 8, 50) - Defect geometries
        * Latent (ResNet Layer 4): (B, 512, 4, 25) - High-level semantics
    - Multi-Task Auxiliary Classification Head:
        * Global Pooling + MLP predicting 4 defect presence logits
    - Symmetrical Decoder:
        * Decodes (4, 25) back to full resolution (128, 800) with 4 defect channels
    - Built-in Progressive Fine-Tuning controls:
        * freeze_encoder() / unfreeze_encoder()
        * get_parameter_groups() for differential learning rates
    """    
    
    def __init__(self, in_channels: int = 3, out_channels: int = 4, pretrained: bool = True, with_classifier: bool = True):
        super().__init__()
        self.with_classifier = with_classifier
        self.with_attention = False

        # 1. Load Pretrained ResNet-34 Backbone ---
        try:
            from torchvision.models import resnet34, ResNet34_Weights
            weights = ResNet34_Weights.DEFAULT if pretrained else None
            base = resnet34(weights=weights)
        except (ImportError, AttributeError):
            import torchvision.models as models
            base = models.resnet34(pretrained=pretrained)
        
        # Encoder Stem: (B, 3, 128, 800) -> (B, 64, 64, 400)
        if in_channels == 3:
            self.conv1 = base.conv1
        else:
            self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool # (B, 64, 64, 400) -> (B, 64, 32, 200)

        # Encoder Residual Stages
        self.layer1 = base.layer1 # Output: (B, 64, 32, 200)
        self.layer2 = base.layer2 # Output: (B, 128, 16, 100)
        self.layer3 = base.layer3 # Output: (B, 256, 8, 50)
        self.layer4 = base.layer4 # Output: (B, 512, 4, 25)

        # --- 2. Multi-Task Auxiliary Classification Head ---
        if with_classifier:
            self.avg_pool = nn.AdaptiveAvgPool2d((1,1))    
            self.cls_head = nn.Sequential(
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.4),
                nn.Linear(256, out_channels)
            )
        
        # --- 3. Symmetrical U-Net Decoder ---
        # Dec 4: (4, 25) -> (8, 50), receives Skip 3 (256 ch)
        self.dec4 = ResNetDecoderBlock(in_channels=512, skip_channels=256, out_channels=256)
        # Dec 3: (8, 50) -> (16, 100), receives Skip 2 (128 ch)
        self.dec3 = ResNetDecoderBlock(in_channels=256, skip_channels=128, out_channels=128)
        # Dec 2: (16, 100) -> (32, 200), receives Skip 1 (64 ch)
        self.dec2 = ResNetDecoderBlock(in_channels=128, skip_channels=64, out_channels=64)
        # Dec 1: (32, 300) -> (64, 400), receives Skip 0 (64 ch)
        self.dec1 = ResNetDecoderBlock(in_channels=64, skip_channels=64, out_channels=64)

        # Final Head: (64, 400) -> (128, 800) -> 4 Defect Classes
        self.final_conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=1)
        )
    
    def forward(self, x:torch.Tensor, return_cls: bool = False):
        # --- Encoder Forward Pass ---
        # Stem
        s0 = self.relu(self.bn1(self.conv1(x))) # Skip 0: (B, 64, 64, 400)
        x_p = self.maxpool(s0) # (B,64,32,200)

        # Stages
        s1 = self.layer1(x_p) # Skip 1: (B, 64, 32, 200)
        s2 = self.layer2(s1) # Skip 2: (B, 128, 16, 100)
        s3 = self.layer3(s2) # Skip 3: (B, 256, 8, 50)
        b = self.layer4(s3) # Latent: (B, 512, 4, 25)

        # Optional Auxiliary Classifier
        cls_logits = None
        if self.with_classifier:
            pooled = self.avg_pool(b).flatten(1)
            cls_logits = self.cls_head(pooled)
            
        # --- Decoder Forward Pass ---
        d4 = self.dec4(b, s3) # -> (B, 256, 8, 50)
        d3 = self.dec3(d4, s2) # -> (B, 128, 16, 100)
        d2 = self.dec2(d3, s1) # -> (B, 64, 32, 200)
        d1 = self.dec1(d2, s0) # -> (B, 64, 64, 400)
        
        mask_logits = self.final_conv(d1) # -> (B, 4, 128, 800)
        
        if return_cls or (self.training and cls_logits is not None):
            return mask_logits, cls_logits
        return mask_logits

    def freeze_encoder(self):
        """
        Freezes pre-trained ResNet-34 encoder weights for Phase 1 warmup

        """
        for name, module in [('conv1', self.conv1), ('bn1', self.bn1), ('layer1', self.layer1), ('layer2', self.layer2), ('layer3', self.layer3), ('layer4', self.layer4)]:
            for param in module.parameters():
                param.requires_grad = False
        
        print("[PretrainedResNet34UNet] Encoder successfully frozen for Phase 1 warmup.")
        
    def unfreeze_encoder(self):
        """
        Unfreezes pre-trained ResNet-34 encoder weights for phase 2 fine-tuning.

        """
        for name, module in [('conv1', self.conv1), ('bn1', self.bn1), ('layer1', self.layer1), ('layer2', self.layer2), ('layer3', self.layer3), ('layer4', self.layer4)]:
            for param in module.parameters():
                param.requires_grad = True
            
        print("[PretrainedResNet34UNet] Encoder successfully unfrozen for Phase 2 fine-tuning.")

    def get_paramter_groups(self, lr_encoder: float = 1e-5, lr_decoder: float = 1e-4, weight_decay: float = 1e-4):
        """
        Constructs parameter groups with discriminative learning rates:
         - Pretrained Encoder: Low LR (1e-5) to prevent catastrophic forgetting
         - Custom Decoder & Heads: Normal LR (1e-4) for rapid task convergence

        """

        encoder_params = (
            list(self.conv1.parameters()) + 
            list(self.bn1.parameters()) + 
            list(self.layer1.parameters()) + 
            list(self.layer2.parameters()) + 
            list(self.layer3.parameters()) + 
            list(self.layer4.parameters())
        )

        decoder_params = (
            list(self.dec4.parameters()) + 
            list(self.dec3.parameters()) + 
            list(self.dec2.parameters()) + 
            list(self.dec1.parameters()) + 
            list(self.final_conv.parameters()) +
            (list(self.cls_head.parameters()) if self.with_classifier else [])
        )

        return [
            {"params": encoder_params, "lr": lr_encoder, "weight_decay": weight_decay},
            {"params": decoder_params, "lr": lr_decoder, "weight_decay": weight_decay}
        ]

    # Alias for compatibility
    def get_parameter_groups(self, lr_encoder: float = 1e-5, lr_decoder: float = 1e-4, weight_decay: float = 1e-4):
        return self.get_paramter_groups(lr_encoder=lr_encoder, lr_decoder=lr_decoder, weight_decay=weight_decay)


# ==============================================================================
# Model Architecture 4: SegNeXt-Steel (MSCAN-UNet from scratch)
# ==============================================================================

class LayerNorm2d(nn.Module):
    """Fused channel-first LayerNorm for 2D spatial feature maps: (B, C, H, W).
    Uses native C++ F.layer_norm for zero-overhead execution and 100% state_dict compatibility."""
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (x.size(-1),), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2).contiguous()


class MultiScaleConvolutionalAttention(nn.Module):
    """Multi-Scale Convolutional Attention (MSCA) module adapted for steel sheets (128x800).
    
    Decomposes large receptive fields into depthwise strip convolutions:
      - Local spatial context: 5x5 DW-Conv
      - Branch 1 (Micro-scale): 1x7 and 7x1 DW-Conv
      - Branch 2 (Meso-scale strip): 1x15 and 15x1 DW-Conv
      - Branch 3 (Anisotropic horizontal run): 1x31 and 7x1 DW-Conv (captures long crazing/tears)
      - Channel mixing: 1x1 Conv
    """
    def __init__(self, channels):
        super().__init__()
        self.conv0 = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels)

        # Scale 1: 7x7 decomposed strip
        self.conv0_1 = nn.Conv2d(channels, channels, kernel_size=(1, 7), padding=(0, 3), groups=channels)
        self.conv0_2 = nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels)

        # Scale 2: 15x15 decomposed strip
        self.conv1_1 = nn.Conv2d(channels, channels, kernel_size=(1, 15), padding=(0, 7), groups=channels)
        self.conv1_2 = nn.Conv2d(channels, channels, kernel_size=(15, 1), padding=(7, 0), groups=channels)

        # Scale 3: Anisotropic 31x7 strip tailored for 128x800 rectangular defects
        self.conv2_1 = nn.Conv2d(channels, channels, kernel_size=(1, 31), padding=(0, 15), groups=channels)
        self.conv2_2 = nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels)

        self.conv3 = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        u = x.clone()
        attn = self.conv0(x)
        attn_0 = self.conv0_2(self.conv0_1(attn))
        attn_1 = self.conv1_2(self.conv1_1(attn))
        attn_2 = self.conv2_2(self.conv2_1(attn))
        attn = attn + attn_0 + attn_1 + attn_2
        attn = self.conv3(attn)
        return u * attn


class MixFFN(nn.Module):
    """Convolutional Feed-Forward Network with 3x3 depthwise convolution."""
    def __init__(self, in_features, hidden_features=None, drop=0.0):
        super().__init__()
        hidden_features = hidden_features or in_features * 4
        self.fc1 = nn.Conv2d(in_features, hidden_features, kernel_size=1)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, padding=1, groups=hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_features, in_features, kernel_size=1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class MSCANBlock(nn.Module):
    """SegNeXt MSCAN Block: Pre-Norm LayerNorm + MSCA + Pre-Norm LayerNorm + MixFFN."""
    def __init__(self, channels, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1 = LayerNorm2d(channels)
        self.attn = MultiScaleConvolutionalAttention(channels)
        self.norm2 = LayerNorm2d(channels)
        self.mlp = MixFFN(channels, hidden_features=int(channels * mlp_ratio), drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class OverlappingPatchEmbed(nn.Module):
    """Overlapping patch embedding for smooth edge preserving downsampling."""
    def __init__(self, in_channels, embed_dim, stride=2):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=3,
            stride=stride,
            padding=1
        )
        self.norm = LayerNorm2d(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x


class SegNeXtUNet(nn.Module):
    """SegNeXt-Steel: SOTA Multi-Scale Convolutional Attention U-Net built from scratch.
    
    Combines:
      - 4-Stage Hierarchical MSCAN Encoder with Anisotropic Multi-Scale Strip Attention
      - Auxiliary Anomaly Classification Head for Stage 1 Consensus Gating
      - Symmetrical Progressive Decoder with scSE Skip Connection Refinement
    """
    def __init__(self, in_channels=3, out_channels=4, embed_dims=[64, 128, 256, 512], depths=[2, 2, 4, 2]):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Dynamic 1ch/3ch grayscale adaptation stem
        self.stem_conv = nn.Conv2d(in_channels, embed_dims[0], kernel_size=3, stride=1, padding=1)
        self.stem_norm = LayerNorm2d(embed_dims[0])

        # Stage 1: (B, 64, 128, 800) -> (B, 64, 64, 400)
        self.down1 = OverlappingPatchEmbed(embed_dims[0], embed_dims[0], stride=2)
        self.stage1 = nn.Sequential(*[MSCANBlock(embed_dims[0]) for _ in range(depths[0])])

        # Stage 2: (B, 64, 64, 400) -> (B, 128, 32, 200)
        self.down2 = OverlappingPatchEmbed(embed_dims[0], embed_dims[1], stride=2)
        self.stage2 = nn.Sequential(*[MSCANBlock(embed_dims[1]) for _ in range(depths[1])])

        # Stage 3: (B, 128, 32, 200) -> (B, 256, 16, 100)
        self.down3 = OverlappingPatchEmbed(embed_dims[1], embed_dims[2], stride=2)
        self.stage3 = nn.Sequential(*[MSCANBlock(embed_dims[2]) for _ in range(depths[2])])

        # Stage 4: (B, 256, 16, 100) -> (B, 512, 8, 50)
        self.down4 = OverlappingPatchEmbed(embed_dims[2], embed_dims[3], stride=2)
        self.stage4 = nn.Sequential(*[MSCANBlock(embed_dims[3]) for _ in range(depths[3])])

        # Auxiliary Classification Head (Stage 4 Bottleneck)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(embed_dims[3], 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, out_channels)
        )

        # Symmetrical Progressive Decoder with scSE Skip Connection Refinement
        # Up 4: (B, 512, 8, 50) -> (B, 256, 16, 100)
        self.up4 = nn.ConvTranspose2d(embed_dims[3], embed_dims[2], kernel_size=2, stride=2)
        self.dec_fuse4 = nn.Sequential(
            nn.Conv2d(embed_dims[2] + embed_dims[2], embed_dims[2], kernel_size=3, padding=1),
            LayerNorm2d(embed_dims[2]),
            nn.GELU(),
            scSEBlock(embed_dims[2])
        )

        # Up 3: (B, 256, 16, 100) -> (B, 128, 32, 200)
        self.up3 = nn.ConvTranspose2d(embed_dims[2], embed_dims[1], kernel_size=2, stride=2)
        self.dec_fuse3 = nn.Sequential(
            nn.Conv2d(embed_dims[1] + embed_dims[1], embed_dims[1], kernel_size=3, padding=1),
            LayerNorm2d(embed_dims[1]),
            nn.GELU(),
            scSEBlock(embed_dims[1])
        )

        # Up 2: (B, 128, 32, 200) -> (B, 64, 64, 400)
        self.up2 = nn.ConvTranspose2d(embed_dims[1], embed_dims[0], kernel_size=2, stride=2)
        self.dec_fuse2 = nn.Sequential(
            nn.Conv2d(embed_dims[0] + embed_dims[0], embed_dims[0], kernel_size=3, padding=1),
            LayerNorm2d(embed_dims[0]),
            nn.GELU(),
            scSEBlock(embed_dims[0])
        )

        # Up 1: (B, 64, 64, 400) -> (B, 64, 128, 800)
        self.up1 = nn.ConvTranspose2d(embed_dims[0], embed_dims[0], kernel_size=2, stride=2)
        self.dec_fuse1 = nn.Sequential(
            nn.Conv2d(embed_dims[0], embed_dims[0], kernel_size=3, padding=1),
            LayerNorm2d(embed_dims[0]),
            nn.GELU(),
            scSEBlock(embed_dims[0])
        )

        # Final 1x1 Projection
        self.final_conv = nn.Conv2d(embed_dims[0], out_channels, kernel_size=1)

    def forward(self, x, return_cls=False):
        # Dynamic 1ch/3ch grayscale input adaptation
        if x.size(1) == 1 and self.in_channels == 3:
            x = x.repeat(1, 3, 1, 1)
        elif x.size(1) == 3 and self.in_channels == 1:
            x = x.mean(dim=1, keepdim=True)

        # Stem & Stage 1: (B, 64, 64, 400)
        stem = self.stem_norm(self.stem_conv(x))
        s1 = self.stage1(self.down1(stem))

        # Stage 2: (B, 128, 32, 200)
        s2 = self.stage2(self.down2(s1))

        # Stage 3: (B, 256, 16, 100)
        s3 = self.stage3(self.down3(s2))

        # Stage 4: (B, 512, 8, 50)
        s4 = self.stage4(self.down4(s3))

        # Optional classification logits from bottleneck
        cls_logits = None
        if return_cls or self.training:
            cls_logits = self.cls_head(s4)

        # Decoder with progressive scSE skip connections
        d4 = self.up4(s4)
        d4 = self.dec_fuse4(torch.cat([d4, s3], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec_fuse3(torch.cat([d3, s2], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec_fuse2(torch.cat([d2, s1], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec_fuse1(d1)

        mask_logits = self.final_conv(d1)

        if return_cls:
            return mask_logits, cls_logits
        return mask_logits
