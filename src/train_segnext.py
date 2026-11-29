import os
import sys
import shutil
import time
import datetime
import gc
import ctypes
import argparse
import contextlib
import numpy as np
import pandas as pd
import cv2
import albumentations as A
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

# Critical for Kaggle/cloud dual-GPU PCIe setups without NVLink:
# PCIe P2P direct memory access causes random mid-epoch DMA deadlocks in virtualized hypervisors.
# Disabling P2P forces NCCL to communicate via shared system memory (SHM), ensuring rock-solid stability.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["NCCL_DEBUG"] = "WARN"

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

# Apply glibc memory optimizations to prevent heap fragmentation
try:
    ctypes.CDLL('libc.so.6').mallopt(ctypes.c_int(-100), ctypes.c_int(0))
    ctypes.CDLL('libc.so.6').mallopt(ctypes.c_int(-101), ctypes.c_int(1))
except Exception:
    pass


class CFG:
    SEED = 42
    DATA_CSV = 'data/train.csv'
    IMAGE_DIR = 'data/train'
    SAMPLE_SUB_CSV = 'data/sample_submission.csv'
    TEST_IMAGE_DIR = 'data/test'
    IMG_HEIGHT = 128
    IMG_WIDTH = 800
    IN_CHANNELS = 3
    NUM_CLASSES = 4
    BATCH_SIZE = 8  # Per GPU batch size (prevents 14.5 GB OOM on Tesla T4)
    ACCUM_STEPS = 2  # Gradient accumulation: 8 per GPU * 2 GPUs * 2 steps = 32 effective global batch
    EPOCHS = 30
    NUM_FOLDS = 5
    LR = 3e-4
    WEIGHT_DECAY = 1e-4
    VAL_SIZE = 0.20
    NUM_WORKERS = 0
    DEFECT_CLASSES = ['defect_a', 'defect_b', 'defect_c', 'defect_d']
    CLASS_THRESHOLDS = {0: 0.32, 1: 0.35, 2: 0.30, 3: 0.30}
    MIN_AREAS = {0: 60, 1: 120, 2: 350, 3: 300}
    MAX_AREAS = {0: 25000, 1: 15000, 2: 35000, 3: 35000}
    CLS_GATES = {0: 0.25, 1: 0.20, 2: 0.35, 3: 0.35}
    WANDB_PROJECT = '24F2004781-t32026'
    WANDB_ENTITY = 'dineshwar-developer-indian-institute-of-technology'
    RESUME_IF_CHECKPOINT_EXISTS = True
    FORCE_RETRAIN = False


def resolve_paths():
    """Directly locate competition dataset in /kaggle/input without candidate guessing."""
    import glob

    # 1. Search directly inside /kaggle/input
    kaggle_csvs = glob.glob('/kaggle/input/**/public/train.csv', recursive=True) or \
                  glob.glob('/kaggle/input/**/train.csv', recursive=True)

    if kaggle_csvs:
        base_dir = os.path.dirname(kaggle_csvs[0])
        CFG.DATA_CSV = os.path.join(base_dir, 'train.csv')
        CFG.IMAGE_DIR = os.path.join(base_dir, 'train')
        CFG.SAMPLE_SUB_CSV = os.path.join(base_dir, 'sample_submission.csv')
        CFG.TEST_IMAGE_DIR = os.path.join(base_dir, 'test')
        print(f"[Kaggle Input] Located competition data directly at: {base_dir}")
    elif os.path.exists('data/train.csv'):
        CFG.DATA_CSV = 'data/train.csv'
        CFG.IMAGE_DIR = 'data/train'
        CFG.SAMPLE_SUB_CSV = 'data/sample_submission.csv'
        CFG.TEST_IMAGE_DIR = 'data/test'
        print(f"[Local Session] Using local workspace paths: {CFG.DATA_CSV}")
    else:
        local_csvs = glob.glob('**/train.csv', recursive=True)
        if local_csvs:
            base_dir = os.path.dirname(local_csvs[0])
            CFG.DATA_CSV = os.path.join(base_dir, 'train.csv')
            CFG.IMAGE_DIR = os.path.join(base_dir, 'train')
            CFG.SAMPLE_SUB_CSV = os.path.join(base_dir, 'sample_submission.csv')
            CFG.TEST_IMAGE_DIR = os.path.join(base_dir, 'test')
            print(f"[Fallback Search] Located data at: {base_dir}")


def rle_to_mask(rle_string, height=128, width=800):
    if not isinstance(rle_string, str) or not rle_string.strip():
        return np.zeros((height, width), dtype=np.uint8)
    runs = np.fromstring(rle_string, dtype=np.int32, sep=' ')
    starts = runs[::2] - 1
    lengths = runs[1::2]
    mask_flat = np.zeros(height * width, dtype=np.uint8)
    for start, length in zip(starts, lengths):
        mask_flat[start:start + length] = 1
    return mask_flat.reshape((height, width), order='F')


class SurfaceDefectDataset(Dataset):
    def __init__(self, df, image_dir, transforms=None):
        self.image_dir = image_dir
        self.transforms = transforms
        if 'defect_type' in df.columns:
            pivoted = df.pivot(index='image_id', columns='defect_type', values='mask_rle').reset_index()
        else:
            pivoted = df.copy().reset_index(drop=True)
        self.image_ids = pivoted['image_id'].astype(str).values
        self.rles = {
            c: np.array([str(x) if (pd.notna(x) and str(x).strip() != '') else '' for x in pivoted[c].values], dtype=object)
            for c in CFG.DEFECT_CLASSES
        }

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_path = os.path.join(self.image_dir, f"{image_id}.jpg" if not image_id.endswith('.jpg') else image_id)
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, _ = image.shape
        mask = np.zeros((h, w, 4), dtype=np.uint8)
        for c, defect in enumerate(CFG.DEFECT_CLASSES):
            rle_str = self.rles[defect][idx]
            if rle_str:
                mask[:, :, c] = rle_to_mask(rle_str, height=h, width=w)
        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        image_np = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32) / 255.0
        mask_np = np.ascontiguousarray(mask.transpose(2, 0, 1), dtype=np.float32)
        return torch.from_numpy(image_np), torch.from_numpy(mask_np)


def get_stratified_folds(df, n_splits=5, random_state=42):
    if 'defect_type' in df.columns:
        pivoted = df.pivot(index='image_id', columns='defect_type', values='mask_rle').reset_index()
    else:
        pivoted = df.copy()

    def get_signature(row):
        return tuple(int(pd.notna(row[c]) and str(row[c]).strip() != '') for c in CFG.DEFECT_CLASSES)

    pivoted['signature'] = pivoted.apply(get_signature, axis=1)
    strat_key = pivoted['signature'].apply(lambda sig: 'empty' if sum(sig) == 0 else f"comb_{''.join(map(str, sig))}")
    counts = strat_key.value_counts()
    rare_classes = counts[counts < n_splits].index
    strat_key_binned = strat_key.apply(lambda k: 'rare_defect' if k in rare_classes else k)

    pivoted['fold'] = -1
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for f_idx, (_, val_idx) in enumerate(skf.split(pivoted, strat_key_binned)):
        pivoted.loc[val_idx, 'fold'] = f_idx
    return pivoted.drop(columns=['signature']).reset_index(drop=True)


def get_defect_aware_weights(df, clean_weight=0.2, a_weight=4.0, b_weight=12.0, c_weight=1.2, d_weight=1.5):
    weights = np.full(len(df), clean_weight, dtype=np.float32)
    for idx in range(len(df)):
        row = df.iloc[idx]
        w = clean_weight
        if pd.notna(row.get('defect_c')) and str(row.get('defect_c')).strip() != '':
            w = max(w, c_weight)
        if pd.notna(row.get('defect_d')) and str(row.get('defect_d')).strip() != '':
            w = max(w, d_weight)
        if pd.notna(row.get('defect_a')) and str(row.get('defect_a')).strip() != '':
            w = max(w, a_weight)
        if pd.notna(row.get('defect_b')) and str(row.get('defect_b')).strip() != '':
            w = max(w, b_weight)
        weights[idx] = w
    return torch.tensor(weights, dtype=torch.float32)


# ==============================================================================
# SegNeXt-Steel: Multi-Scale Convolutional Attention U-Net
# ==============================================================================

class LayerNorm2d(nn.Module):
    """Channel-first LayerNorm for 2D spatial feature maps: (B, C, H, W)."""
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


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


class scSEBlock(nn.Module):
    """Concurrent Spatial and Channel Squeeze-and-Excitation (scSE) block."""
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.cSE = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, max(in_channels // reduction, 4), kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(in_channels // reduction, 4), in_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.sSE = nn.Sequential(
            nn.Conv2d(in_channels, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.cSE(x) + x * self.sSE(x)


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


class ComboLoss(nn.Module):
    """Multi-Objective Hybrid Loss: Focal Loss + Soft Dice Loss with class-level weighting."""
    def __init__(self, alpha=0.25, gamma=2.0, bce_weight=0.5, dice_weight=0.5,
                 channel_weights=(4.0, 12.0, 1.2, 1.5)):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.gamma = gamma
        self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer('channel_weights', torch.tensor(channel_weights, dtype=torch.float32).view(1, -1, 1, 1))

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_loss = (alpha_t * ((1.0 - p_t) ** self.gamma) * bce * self.channel_weights).mean()

        intersection = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice_loss = (1.0 - (2.0 * intersection + 1e-7) / (union + 1e-7)).mean()
        return self.bce_weight * focal_loss + self.dice_weight * dice_loss


def train_ddp():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--n_folds', type=int, default=CFG.NUM_FOLDS)
    parser.add_argument('--epochs', type=int, default=CFG.EPOCHS)
    args, _ = parser.parse_known_args()
    CFG.EPOCHS = args.epochs
    CFG.NUM_FOLDS = args.n_folds

    # 1. Distributed Setup
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank = 0
        world_size = 1
        local_rank = 0

    is_distributed = world_size > 1
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if is_distributed:
        torch.cuda.set_device(local_rank)
        backend = "nccl" if dist.is_nccl_available() else "gloo"
        init_kwargs = {
            "backend": backend,
            "init_method": "env://",
            "rank": rank,
            "world_size": world_size,
            "timeout": datetime.timedelta(minutes=30),
        }
        try:
            if backend == "nccl" and torch.cuda.is_available():
                init_kwargs["device_id"] = torch.device(f"cuda:{local_rank}")
            dist.init_process_group(**init_kwargs)
        except TypeError:
            init_kwargs.pop("device_id", None)
            dist.init_process_group(**init_kwargs)

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        device = torch.device(f"cuda:{local_rank}")

    resolve_paths()

    if rank == 0:
        print("=" * 70)
        print(f"  STARTING 2-GPU DDP TRAINING — SEGNEXT-STEEL FOLD {args.fold + 1}/{args.n_folds} ({CFG.EPOCHS} EPOCHS)")
        print(f"  World Size: {world_size} GPUs | Master Rank: {rank} | Per-GPU Batch: {CFG.BATCH_SIZE} | Accum Steps: {CFG.ACCUM_STEPS}")
        print(f"  Effective Global Batch Size: {CFG.BATCH_SIZE * world_size * CFG.ACCUM_STEPS}")
        print(f"  Architecture: SegNeXtUNet (MSCAN + Anisotropic Strip Attention)")
        print("=" * 70)

    # 2. Dataset & Transforms
    train_tf = A.Compose([
        A.Resize(height=CFG.IMG_HEIGHT, width=CFG.IMG_WIDTH),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.20, contrast_limit=0.20, p=0.4),
    ])
    val_tf = A.Compose([A.Resize(height=CFG.IMG_HEIGHT, width=CFG.IMG_WIDTH)])

    df = pd.read_csv(CFG.DATA_CSV)
    folds_df = get_stratified_folds(df, n_splits=args.n_folds, random_state=CFG.SEED)
    train_df = folds_df[folds_df['fold'] != args.fold].drop(columns=['fold']).reset_index(drop=True)
    val_df = folds_df[folds_df['fold'] == args.fold].drop(columns=['fold']).reset_index(drop=True)

    train_dataset = SurfaceDefectDataset(train_df, image_dir=CFG.IMAGE_DIR, transforms=train_tf)
    val_dataset = SurfaceDefectDataset(val_df, image_dir=CFG.IMAGE_DIR, transforms=val_tf)

    weights_tensor = get_defect_aware_weights(train_df)

    # 3. Model, Loss, Optimizer, DDP Wrapper
    model = SegNeXtUNet(in_channels=3, out_channels=4).to(device)

    if is_distributed:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False
        )

    criterion = ComboLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=CFG.WEIGHT_DECAY)

    samples_per_gpu = len(train_df) // world_size if is_distributed else len(train_df)
    batches_per_epoch = (samples_per_gpu + CFG.BATCH_SIZE - 1) // CFG.BATCH_SIZE
    opt_steps_per_epoch = (batches_per_epoch + CFG.ACCUM_STEPS - 1) // CFG.ACCUM_STEPS
    total_steps = CFG.EPOCHS * opt_steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=CFG.LR, total_steps=total_steps,
        pct_start=0.10, anneal_strategy='cos', div_factor=10.0, final_div_factor=100.0
    )
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    cls_gate_tensor = torch.tensor([CFG.CLS_GATES[c] for c in range(4)], device=device).view(1, 4, 1, 1)
    th_tensor = torch.tensor([CFG.CLASS_THRESHOLDS[c] for c in range(4)], device=device).view(1, 4, 1, 1)

    os.makedirs('models', exist_ok=True)
    best_score = -1.0
    start_epoch = 1
    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'foreground_dice': [], 'false_positive_score': [], 'official_score': []}

    ckpt_path = f'models/best_segnext_fold{args.fold}.pth'
    if rank == 0 and not (os.path.exists(ckpt_path) and os.path.getsize(ckpt_path) > 1000) and wandb is not None:
        try:
            api = wandb.Api()
            art = api.artifact(f"{CFG.WANDB_ENTITY}/{CFG.WANDB_PROJECT}/segnext-fold{args.fold}-best:latest", type='model')
            dl_dir = art.download(root='models')
            dl_file = os.path.join(dl_dir, f'best_segnext_fold{args.fold}.pth')
            if os.path.exists(dl_file) and dl_file != ckpt_path:
                shutil.copyfile(dl_file, ckpt_path)
            print(f"  >> [W&B] Downloaded existing Fold {args.fold} checkpoint from W&B artifact.")
        except Exception:
            pass

    if is_distributed:
        dist.barrier()

    if getattr(CFG, 'FORCE_RETRAIN', False):
        start_epoch = 1
        best_score = -1.0
        if rank == 0:
            print(f"  >> [Rank 0] CFG.FORCE_RETRAIN is True: Training fresh SegNeXtUNet for all {CFG.EPOCHS} epochs from scratch.")
    elif CFG.RESUME_IF_CHECKPOINT_EXISTS and os.path.exists(ckpt_path) and os.path.getsize(ckpt_path) > 1000:
        if rank == 0:
            print(f"  >> [Rank 0] Resuming weights from existing checkpoint: {ckpt_path}")
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            state_dict = ckpt['state_dict'] if (isinstance(ckpt, dict) and 'state_dict' in ckpt) else ckpt
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            target_model = model.module if hasattr(model, 'module') else model
            target_model.load_state_dict(state_dict, strict=False)
            if isinstance(ckpt, dict):
                if 'epoch' in ckpt:
                    start_epoch = int(ckpt['epoch']) + 1
                if 'official_score' in ckpt:
                    best_score = float(ckpt['official_score'])
                if 'history' in ckpt and isinstance(ckpt['history'], dict):
                    for k in history:
                        if k in ckpt['history']:
                            history[k] = list(ckpt['history'][k])
            if rank == 0:
                print(f"  >> Resumed weights successfully! Starting from Epoch {start_epoch:02d} (Best Score: {best_score:.4f})")

            # Fast-forward OneCycleLR scheduler
            if start_epoch > 1 and start_epoch <= CFG.EPOCHS:
                steps_to_skip = (start_epoch - 1) * opt_steps_per_epoch
                for _ in range(steps_to_skip):
                    try:
                        scheduler.step()
                    except Exception:
                        break
                if rank == 0:
                    print(f"  >> Fast-forwarded OneCycleLR by {steps_to_skip} steps (Current LR: {optimizer.param_groups[0]['lr']:.2e})")
        except Exception as e:
            if rank == 0:
                print(f"  >> Notice: Could not resume from checkpoint ({e}). Starting fresh.")

    # Early exit if fold is already completed
    if start_epoch > CFG.EPOCHS:
        if rank == 0:
            print(f"  >> [Rank 0] Fold {args.fold} has already completed all {CFG.EPOCHS} epochs (Best Score: {best_score:.4f}). Skipping.")
        if is_distributed:
            dist.destroy_process_group()
        return

    # Only Rank 0 initializes W&B
    run = None
    if rank == 0 and wandb is not None:
        try:
            run = wandb.init(
                project=CFG.WANDB_PROJECT,
                entity=CFG.WANDB_ENTITY,
                name=f"surfaceguard-segnext-fold{args.fold}-{int(time.time())}",
                config={
                    'fold': args.fold,
                    'n_folds': args.n_folds,
                    'epochs': CFG.EPOCHS,
                    'batch_size_per_gpu': CFG.BATCH_SIZE,
                    'accum_steps': CFG.ACCUM_STEPS,
                    'world_size': world_size,
                    'effective_batch_size': CFG.BATCH_SIZE * world_size * CFG.ACCUM_STEPS,
                    'lr': CFG.LR,
                    'architecture': 'SegNeXtUNet'
                }
            )
            print("  >> [Rank 0] W&B run initialized successfully.")
        except Exception as e:
            print(f"  >> [Rank 0] W&B initialization notice: {e}")

    # Validation DataLoader
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if is_distributed else None
    val_loader = DataLoader(val_dataset, batch_size=CFG.BATCH_SIZE, sampler=val_sampler, shuffle=(val_sampler is None), num_workers=0, pin_memory=False)

    run_start = time.time()

    for epoch in range(start_epoch, CFG.EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0

        g = torch.Generator()
        g.manual_seed(CFG.SEED + rank + epoch * 100)
        samples_per_gpu = len(train_df) // world_size
        sampled_indices = torch.multinomial(weights_tensor, num_samples=samples_per_gpu, replacement=True, generator=g)
        train_sampler = torch.utils.data.SubsetRandomSampler(sampled_indices)
        train_loader = DataLoader(train_dataset, batch_size=CFG.BATCH_SIZE, sampler=train_sampler, num_workers=0, pin_memory=False)

        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{CFG.EPOCHS:02d} [Rank {rank} Train]", disable=(rank != 0), mininterval=15.0)
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, (images, masks) in enumerate(train_pbar):
            images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            
            is_accum_step = ((batch_idx + 1) % CFG.ACCUM_STEPS == 0) or ((batch_idx + 1) == len(train_loader))
            sync_context = contextlib.nullcontext() if (is_accum_step or not is_distributed) else model.no_sync()

            with sync_context:
                with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                    mask_logits, cls_logits = model(images, return_cls=True)
                    mask_loss = criterion(mask_logits, masks)
                    cls_targets = (masks.flatten(2).sum(dim=2) > 0).float()
                    cls_loss = F.binary_cross_entropy_with_logits(cls_logits, cls_targets)
                    loss_raw = mask_loss + 0.3 * cls_loss
                    loss_scaled = loss_raw / CFG.ACCUM_STEPS

                scaler.scale(loss_scaled).backward()

            train_loss += loss_raw.item()

            if is_accum_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                try:
                    scheduler.step()
                except Exception:
                    pass

            current_lr = optimizer.param_groups[0]['lr']
            if rank == 0:
                train_pbar.set_postfix({'loss': f"{loss_raw.item():.4f}", 'lr': f"{current_lr:.2e}"})
                loss_val = loss_raw.item()
                if (batch_idx + 1) % 25 == 0 or (batch_idx + 1) == len(train_loader):
                    if run is not None:
                        global_step = (epoch - 1) * len(train_loader) + (batch_idx + 1)
                        run.log({
                            'segnext/batch_loss': loss_val,
                            'segnext/learning_rate': current_lr,
                            'segnext/step': global_step
                        }, commit=False)

            del images, masks, mask_logits, cls_logits, mask_loss, cls_targets, cls_loss, loss_raw, loss_scaled

        avg_train_loss = train_loss / len(train_loader)

        # Validation Phase
        model.eval()
        val_loss = 0.0
        dice_sum = 0.0
        n_pos = 0.0
        fp_sum = 0.0
        empty_correct = 0.0
        n_neg = 0.0

        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                for images, masks in val_loader:
                    images, masks = images.to(device), masks.to(device)
                    mask_logits, cls_logits = model(images, return_cls=True)
                    v_loss = criterion(mask_logits, masks)
                    cls_targets = (masks.flatten(2).sum(dim=2) > 0).float()
                    cls_loss_v = F.binary_cross_entropy_with_logits(cls_logits, cls_targets)
                    val_loss += (v_loss + 0.3 * cls_loss_v).item()

                    mask_probs = torch.sigmoid(mask_logits)
                    cls_probs = torch.sigmoid(cls_logits).unsqueeze(-1).unsqueeze(-1)
                    ratio = torch.clamp(cls_probs / (cls_gate_tensor + 1e-7), max=1.0)
                    gated = mask_probs * (ratio ** 2)
                    preds_bin = (gated > th_tensor).float()

                    pf = preds_bin.flatten(2)
                    mf = masks.flatten(2)
                    inter = (pf * mf).sum(dim=2)
                    pred_s = pf.sum(dim=2)
                    gt_s = mf.sum(dim=2)

                    pos_m = gt_s > 0
                    neg_m = ~pos_m

                    if pos_m.any():
                        b_dice = (2.0 * inter[pos_m]) / (pred_s[pos_m] + gt_s[pos_m] + 1e-7)
                        dice_sum += b_dice.sum().item()
                        n_pos += pos_m.sum().item()

                    if neg_m.any():
                        b_fp = pred_s[neg_m] / (128.0 * 800.0)
                        fp_sum += b_fp.sum().item()
                        empty_correct += (pred_s[neg_m] == 0).sum().item()
                        n_neg += neg_m.sum().item()

                    del images, masks, mask_logits, cls_logits, v_loss, cls_targets, cls_loss_v
                    del mask_probs, cls_probs, ratio, gated, preds_bin, pf, mf, inter, pred_s, gt_s, pos_m, neg_m

        metrics_tensor = torch.tensor(
            [val_loss, dice_sum, n_pos, fp_sum, empty_correct, n_neg, len(val_loader)],
            device=device, dtype=torch.float64
        )
        if is_distributed:
            dist.all_reduce(metrics_tensor, op=dist.ReduceOp.SUM)

        avg_val_loss = metrics_tensor[0].item() / metrics_tensor[6].item() if metrics_tensor[6].item() > 0 else 0.0
        fg_dice = (metrics_tensor[1].item() / metrics_tensor[2].item()) if metrics_tensor[2].item() > 0 else 0.0
        fp_score = 1.0 - (metrics_tensor[3].item() / metrics_tensor[5].item()) if metrics_tensor[5].item() > 0 else 1.0
        empty_acc = (metrics_tensor[4].item() / metrics_tensor[5].item()) if metrics_tensor[5].item() > 0 else 1.0
        official = 0.70 * fg_dice + 0.20 * fp_score + 0.10 * empty_acc

        epoch_duration = time.time() - epoch_start
        elapsed_min = (time.time() - run_start) / 60.0
        avg_epoch_sec = (time.time() - run_start) / (epoch - start_epoch + 1)
        eta_min = ((CFG.EPOCHS - epoch) * avg_epoch_sec) / 60.0

        if rank == 0:
            history['epoch'].append(epoch)
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['foreground_dice'].append(fg_dice)
            history['false_positive_score'].append(fp_score)
            history['official_score'].append(official)

            print(f"Epoch {epoch:02d}/{CFG.EPOCHS:02d} | Time: {epoch_duration:.1f}s (Elapsed: {elapsed_min:.1f}m | ETA: {eta_min:.1f}m) | "
                  f"Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} | "
                  f"Dice: {fg_dice:.4f} | FP: {fp_score:.4f} | Score: {official:.4f}", flush=True)

            if run is not None:
                run.log({
                    'segnext/epoch': epoch,
                    'segnext/train_loss': avg_train_loss,
                    'segnext/val_loss': avg_val_loss,
                    'segnext/foreground_dice': fg_dice,
                    'segnext/false_positive_score': fp_score,
                    'segnext/official_score': official,
                    'segnext/epoch_duration_sec': epoch_duration,
                    'segnext/elapsed_minutes': elapsed_min,
                    'segnext/eta_minutes': eta_min,
                })

            if official > best_score:
                best_score = official
                raw_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
                save_payload = {
                    'state_dict': raw_dict,
                    'epoch': epoch,
                    'official_score': float(best_score),
                    'history': history,
                    'metrics': {
                        'foreground_dice': fg_dice,
                        'false_positive_score': fp_score,
                        'official_score': official,
                    }
                }
                torch.save(save_payload, ckpt_path)
                del raw_dict, save_payload
                print(f"  >> [Rank 0] Saved new best Fold {args.fold} SegNeXt model! Score: {best_score:.4f}", flush=True)

                if run is not None:
                    try:
                        artifact = wandb.Artifact(
                            name=f'segnext-fold{args.fold}-best',
                            type='model',
                            description=f'Best SegNeXtUNet Fold {args.fold} checkpoint at Epoch {epoch:02d} (Score: {best_score:.4f})',
                            metadata={'fold': args.fold, 'n_folds': args.n_folds, 'official_score': float(best_score), 'epoch': epoch, 'epochs': CFG.EPOCHS}
                        )
                        artifact.add_file(ckpt_path)
                        run.log_artifact(artifact)
                        print(f"  >> [Rank 0 Artifact] Uploaded 'segnext-fold{args.fold}-best' to W&B (Epoch {epoch:02d}, Score: {best_score:.4f})")
                    except Exception as e:
                        print(f"  >> [Rank 0 Artifact] Upload notice: {e}")

        # Synchronize both ranks before next epoch
        if is_distributed:
            dist.barrier()

        del train_pbar, train_loader, train_sampler
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        try:
            ctypes.CDLL('libc.so.6').malloc_trim(0)
        except Exception:
            pass

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    if is_distributed:
        dist.destroy_process_group()

    if rank == 0:
        if run is not None:
            try:
                run.finish()
            except Exception as e:
                print(f"[Rank 0] W&B finish warning: {e}")
        print(f"\n[Rank 0] SegNeXt Training complete. Best official score: {best_score:.4f}")
        sys.stdout.flush()


if __name__ == '__main__':
    train_ddp()
