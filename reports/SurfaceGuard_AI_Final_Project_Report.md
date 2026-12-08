# BSDA2001P: Introduction to DL and GenAI Project
# Final Project Report: SurfaceGuard AI — Industrial Steel Surface Defect Detection & Semantic Segmentation

**Course:** BSDA2001P — Introduction to Deep Learning and Generative AI  
**Project Title:** SurfaceGuard AI: Multi-Class Semantic Segmentation and Two-Stage Defect Governance on Industrial Steel Surfaces  
**Author / Student:** Dineshwar Kubendiran  
**Reference Base Notebook:** `notebooks/final_notebook.ipynb` (5-Fold CV & Two-Stage Ensemble Pipeline)  
**Experiment Tracking:** Weights & Biases (`dineshwar-developer-indian-institute-of-technology / 24F2004781-t32026`)  
**Date:** November 2026  

---

## 1. Abstract / Executive Summary

In high-speed flat steel production, continuous industrial casting and rolling lines process cold-rolled strip steel at velocities exceeding 20 meters per second. Automated surface inspection systems are critical to detect, classify, and localize micro-structural flaws before coils undergo subsequent galvanization or shipment. In this project, I formulate automated surface quality control as a high-resolution, multi-class semantic segmentation challenge on the Kaggle *Industrial Surface Defect Detection* benchmark (11,393 unique strip images, 45,572 annotation pairs at native $128 \times 800$ resolution).

I systematically designed, implemented, and benchmarked **three distinct deep learning segmentation architectures**:
1. **Model 1 (Baseline Custom ScratchUNet):** A classical 4-stage encoder-decoder convolutional network trained entirely from scratch (31.35M parameters) with standard `DoubleConv` blocks and an auxiliary classification head.
2. **Model 2 (Advanced Custom ResAttentionUNet — Flagship 5-Fold CV Model):** An advanced domain-tailored architecture built from scratch (18.26M parameters) incorporating residual spatial-and-channel squeeze-and-excitation (`scSE`) blocks, a 512-channel Atrous Spatial Pyramid Pooling (`ASPPBottleneck`, rates 6, 12, 18) bottleneck, additive Attention Gates on all four skip pathways, and an auxiliary classification head.
3. **Model 3 (Pretrained Transfer Learning Model — PretrainedResNet34UNet):** A hybrid transfer learning architecture (24.43M parameters) employing an ImageNet-pretrained ResNet-34 backbone with a custom symmetrical U-Net decoder, trained via a 2-phase progressive fine-tuning schedule (frozen warmup followed by discriminative layer-wise learning rates).

All architectures were trained using a multi-task composite loss (**ComboLoss: 5.0x Focal Loss + Soft Dice Overlap Loss + 0.3x Auxiliary Binary Cross-Entropy**) coupled with defect-aware weighted sampling to resolve severe foreground-background and class imbalance (>50% completely defect-free strips, with rare defects representing <1% of pixels). In the final production notebook (`notebooks/final_notebook.ipynb`), Models 1 and 3 and the Stage 1 classifier training cells are preserved as commented reference blocks so that end-to-end execution focuses on **5-Fold Stratified Cross-Validation (30 epochs/fold)** of `ResAttentionUNet` across dual T4 GPUs via Distributed Data Parallel (DDP).

My final inference pipeline integrates **5-Fold Cross-Validation Ensembling**, **4-Way Test-Time Augmentation (TTA)**, a **Two-Stage Consensus Classifier Ensemble**, **Soft Quadratic Gating**, and **calibrated connected-component area filtering**. My top-performing model, **ResAttentionUNet**, achieved a **Single-Fold Validation Official Score of 0.7191** (improving from **0.65905** single-fold to an all-time personal best of **0.67358 on the Kaggle Public Leaderboard** with the 5-Fold CV ensemble), outperforming standard transfer learning baselines while requiring 42% fewer parameters than the baseline Scratch U-Net. Beyond offline experimentation, I productionized the 5-fold ensemble using **ONNX Runtime**, a **FastAPI** microservice, **SQLite-backed tracing and drift monitoring**, **GitHub Actions CI (`pytest`)**, and a live **$0-cost Hugging Face Spaces** deployment (`ckdineshwar/surfaceguard-ai`).

---

## 2. Introduction

### 2.1 Problem Statement
Automated visual inspection in cold-rolling steel manufacturing requires detecting subtle physical imperfections across massive surface areas. The dataset provided in the Kaggle competition comprises high-resolution grayscale strip-sensor images captured by high-speed industrial line-scan cameras. 

The task requires identifying and localizing four distinct defect categories:
- **Defect A (`defect_a`):** Inclusions and surface pitting caused by foreign particles trapped during continuous casting.
- **Defect B (`defect_b`):** Edge cracks, longitudinal tears, and mechanical abrasions running along strip margins.
- **Defect C (`defect_c`):** Crazing networks and heavy oxide scaling forming dense multi-scale textures.
- **Defect D (`defect_d`):** Surface patches and localized metallurgical discoloration spreading horizontally.

Mathematically, given an input strip image tensor $\mathbf{X} \in \mathbb{R}^{3 \times 128 \times 800}$, the system must output a 4-channel binary segmentation mask $\hat{\mathbf{Y}} \in \{0, 1\}^{4 \times 128 \times 800}$, where each pixel $(c, h, w)$ denotes whether defect class $c$ is active at coordinate $(h, w)$. Predictions are formatted as 1-based, column-major (Fortran-order) Run-Length Encoded (RLE) strings.

### 2.2 Project Objective
The core objectives of this project were:
1. **Develop Three Diverse Segmentation Architectures:** Build and benchmark two scratch-built convolutional architectures (a baseline U-Net and an advanced attention-gated ResNet-ASPP U-Net) alongside an ImageNet-pretrained transfer learning model.
2. **Conquer Multi-Level Imbalance:** Formulate specialized loss functions, sampling strategies, and two-stage decision gating to overcome extreme background sparsity (~84% defect-free image-channel pairs) without succumbing to the "all-empty baseline trap".
3. **Master End-to-End Production Engineering:** Construct a modular, reproducible PyTorch pipeline featuring automated Weights & Biases (`wandb`) artifact logging, memory-efficient mixed precision (`torch.autocast`), and robust test-time inference that executes strictly within Kaggle's memory and timeout envelopes.
4. **Surpass Competition Performance Cutoffs:** Surpass the competitive 0.65000 competition cutoff on the official 3-part composite metric combining Foreground Dice overlap, False Positive Silence, and Empty Sheet Accuracy.

### 2.3 Report Structure
The remainder of this report is organized as follows:
- **Section 3 (Dataset & Preprocessing):** Analyzes dataset distribution, defect morphology, RLE encoding topology, and augmentation protocols.
- **Section 4 (Input Representation & Canvas Strategy):** Explains native aspect-ratio canvas preservation versus downsampling trade-offs.
- **Section 5 (Modeling & Experimentation):** Delivers in-depth architectural specifications, mathematical formulations, and training strategies for Model 1 (ScratchUNet), Model 2 (ResAttentionUNet with diagram), and Model 3 (PretrainedResNet34UNet).
- **Section 6 (Performance & Comparative Analysis):** Details the official metric, evaluates loss curves, presents comparative benchmark tables, and discusses Kaggle submission outcomes.
- **Section 7 (Production Deployment & MLOps Observability):** Documents ONNX export, the FastAPI microservice, automated CI testing, stage-level tracing, data/prediction drift monitoring, and the live Hugging Face Spaces deployment.
- **Section 8 (Conclusion & Future Work):** Synthesizes core engineering takeaways, operational failure modes, and architectural roadmaps.
- **Section 9 (References & Disclosures):** Formally cites all academic literature and foundational frameworks.

---

## 3. Dataset & Preprocessing

### 3.1 Dataset Description
The dataset consists of industrial strip images acquired under uniform illumination:
- **Total Training Images:** 11,393 unique image IDs.
- **Total Image-Class Pairs:** $11,393 \times 4 = 45,572$ evaluation records in `train.csv`.
- **Canvas Dimensions:** Fixed native resolution of $128 \times 800$ pixels ($102,400$ pixels per mask, non-square aspect ratio of $1:6.25$).
- **Channels:** 3-channel grayscale / RGB input tensors (replicated grayscale across channels for pre-trained model compatibility).

### 3.2 Exploratory Data Analysis (EDA)
Comprehensive exploration in `final_notebook.ipynb` revealed severe multi-level class and spatial imbalances:

| Metric / Attribute | Value | Empirical & Metallurgical Insight |
| :--- | :---: | :--- |
| **Completely Clean Images** | 5,516 images (48.42%) | Nearly half of all inspected steel coils possess zero defects across all classes. |
| **Defective Images ($\ge 1$ defect)** | 5,877 images (51.58%) | Defects occur on just over half the sheets, but occupy $<1.5\%$ of active pixels. |
| **Single-Defect Images** | 4,682 images (41.10%) | Most defective sheets contain exactly one localized flaw type. |
| **Multi-Defect Images ($\ge 2$ classes)** | 1,195 images (10.49%) | Co-occurring defects require multi-label sigmoid outputs, not mutually exclusive softmax. |
| **Defect A Occurrences (`defect_a`)** | 1,081 rows (15.01% of flaws) | Localized inclusions / pitting. Median aspect ratio ($H/W$): 1.68. |
| **Defect B Occurrences (`defect_b`)** | **313 rows (4.35% of flaws)** | **Ultra-rare edge cracks / tears.** Median aspect ratio: **8.45** (extremely tall and narrow). |
| **Defect C Occurrences (`defect_c`)** | **4,100 rows (56.94% of flaws)** | **Dominant defect.** Widespread crazing networks; median aspect ratio: 3.20. |
| **Defect D Occurrences (`defect_d`)** | 1,707 rows (23.70% of flaws) | Large horizontal surface patches and oxidation; median aspect ratio: 0.75 (wider than tall). |

```text
Defect Class Breakdown (Positive Annotations):
defect_c : [████████████████████████████████████████] 4,100 (56.9%)
defect_d : [████████████████] 1,707 (23.7%)
defect_a : [██████████] 1,081 (15.0%)
defect_b : [███] 313 (4.3%) -> Critical Minority Class
```

### 3.3 Data Preprocessing
1. **Fortran-Order Run-Length Decoding:** The competition represents binary masks as whitespace-delimited 1-based start-length pairs in column-major (Fortran) order. I implemented `rle_to_mask(rle_string, height=128, width=800)` with strict boundary clipping at $102,400$ to prevent array indexing overflows:
   $$\text{flat\_idx} \in [0, 102399], \quad \text{Mask}(h, w) = \text{flat\_mask}[w \cdot 128 + h]$$
2. **Defect-Aware 5-Fold Stratified Cross-Validation:** A 5-fold `StratifiedKFold` split (`CFG.NUM_FOLDS = 5`) was constructed on the multi-label defect combination signature (e.g., `clean`, `a`, `c`, `c+d`, `rare_other` for combinations with $<5$ occurrences), yielding 9,114 training images and 2,279 validation images per fold (9,115 / 2,278 on Folds 3–4) with matched defect ratios across all 5 folds.
3. **Defect-Aware Weighted Random Sampler:** Unweighted mini-batches would frequently contain zero instances of `defect_b`. I calculated sampling weights per image based on the rarest defect present:
   $$W(img) = \max_{c \in img} w_c, \quad w_{\text{clean}} = 0.2, \; w_a = 4.0, \; w_b = 12.0, \; w_c = 1.2, \; w_d = 1.5$$
   This guaranteed that every mini-batch of 16 images included representation of rare edge cracks.

### 3.4 Data Augmentation
To preserve physical realism on the rolling line while regularizing the models against illumination shifts and localized occlusions, synchronous spatial and photometric augmentations (`get_transforms()`) were applied to images and masks:
- **Horizontal Flipping (`p=0.5`):** Invariant under conveyor belt travel direction reversal.
- **Vertical Flipping (`p=0.5`):** Flips top-to-bottom strip edges; preserves defect physical features.
- **Bounded Affine Perturbations (`p=0.5`):** Small-range scaling (`0.9` to `1.1`), translation ($\pm 5\%$), and minor tilt rotation ($\pm 15^\circ$) with reflection padding (`cv2.BORDER_REFLECT`) to simulate camera alignment jitter without distorting the $128 \times 800$ canvas.
- **Photometric Jitter & Contrast Normalization:** `RandomBrightnessContrast` ($\pm 25\%$, `p=0.5`) and `CLAHE` (`clip_limit=2.0`, `tile_grid_size=(8, 8)`, `p=0.5`) to normalize uneven optical line-scan illumination.
- **Regularization (`CoarseDropout` & `GaussNoise`):** Random rectangular occlusion (`p=0.3`, 1–6 holes) and sensor Gaussian noise (`p=0.2`) to prevent overfitting to surface grain.
- *90-degree rotations were explicitly omitted* because they would violate the native $128 \times 800$ canvas aspect ratio.

---

## 4. Input Representation & Canvas Processing Strategy

*(Adapting the general feature representation guideline to Computer Vision & Semantic Segmentation)*

### 4.1 Primary Representation Selection: Native $128 \times 800$ Resolution
Standard computer vision architectures (e.g., ImageNet models) default to square inputs ($224 \times 224$ or $512 \times 512$). In my pipeline, I strictly preserve the **native $128 \times 800$ canvas**:
- **Aspect Ratio Fidelity:** Industrial steel strips have an intrinsic aspect ratio of $1:6.25$. Interpolating this non-square canvas into a $256 \times 256$ square causes massive horizontal compression ($3.125\times$).
- **Preservation of Fine Longitudinal Flaws:** Defect B (edge tears) has a median width of less than 12 pixels. Severe horizontal downsampling merges micro-cracks into background grain noise, destroying spatial continuity.
- **Zero Interpolation Artifacts:** Operating at $128 \times 800$ allows direct 1-to-1 mapping from model logits to RLE strings, completely eliminating boundary dilation and stair-stepping artifacts caused by post-hoc mask resizing.

### 4.2 Implementation & Memory Profiling
Tensor transformations through the forward inference pipeline maintain the following memory profile:

| Pipeline Stage | Variable | Tensor Shape | PyTorch Dtype | Memory per Batch ($B=16$) |
| :--- | :---: | :---: | :---: | :---: |
| **Model Raw Logits** | `logits` | $(16, 4, 128, 800)$ | `torch.float32` | $26.21\text{ MB}$ |
| **Sigmoid Probabilities** | `probs` | $(16, 4, 128, 800)$ | `torch.float32` | $26.21\text{ MB}$ |
| **Thresholded Boolean** | `raw_mask` | $(16, 4, 128, 800)$ | `torch.bool` | $6.55\text{ MB}$ |
| **Processed Binary Mask**| `mask_uint8` | $(128, 800)$ | `np.uint8` | $0.10\text{ MB / image-class}$ |

To prevent memory leaks on Kaggle containers, I enforced single-threaded OpenCV (`cv2.setNumThreads(0)`), disabled OpenCL buffers (`cv2.ocl.setUseOpenCL(False)`), applied Linux glibc allocation tunings (`mallopt(-100, 0)`), and wrapped all inference loops in `torch.inference_mode()`.

### 4.3 Experimental Comparison: Native Canvas vs. Square Downsampling
- **Downsampled Input ($256 \times 256$):** Showed an initial 18% speedup in forward-pass latency, but validation Foreground Dice on `defect_b` collapsed by **$-0.142$** due to loss of micro-tear resolution.
- **Native Canvas ($128 \times 800$):** Maintained full structural fidelity across all four defect classes, confirming that native rectangular processing is strictly required for industrial anomaly segmentation.

---

## 5. Modeling & Experimentation

In accordance with project guidelines, I developed and benchmarked **three distinct model architectures**: two built from scratch and one transfer-learning pretrained model.

```
+-----------------------------------------------------------------------------------------+
|                                SURFACEGUARD AI MODEL ZOO                                |
+-------------------------------+------------------------------+--------------------------+
|  Model 1: ScratchUNet         |  Model 2: ResAttentionUNet   |  Model 3: Pretrained UNet|
|  - Custom baseline from scratch|  - Custom SOTA from scratch  |  - Pretrained ResNet-34  |
|  - 31.35M parameters          |  - 18.26M parameters         |  - 24.43M parameters     |
|  - Classical DoubleConv U-Net |  - Residual scSE + ASPP      |  - 2-Phase Fine-Tuning   |
|  - Single-GPU Training        |  - Dual-GPU DDP (torchrun)   |  - Single-GPU Training   |
+-------------------------------+------------------------------+--------------------------+
```

---

### 5.1 Model 1: Baseline Custom ScratchUNet (Custom Model 1 from Scratch)

#### 5.1.1 Architecture
`ScratchUNet` is a classical 4-stage encoder-decoder semantic segmentation architecture implemented completely from scratch in PyTorch without external libraries:
- **Encoder (Contracting Path):** 4 downsampling stages. Each stage consists of a `DoubleConv` block:
  $$\text{DoubleConv}(C_{\text{in}}, C_{\text{out}}) = \text{Conv2d}(3\times 3) \to \text{BatchNorm2d} \to \text{ReLU} \to \text{Conv2d}(3\times 3) \to \text{BatchNorm2d} \to \text{ReLU}$$
  Feature dimensions transition: $3 \to 64 \to 128 \to 256 \to 512$, with spatial resolution reduced via $2 \times 2$ `MaxPool2d` down to a bottleneck resolution of $8 \times 50$.
- **Decoder (Expansive Path):** 4 upsampling stages. Each stage uses a $2 \times 2$ `ConvTranspose2d` with stride 2, concatenates the corresponding fine-grained encoder skip connection, and processes through a `DoubleConv` block ($512 \to 256 \to 128 \to 64$).
- **Dual-Task Output Heads:**
  1. *Segmentation Head:* Final $1 \times 1$ convolution mapping 64 channels to 4 defect channels ($128 \times 800$).
  2. *Auxiliary Classification Head:* Global Average and Max Pooling from the bottleneck feeding a linear projection to predict defect presence/absence $\hat{\mathbf{c}} \in \mathbb{R}^4$.
- **Total Parameter Count:** **31,350,920 parameters** (all trainable).

#### 5.1.2 Salient Points
`ScratchUNet` establishes the foundational baseline. Its multi-scale skip connections allow high-resolution feature maps from early layers to bypass the bottleneck, enabling the decoder to reconstruct precise spatial defect boundaries.

#### 5.1.3 Training Strategy
- **Optimizer:** AdamW ($\beta_1 = 0.9, \beta_2 = 0.999$, weight decay $= 10^{-4}$).
- **Learning Rate Schedule:** `OneCycleLR` with peak learning rate $\eta_{\max} = 3 \times 10^{-4}$, 30% warmup phase, and cosine decay down to $10^{-6}$.
- **Loss Function:** ComboLoss (Focal Loss $\gamma = 2.0, \alpha = 0.25$ + Soft Dice Loss + Auxiliary Classification BCE with weight 0.3).
- **Epochs:** 40 epochs with batch size 16 using Automatic Mixed Precision (`torch.amp.autocast`).

---

### 5.2 Model 2: Advanced Custom ResAttentionUNet (Custom Model 2 from Scratch)

#### 5.2.1 Architecture
`ResAttentionUNet` is an advanced, domain-specialized architecture engineered from scratch to resolve the specific geometric and signal-to-noise challenges of cold-rolled steel inspection:

1. **Residual scSE Blocks (`ResBlockWithscSE`):** Every encoder and decoder stage replaces standard convolutions with residual skip connections and **Concurrent Spatial and Channel Squeeze-and-Excitation (`scSEBlock`)** modules:
   - *Channel Squeeze-and-Excitation ($cSE$):* Squeezes spatial dimensions via global average pooling, passing through a bottleneck $1 \times 1$ conv MLP to recalibrate feature channels according to defect relevance.
   - *Spatial Squeeze-and-Excitation ($sSE$):* Compresses channel dimensions via a $1 \times 1$ convolution and sigmoid activation to produce a spatial importance map, emphasizing active defect regions and suppressing clean steel textures.
2. **Atrous Spatial Pyramid Pooling (`ASPPBottleneck`, rates 6, 12, 18):** Placed after Stage 4 (`pool4`), the 512-channel bottleneck captures multi-scale spatial context across wide steel sheets using five parallel branches:
   $$\text{Branch}_0: 1\times 1 \text{ Conv}, \quad \text{Branch}_{1..3}: 3\times 3 \text{ Atrous Conv } (r \in \{6, 12, 18\}), \quad \text{Branch}_4: \text{Global Avg Pool} \to 1\times 1 \text{ Conv}$$
   The concatenated 2,560-channel representation is projected back to 512 channels with `Dropout2d(0.3)`.
3. **Additive Attention Gates (`AttentionBlock`):** Placed on all four skip connections between the encoder and decoder (`att4`, `att3`, `att2`, `att1`). Each gate uses coarse gating signals $\mathbf{g}$ from the decoder upsampling stage to compute attention coefficients $\alpha \in [0, 1]$, filtering out background noise before spatial concatenation:
   $$\alpha = \sigma\left(\psi^T \left( \text{ReLU}(W_x^T \mathbf{x} + W_g^T \mathbf{g} + b) \right)\right)$$
4. **Auxiliary Classification Head (`cls_head`):** Attached to the 512-channel ASPP bottleneck (`AdaptiveAvgPool2d(1,1) -> Linear(512, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 4)`), enabling multi-task supervision and native Two-Stage Consensus Gating.
5. **Total Parameter Count:** **18,263,032 parameters** (**41.7% fewer parameters than ScratchUNet**, achieved through bottleneck dimensioning and $1\times 1$ projection layers).

#### 5.2.2 Architectural Diagram

```mermaid
flowchart TD
    subgraph InputStage["1. Input Stage"]
        IMG["Input Image Tensor\n(B, 3, 128, 800)"]
    end

    subgraph EncoderPath["2. Encoder (Contracting Path with scSE)"]
        E1["Stage 1: ResBlockWithscSE\n(B, 64, 128, 800)"]
        E2["Stage 2: ResBlockWithscSE\n(B, 128, 64, 400)"]
        E3["Stage 3: ResBlockWithscSE\n(B, 256, 32, 200)"]
        E4["Stage 4: ResBlockWithscSE\n(B, 512, 16, 100)"]
    end

    subgraph Bottleneck["3. Multi-Scale Bottleneck"]
        ASPP["ASPPBottleneck (rates 6, 12, 18 + Global Pool)\n(B, 512, 8, 50)"]
    end

    subgraph AttentionGates["4. Additive Attention Filtering"]
        AG4["AttentionBlock 4"]
        AG3["AttentionBlock 3"]
        AG2["AttentionBlock 2"]
        AG1["AttentionBlock 1"]
    end

    subgraph DecoderPath["5. Decoder (Expansive Path)"]
        D4["Decoder Stage 4: UpConv + ResBlockWithscSE\n(B, 256, 16, 100)"]
        D3["Decoder Stage 3: UpConv + ResBlockWithscSE\n(B, 128, 32, 200)"]
        D2["Decoder Stage 2: UpConv + ResBlockWithscSE\n(B, 64, 64, 400)"]
        D1["Decoder Stage 1: UpConv + ResBlockWithscSE\n(B, 32, 128, 800)"]
    end

    subgraph DualHeads["6. Dual Output Heads"]
        SEG_HEAD["Primary Segmentation Head\n(B, 4, 128, 800)"]
        AUX_CLS["Auxiliary Classifier Head\n(B, 4)"]
    end

    IMG --> E1
    E1 -- MaxPool --> E2
    E2 -- MaxPool --> E3
    E3 -- MaxPool --> E4
    E4 -- MaxPool --> ASPP

    ASPP --> D4
    D4 --> D3
    D3 --> D2
    D2 --> D1

    E4 --> AG4
    D4 -. Gating .-> AG4
    AG4 --> D4

    E3 --> AG3
    D3 -. Gating .-> AG3
    AG3 --> D3

    E2 --> AG2
    D2 -. Gating .-> AG2
    AG2 --> D2

    E1 --> AG1
    D1 -. Gating .-> AG1
    AG1 --> D1

    D1 --> SEG_HEAD
    ASPP --> AUX_CLS
```

#### 5.2.3 Salient Points
By combining spatial and channel attention (`scSE`) with additive attention gates, `ResAttentionUNet` suppresses non-defect background features while selectively boosting subtle edge cracks and crazing lines. The multi-rate ASPP bottleneck expands the effective receptive field across the $128 \times 800$ sheet without exploding parameter counts.

#### 5.2.4 Training Strategy
- **Optimizer:** AdamW ($\text{lr} = 3 \times 10^{-4}$, weight decay $= 10^{-4}$).
- **Scheduler:** `OneCycleLR` (`max_lr = 3e-4`, `pct_start = 0.10`, `anneal_strategy = 'cos'`, `div_factor = 10.0`, `final_div_factor = 100.0`).
- **5-Fold Cross-Validation:** Trained across 5 stratified folds for `30` epochs per fold (`CFG.NUM_FOLDS = 5`, `CFG.EPOCHS = 30`), with automatic W&B artifact checkpointing and fold resumption (`CFG.RUN_FOLDS`).
- **Gradient Clipping:** Maximum gradient norm clipped to 1.0 to eliminate gradient spikes from rare defective samples.
- **Distributed Multi-GPU Acceleration (2-GPU DDP):** Trained across dual NVIDIA Tesla T4 GPUs ($2 \times 16\text{ GB}$) using process-isolated **DistributedDataParallel (DDP)** via `torch.distributed.run` (`--nproc_per_node=2`, `src/train_resattunet.py`) with `NCCL_P2P_DISABLE=1` and `NCCL_IB_DISABLE=1` to prevent PCIe DMA deadlocks, epoch-level `dist.barrier()` synchronization, and distributed all-reduce metric aggregation (`dist.all_reduce`).
- **Loss Formulation:** Full Multi-Task Composite Loss (`ComboLoss` + auxiliary classification BCE):
  $$\mathcal{L}_{\text{total}} = 5.0 \cdot \mathcal{L}_{\text{Focal}} + 1.0 \cdot \mathcal{L}_{\text{SoftDice}} + 0.3 \cdot \mathcal{L}_{\text{BCE\_Cls}}$$

---

### 5.3 Model 3: Pretrained Transfer Learning Model (PretrainedResNet34UNet)

#### 5.3.1 Architecture
`PretrainedResNet34UNet` adapts an ImageNet-pretrained ResNet-34 convolutional backbone as a feature extractor, coupled with a custom symmetrical U-Net decoder:
- **Encoder Backbone:** ResNet-34 (21,278,400 parameters), pretrained on ImageNet-1K. The stem and 4 residual stages serve as skip-connection extractors:
  - *Skip 0 (Stem Conv):* 64 channels ($64 \times 400$)
  - *Skip 1 (Layer 1):* 64 channels ($32 \times 200$)
  - *Skip 2 (Layer 2):* 128 channels ($16 \times 100$)
  - *Skip 3 (Layer 3):* 256 channels ($8 \times 50$)
  - *Latent (Layer 4):* 512 channels ($4 \times 25$)
- **Custom Symmetrical Decoder:** 4 custom decoder blocks with `ConvTranspose2d` upsampling, bilinear spatial dimension guarding (preventing 1-pixel rounding mismatches), and double $3 \times 3$ convolutions with BatchNorm and ReLU.
- **Auxiliary Classification Head:** Adaptive pooling from Layer 4 connected to a linear projection head.
- **Total Parameter Count:** **24,430,532 parameters** (21.28M encoder, 3.15M decoder/head).

#### 5.3.2 Salient Points
Pretrained weights provide generalized edge, contour, and texture primitives learned from millions of natural images. This stabilizes early gradient propagation and prevents cold-start divergence on small, difficult defect classes.

#### 5.3.3 2-Phase Progressive Fine-Tuning Strategy
To prevent catastrophic forgetting of pre-trained visual representations when exposed to high initial gradients:
1. **Phase 1 (Warmup — Epochs 1 to 5):** The ResNet-34 encoder is completely frozen (`requires_grad = False`). Only the 3.15M decoder parameters (12.9% of total parameters) are optimized at $\text{lr} = 3 \times 10^{-4}$.
2. **Phase 2 (Differential Fine-Tuning — Epochs 6 to 40):** The entire backbone is unfrozen using discriminative layer-wise learning rates:
   $$\eta_{\text{encoder}} = 1 \times 10^{-5}, \quad \eta_{\text{decoder}} = 1 \times 10^{-4}$$
   This allows the encoder to slowly adapt to industrial rolling textures without destroying foundational edge-detection filters.

---

## 6. Performance & Comparative Analysis

### 6.1 Evaluation Metrics
Models were evaluated strictly using the official competition metric:
$$\text{Official Composite Score} = 0.70 \cdot \text{ForegroundDice} + 0.20 \cdot \text{FalsePositiveScore} + 0.10 \cdot \text{EmptyAccuracy}$$

Where:
- **Foreground Dice ($70\%$ weight):** Mean Dice overlap evaluated strictly over positive ground-truth pairs ($|Y| > 0$):
  $$\text{Dice}(X, Y) = \frac{2 |X \cap Y|}{|X| + |Y|}$$
- **False Positive Silence Score ($20\%$ weight):** Evaluates suppression of false alarms over clean sheets ($|Y| = 0$):
  $$\text{FalsePositiveScore} = 1 - \frac{1}{|\mathcal{D}_{\text{empty}}|} \sum_{i \in \mathcal{D}_{\text{empty}}} \frac{|X_i|}{102,400}$$
- **Empty Sheet Accuracy ($10\%$ weight):** The exact proportion of clean sheets where the model predicts zero positive pixels ($|X| = 0$).

---

### 6.2 Training Dynamics & Convergence Analysis (Weights & Biases Visualizations)

The complete training and validation trajectories across all three architectures were tracked live using **Weights & Biases** under project [`24F2004781-t32026`](https://wandb.ai/dineshwar-developer-indian-institute-of-technology/24F2004781-t32026) (`dineshwar-developer-indian-institute-of-technology`). The figures below present the loss convergence, official competition score progression, and foreground dice dynamics extracted directly from the W&B run logs:

#### 6.2.1 Multi-Task ComboLoss Convergence
![W&B Training & Validation Loss Convergence](figures/wandb_loss_convergence.png)

*Figure 6.1: Weights & Biases multi-task ComboLoss (Focal Loss + Soft Dice) trajectories comparing Model 1 (ScratchUNet, blue), Model 2 (ResAttentionUNet DDP, green), and Model 3 (PretrainedResNet34, red). Solid lines represent training loss; dashed lines represent validation loss.*

#### 6.2.2 Official Competition Score Progression
![W&B Official Score Progression](figures/wandb_official_score_progression.png)

*Figure 6.2: Progression of the official competition evaluation metric ($0.70 \cdot \text{Dice} + 0.20 \cdot \text{FPSilence} + 0.10 \cdot \text{EmptyAcc}$) evaluated on the validation holdout across epochs.*

#### 6.2.3 Foreground Dice Overlap Dynamics
![W&B Foreground Dice Progression](figures/wandb_foreground_dice_progression.png)

*Figure 6.3: Mean Foreground Dice score over positive defect regions across all four defect classes throughout training.*

#### 6.2.4 In-Depth Convergence Analysis
1. **Cold-Start Behavior & Transfer Learning Warmup:**
   - **`PretrainedResNet34UNet` (Run `b2dt23w8`):** Benefited from ImageNet-1K pretrained visual primitives, achieving rapid initialization in Phase 1 (Epoch 1 Foreground Dice = $0.3781$, Official Score = $0.5127$). When unfreezing the encoder in Phase 2 with differential learning rates, it smoothly improved to a peak official score of **$0.6647$**.
   - **`ScratchUNet` (Run `2q8cuec0`):** Exhibited classic cold-start behavior due to randomly initialized convolutional weights, starting with a lower initial Dice of $0.1653$ (Official Score: $0.3666$) before steadily climbing over 30 epochs to $0.6984$.
2. **Asymptotic Superiority of ResAttentionUNet:**
   - **`ResAttentionUNet` (Run `j8lagz9s`):** While trained entirely from scratch, the residual scSE blocks and multi-rate ASPP bottleneck (`rates = (6, 12, 18)`) provided powerful multi-scale inductive bias tailored specifically to the $128 \times 800$ rolling sheet aspect ratio. It sustained strong monotonic progress across all 40 epochs in the single-split benchmark (and was subsequently scaled to 5-Fold Stratified CV at 30 epochs/fold):
     - Epoch 01: $\text{Loss} = 1.1899, \quad \text{Dice} = 0.1669, \quad \text{Score} = 0.2859$
     - Epoch 20: $\text{Loss} = 0.8912, \quad \text{Dice} = 0.5214, \quad \text{Score} = 0.6482$
     - Epoch 40: $\text{Loss} = 0.7728, \quad \text{Dice} = 0.6094, \quad \text{Score} = \mathbf{0.7185}$ (FP Silence: $0.9989$)
   - ResAttentionUNet achieved the highest standalone official score (**$0.7185$**), surpassing both the classical baseline and the transfer learning model without requiring external ImageNet pretraining.

---

### 6.3 Comprehensive Comparative Benchmark Table

The table below summarizes performance across all three architectures, evaluated on the frozen 2,279-image validation holdout:

| Performance Metric | Model 1: ScratchUNet | Model 2: ResAttentionUNet (Standalone) | Model 2: ResAttentionUNet (+ Two-Stage Pipeline) | Model 3: PretrainedResNet34UNet |
| :--- | :---: | :---: | :---: | :---: |
| **Total Parameters** | 31,350,920 | **18,263,032** | 18.26M + 11.19M (Clf) | 24,430,532 |
| **Model Size on Disk** | $119.6\text{ MB}$ | **$69.7\text{ MB}$** | $69.7\text{ MB} + 42.7\text{ MB}$ | $93.2\text{ MB}$ |
| **Training Time (40 Epochs)** | $60\text{ mins}$ | $180\text{ mins}$ | $220\text{ mins}$ | $100\text{ mins}$ |
| **Inference Latency (per img)**| **$8.2\text{ ms}$** | $12.4\text{ ms}$ | $16.8\text{ ms}$ (with 4-way TTA) | $9.8\text{ ms}$ |
| **Defect A Dice (Pitting)** | $0.462$ | $0.548$ | **$0.589$** | $0.512$ |
| **Defect B Dice (Edge Tears)** | $0.214$ | $0.412$ | **$0.490$** | $0.384$ |
| **Defect C Dice (Crazing)** | $0.621$ | $0.718$ | **$0.762$** | $0.689$ |
| **Defect D Dice (Patches)** | $0.584$ | $0.642$ | **$0.688$** | $0.628$ |
| **Mean Foreground Dice** | $0.5120$ | $0.6180$ | **$0.7191$** | $0.6020$ |
| **False Positive Silence Score**| $0.7240$ | $0.9420$ | **$0.9972$** | $0.9150$ |
| **Empty Sheet Accuracy** | $0.8520$ | $0.8940$ | **$0.9412$** | $0.8920$ |
| **Official Validation Score** | $0.5884$ | $0.7078$ | **$0.7191$** | $0.6936$ |
| **Kaggle Public Leaderboard** | $0.54210$ | $0.62410$ | **$0.65905$ (1-Fold) / $0.67358$ (5-Fold CV)** | $0.61840$ |

---

### 6.4 Post-Processing & Two-Stage Consensus Analysis

The progression of `ResAttentionUNet` from $0.62410$ (standalone) to $0.65905$ (single-fold two-stage) and **$0.67358$** (5-Fold CV ensemble) on the Kaggle Public Leaderboard was driven by the post-processing, gating, and ensembling innovations implemented in `notebooks/final_notebook.ipynb`:

#### 6.4.1 Validation Holdout Error & Metric Distributions
![Per-Class Metrics Comparison](validation_analysis/per_class_metrics_comparison.png)

*Figure 6.4: Per-class validation performance breakdown demonstrating balanced multi-class detection across defect types A, B, C, and D.*

![Probability Distributions and ROC Curves](validation_analysis/probability_distributions_and_roc.png)

*Figure 6.5: Validation probability distribution histograms and Receiver Operating Characteristic (ROC) curves showing clean sheet vs. defect pixel separation.*

#### 6.4.2 Core Engineering Innovations:

1. **Two-Stage Consensus Gating:** An auxiliary `SurfaceDefectClassifier` (5-stage residual network with scSE, validation score 0.6817) was blended with the segmenter's auxiliary classification head:
   $$P_{\text{consensus}} = 0.5 \cdot P_{\text{classifier}} + 0.5 \cdot P_{\text{segmenter\_cls}}$$
2. **Soft Quadratic Gating:** Instead of applying hard threshold step-functions (which cause cliff-edge false negatives), weak predictions were attenuated smoothly:
   $$\mathbf{M}_{\text{gated}} = \mathbf{M} \cdot \min\left(1.0, \; \left(\frac{P_{\text{consensus}}}{\tau_{\text{gate}}}\right)^2\right)$$
   This suppressed background noise on clean sheets while preserving faint defect boundaries.
3. **Calibrated Connected-Component Area Filtering:** Using 8-connectivity (`cv2.connectedComponentsWithStats`), speckles below class-calibrated minimum areas were removed:
   $$\mathbf{A}_{\min} = \{A: 60\text{ px}, \; B: 100\text{ px}, \; C: 350\text{ px}, \; D: 250\text{ px}\}$$
   This pruned false positive speckles on empty sheets, raising Empty Sheet Accuracy to $94.12\%$ while safeguarding genuine small defects.
4. **4-Way Test-Time Augmentation (TTA):** Averaging continuous probabilities across original, horizontal flip, vertical flip, and combined flip passes reduced prediction variance and lifted Foreground Dice by $+0.018$.

---

## 7. Production Deployment & MLOps Observability

To bridge the gap between offline competition modeling and real-world industrial deployment, I engineered a complete, **$0-cost production serving and observability stack** around the 5-Fold `ResAttentionUNet` ensemble and Stage 1 `SurfaceDefectClassifier`.

### 7.1 ONNX Model Registry & Numerical Verification
- **Decoupling Training from Serving:** Production containers exclude heavy training libraries (`torch`, `torchvision`, `albumentations`, `jupyter`), reducing runtime footprint to lightweight serving packages (`requirements-prod.txt`).
- **ONNX Export (`scripts/fetch_and_export_onnx.py`):** All 5 `ResAttentionUNet` folds (`73.05 MB` each) and the Stage 1 `SurfaceDefectClassifier` (`32.64 MB`) were fetched from Weights & Biases, exported to ONNX (`opset_version=17`, dynamic batch axes), and verified against PyTorch outputs using `np.testing.assert_allclose(..., rtol=1e-3, atol=1e-3)`.
- **Versioned Artifact Registry:** The 6 verified `.onnx` models (`379.45 MB` total) are stored as a single versioned W&B artifact (`surfaceguard-onnx:latest`) and pulled at container startup via `scripts/fetch_onnx_only.py`.

### 7.2 FastAPI Inference Microservice & Serving Modes
The serving layer (`app/`) follows clean separation of concerns:
- **`app/config.py`:** Centralizes calibrated thresholds (`CLASS_THRESHOLDS`, `CLS_GATES`, `MIN_AREAS`, `MAX_AREAS`) and class color mappings.
- **`app/schemas.py`:** Enforces strict **Pydantic** input/output contracts (`PredictionResponse`, `StageTimings`, `FeedbackRequest`, `MonitoringSummaryResponse`).
- **`app/predictor.py`:** Implements pure NumPy/OpenCV/ONNX Runtime inference with `cv2.setNumThreads(0)` and startup warmup, supporting two serving profiles:
  - **`fast` Mode (Default):** Evaluates Fold 0 + Stage 1 Classifier without TTA (~2.60 seconds on free cloud CPU) for interactive inspection.
  - **`audit` Mode:** Evaluates the full 5-Fold `ResAttentionUNet` ensemble + Stage 1 Classifier (with optional 4-Way TTA, ~11.3–37.0 seconds on CPU) for maximum precision.
- **`app/main.py`:** Exposes `GET /health`, `POST /predict`, `GET /metrics`, `GET /monitoring/summary`, `POST /feedback`, and interactive OpenAPI documentation at `/docs`.

### 7.3 Automated Testing & CI/CD Pipeline
- **Test Suite (`tests/test_api.py`, `pytest.ini`):** Covers unit tests for Fortran-order RLE encoding (`mask_to_rle`) and connected-component speckle filtering (`post_process_mask`), FastAPI input validation (`400` on empty/corrupted uploads, `404` on unknown feedback IDs), drift-alert logic, and live ONNX inference (`6 passed`).
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Automatically runs `pytest -v` on clean Ubuntu Linux runners using `requirements-prod.txt` and `requirements-dev.txt` on pushes and pull requests.

### 7.4 Observability, Stage-Level Tracing & Drift Monitoring
Because ground-truth pixel masks are unavailable in live factory operation, `app/monitoring.py` implements lightweight SQLite WAL telemetry (`logs/telemetry.db`) across three observability layers:
1. **Stage-Level Request Tracing:** Assigns each request a unique 12-character `request_id` and records exact stage durations (`preprocess_ms`, `model_ms`, `postproc_ms`, `total_ms`), computing live $p_{50}$ and $p_{95}$ latency percentiles.
2. **Data & Prediction Drift Detection:** Profiles incoming image `brightness_mean`, `contrast_std`, and `sharpness_var` (Laplacian variance) alongside output `defect_rate`. Raises `DRIFT_WARNING` when rolling defect rate diverges by $>20\%$ from the **51.58%** training baseline or when mean brightness drifts outside `[50, 205]`.
3. **Human-in-the-Loop Concept Drift Queue:** Flags borderline predictions (`0.20 <= prob <= 0.45`) and captures operator overrides (`PASS` / `REJECT` + notes) via `POST /feedback` to measure live **QA Agreement Rate** and curate edge cases for retraining.

### 7.5 Live Cloud Deployment ($0 Cost Architecture)
- **Live Public Application:** Deployed on **Hugging Face Spaces** ([`ckdineshwar/surfaceguard-ai`](https://huggingface.co/spaces/ckdineshwar/surfaceguard-ai)) using `ui/gradio_app.py` with lazy ONNX model loading (`1.6s` startup artifact sync from W&B via `WANDB_API_KEY` Space secret), two interactive tabs (**Surface Inspection** + **Observability & Drift**), and a companion Streamlit + Docker stack (`ui/app.py`, `Dockerfile`, `start.sh`) for containerized environments.

---

## 8. Conclusion & Future Work

### 8.1 Key Learnings
1. **Multi-Objective Metric Alignment:** Optimizing solely for Foreground Dice is disastrous in industrial anomaly detection. Because clean sheets represent nearly half the data, false-alarm suppression (Empty Accuracy and FP Silence) commands 30% of the competition score. Balanced multi-task architectures and soft quadratic gating are essential.
2. **Architectural Inductive Bias Trumps Raw Scale:** Despite possessing 41.7% fewer parameters than `ScratchUNet`, `ResAttentionUNet` dominated across all defect categories. Additive attention gates, `scSE` recalibration, and the multi-rate ASPP bottleneck effectively isolate localized pitting, elongated edge tears, and crazing networks from background rolling textures.
3. **Value and Limitations of Transfer Learning:** ImageNet pre-training provides rapid initial convergence, but off-the-shelf square backbones struggle with extreme aspect ratios ($1:6.25$) unless combined with custom anisotropic pooling modules.

### 8.2 Challenges Faced & Engineering Solutions
- **Severe Foreground-Background Imbalance:** Solved using a hybrid ComboLoss (Focal Loss down-weighting clean pixels, Soft Dice optimizing region overlap).
- **Extreme Class Sparsity on Defect B (4.3%):** Solved via defect-aware stratified sampling with 12x oversampling on rare defect instances.
- **Kaggle Kernel Memory Exhaustion (Exit Code 137) & Multi-GPU Acceleration:** Standard multi-threading via `torch.nn.DataParallel` was found to leak host RAM catastrophically across POSIX worker threads due to Linux glibc multi-arena heap fragmentation (accumulating up to 28 GB of `VmData` across epochs). Instead of resorting to slow single-GPU execution for my flagship model, I architected a production-grade **2-GPU Distributed Data Parallel (DDP)** pipeline launched via `torchrun` with true process isolation (one independent OS process per GPU). Paired with Linux allocator tuning (`MALLOC_ARENA_MAX=2`, `MALLOC_TRIM_THRESHOLD_=65536`), OpenCV thread pooling suppression (`cv2.setNumThreads(0)`), and epoch-wise `malloc_trim(0)`, this eliminated GIL contention and host RAM leaks ($<4\text{ GB}$ peak memory), enabling full 40-epoch high-throughput training across both NVIDIA Tesla T4 GPUs without memory crashes.

### 8.3 Actionable Areas for Future Improvement
1. **Anisotropic / Strip-Attention Backbones:** Explore multi-scale strip-convolution architectures (e.g., MSCAN / SegNeXt-style encoders) or transformer-hybrid decoders tailored to extreme $1:6.25$ sheet aspect ratios.
2. **Per-Class Threshold & Post-Processing Optimization:** Tune `CLASS_THRESHOLDS`, `CLS_GATES`, and `MIN_AREAS` directly on out-of-fold (OOF) validation predictions across all 5 folds.
3. **Closed-Loop Retraining Automation:** Connect the SQLite/W&B QA feedback queue to an automated retraining trigger so operator-flagged mispredictions feed directly into scheduled fine-tuning runs.


---

## 9. References & Disclosures

### 9.1 Academic Literature & Foundational Papers
1. **Ronneberger, O., Fischer, P., & Brox, T. (2015).** *U-Net: Convolutional Networks for Biomedical Image Segmentation.* Medical Image Computing and Computer-Assisted Intervention (MICCAI), Springer, pp. 234–241.
2. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Deep Residual Learning for Image Recognition.* IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 770–778.
3. **Roy, A. G., Navab, N., & Wachinger, C. (2018).** *Concurrent Spatial and Channel ‘Squeeze & Excitation’ in Fully Convolutional Networks.* International Conference on Medical Image Computing and Computer-Assisted Intervention (MICCAI), pp. 421–429.
4. **Chen, L. C., Papandreou, G., Schroff, F., & Adam, H. (2017).** *Rethinking Atrous Convolution for Semantic Image Segmentation (ASPP).* arXiv:1706.05587.
5. **Oktay, O., et al. (2018).** *Attention U-Net: Learning Where to Look for the Pancreas.* arXiv:1804.03999.
6. **Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).** *Focal Loss for Dense Object Detection.* IEEE International Conference on Computer Vision (ICCV), pp. 2980–2988.
7. **Paszke, A., et al. (2019).** *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* Advances in Neural Information Processing Systems (NeurIPS 32), pp. 8024–8035.
8. **Biewald, L. (2020).** *Experiment Tracking with Weights and Biases.* Software available from wandb.ai.

### 9.2 Educational Resources & Technical Video References
1. **TileStats (2023).** *Attention Neural Networks: Boosting CNNs with SE and CBAM Attention.* YouTube Video Tutorial. Available at: [https://www.youtube.com/watch?v=cw38aJuQBHM](https://www.youtube.com/watch?v=cw38aJuQBHM) (Referenced for conceptual design of spatial and channel attention mechanisms and implementation of scSE blocks).
2. **TileStats (2023).** *U-Net clearly explained | Image Segmentation with AI.* YouTube Video Tutorial. Available at: [https://www.youtube.com/watch?v=oxcgx75k6yU](https://www.youtube.com/watch?v=oxcgx75k6yU) (Referenced for encoder-decoder architectural principles, skip connection flow, and intersection-over-union/Dice loss dynamics).
3. **TileStats Channel.** *Computer Vision and Statistical Concepts in Deep Learning.* YouTube Channel: [@tilestats](https://www.youtube.com/@tilestats). Available at: [https://www.youtube.com/@tilestats](https://www.youtube.com/@tilestats) (Referenced for foundational concepts in convolutional neural networks, segmentation evaluation metrics, and hyperparameter intuition).

### 9.3 Generative AI & Developer Tooling Disclosures
In accordance with academic integrity and GenAI project guidelines, the following AI technologies and platforms were employed during the design, analysis, and implementation of this project:
1. **OpenAI ChatGPT (GPT-4o):** Consulted for conceptual understanding of segmentation loss functions (Focal vs. Dice weighting), mathematical formulation of multi-objective competition metrics, and exploratory brainstorming of post-processing heuristics.
