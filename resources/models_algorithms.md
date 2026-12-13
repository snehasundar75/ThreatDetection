# Theoretical Background — Models & Algorithms
## Threat Detection System: YuNet · SFace · Motion Detection · DNN Inference

> A rigorous, bottom-up treatment of every algorithm and model in the pipeline —  
> from pixel arithmetic to deep neural network internals.

---

## Table of Contents

1. [Image Representation & Color Spaces](#1-image-representation--color-spaces)
2. [Convolution — The Core Operation of All CNNs](#2-convolution--the-core-operation-of-all-cnns)
3. [Convolutional Neural Networks (CNNs) — Full Theory](#3-convolutional-neural-networks-cnns--full-theory)
4. [Depthwise Separable Convolutions](#4-depthwise-separable-convolutions)
5. [Feature Pyramid Networks (FPN)](#5-feature-pyramid-networks-fpn)
6. [YuNet — Face Detection Model](#6-yunet--face-detection-model)
7. [Non-Maximum Suppression (NMS)](#7-non-maximum-suppression-nms)
8. [Facial Landmark Detection](#8-facial-landmark-detection)
9. [Affine Transformations & Face Alignment](#9-affine-transformations--face-alignment)
10. [Face Embeddings — The Geometry of Identity](#10-face-embeddings--the-geometry-of-identity)
11. [SFace — Face Recognition Model](#11-sface--face-recognition-model)
12. [Loss Functions in Face Recognition](#12-loss-functions-in-face-recognition)
13. [Cosine Similarity & Distance Metrics](#13-cosine-similarity--distance-metrics)
14. [k-Nearest Neighbor Voting](#14-k-nearest-neighbor-voting)
15. [Gaussian Blur — Signal Processing Theory](#15-gaussian-blur--signal-processing-theory)
16. [Frame Differencing & Motion Detection Theory](#16-frame-differencing--motion-detection-theory)
17. [Thresholding & Binarization](#17-thresholding--binarization)
18. [ONNX & Model Inference Engines](#18-onnx--model-inference-engines)
19. [Multi-Threading Theory for Real-Time Pipelines](#19-multi-threading-theory-for-real-time-pipelines)
20. [Full Algorithm Interaction Map](#20-full-algorithm-interaction-map)

---

## 1. Image Representation & Color Spaces

### Digital Image as a Matrix

A digital image is fundamentally a **three-dimensional array of integers**. For a color image:

```
Image ∈ ℤ^(H × W × C)
```

Where:
- **H** = height in pixels
- **W** = width in pixels  
- **C** = number of channels (3 for color: R, G, B)
- Each element ∈ [0, 255] for 8-bit unsigned integer format

A single pixel at position (row `y`, column `x`) in BGR format is the triple:
```
pixel(x, y) = [B(x,y), G(x,y), R(x,y)]  where each ∈ {0, 1, ..., 255}
```

### Grayscale Conversion

Converting color to grayscale collapses the 3-channel tensor to 1 channel. OpenCV's `COLOR_BGR2GRAY` uses the **ITU-R BT.601 luminance formula**:

```
Y = 0.114·B + 0.587·G + 0.299·R
```

The coefficients are **not equal** (not 1/3 each) because the human eye is most sensitive to green (~59%), less so to red (~30%), and least sensitive to blue (~11%). This formula computes **perceptual luminance** — a grayscale that matches how bright humans perceive each color.

**Why does this matter for motion detection?**  
Using the luminance formula means that a red object moving against a green background produces a large grayscale difference, as expected perceptually. A simple average (0.33 each) would underweight the dominant green channel on many natural scenes.

### Color Space — Why BGR in OpenCV?

OpenCV stores images internally as **BGR** (Blue-Green-Red), not the more common RGB. This is a historical artifact — early Windows bitmap APIs (BITMAPINFOHEADER) stored pixels in BGR byte order. OpenCV was originally developed for Windows and adopted this convention, which persisted to maintain backward compatibility. All OpenCV functions (display, write, DNN processing) expect BGR unless explicitly converted.

### Bayer Filter Array — How Camera Sensors Capture Color

A camera sensor (like the Sony IMX219 in the Pi Camera V2) has millions of photodetectors arranged in a grid. Each photodetector detects only **light intensity**, not color. To capture color, a **Bayer Color Filter Array (CFA)** is placed over the sensor:

```
R  G  R  G  R  G
G  B  G  B  G  B
R  G  R  G  R  G
G  B  G  B  G  B
```

The standard Bayer pattern has **50% green, 25% red, 25% blue** pixels — twice as many green detectors because human luminance perception is dominated by green wavelengths (consistent with the ITU-R coefficients above).

**Demosaicing:** The ISP reconstructs a full RGB value at every pixel by interpolating from neighboring pixels of the missing colors. The simplest method (bilinear interpolation) for a red pixel: estimates G and B from the 4 nearest green/blue neighbors. Advanced methods (like AHD — Adaptive Homogeneity-Directed) use edge-aware interpolation to avoid color fringing artifacts at sharp edges.

---

## 2. Convolution — The Core Operation of All CNNs

### Mathematical Definition

Discrete 2D convolution of image `I` with kernel `K` of size `(2m+1) × (2n+1)`:

```
(I * K)[x, y] = Σᵢ Σⱼ I[x-i, y-j] · K[i, j]
```

For every output pixel `(x, y)`, this slides the kernel over the image, multiplies element-wise, and sums the products.

### What a Kernel Does

| Kernel | Effect |
|--------|--------|
| `[[0,0,0],[0,1,0],[0,0,0]]` | Identity (no change) |
| `1/9 × [[1,1,1],[1,1,1],[1,1,1]]` | Box blur (average of 3×3 neighborhood) |
| `[[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]` | Laplacian edge detector |
| `[[-1,0,1],[-2,0,2],[-1,0,1]]` | Sobel edge detector (horizontal gradient) |
| Gaussian weights | Gaussian blur (noise suppressor) |

### Convolution as Feature Extraction

The same mathematical operation that applies a hand-crafted Gaussian blur is used inside neural networks — but the **kernel values are learned from data**, not hand-coded. A CNN with 64 filters in its first layer is simultaneously computing 64 different convolutions on the input, each looking for a different low-level pattern (edges at different angles, color gradients, blobs).

### Key Properties

**Spatial invariance (equivariance):** A convolution detects a feature regardless of where it appears in the image. If a filter detects vertical edges, it detects them everywhere — top-left, center, or bottom-right. This is the property that makes CNNs work well for visual recognition: you don't need to specify where in the image a face might appear.

**Padding:** To keep the output the same size as the input, pixels outside the image boundary must be handled. `SAME` padding adds zeros around the border. `VALID` padding discards border pixels.

**Stride:** Moving the kernel by more than 1 pixel per step. Stride-2 convolution halves the spatial dimensions, serving as a form of downsampling (like a pooling layer but learnable).

### Computational Cost of Convolution

For a standard convolution:
- Input: `H × W × C_in`
- Kernel: `K × K`
- Filters: `C_out`

```
FLOPs = H × W × C_in × C_out × K × K × 2
```

The `× 2` accounts for multiply + add. This grows extremely fast with channel depth — a major motivation for the depthwise separable convolution (Section 4).

---

## 3. Convolutional Neural Networks (CNNs) — Full Theory

### The Building Blocks

#### 3.1 Convolutional Layer

The core layer applies `C_out` learnable filters of size `K × K × C_in` to the input feature map. Each filter produces one output channel (feature map). After the convolution, a **bias** `b` is added:

```
output[x, y, k] = Σᵢ Σⱼ Σc input[x·s+i, y·s+j, c] · W[i, j, c, k] + b[k]
```

Where `s` is stride, `W` is the weight tensor, and `k` indexes the output channel.

#### 3.2 Batch Normalization

After each convolutional layer, **Batch Normalization (BN)** normalizes the activations:

```
BN(x) = γ · (x - μ_B) / √(σ²_B + ε) + β
```

Where:
- `μ_B` = mean of activations across the current mini-batch
- `σ²_B` = variance of activations across the current mini-batch
- `γ, β` = learned scale and shift parameters
- `ε` = small constant for numerical stability (~1e-5)

**Why BN matters:**  
Without BN, deeper networks suffer from **internal covariate shift** — as weights update during training, the distribution of inputs to each layer shifts, requiring lower learning rates and careful initialization. BN normalizes this distribution at every layer, allowing:
- Much higher learning rates
- Less sensitivity to initialization
- Acts as a regularizer (slightly reduces need for dropout)

#### 3.3 Activation Functions

After BN, an **activation function** introduces **non-linearity**. Without non-linearity, a stack of linear layers collapses to a single linear transformation — no matter how deep the network.

**ReLU (Rectified Linear Unit):**
```
ReLU(x) = max(0, x)
```
- Simple, fast to compute
- Gradient is exactly 1 for `x > 0` (no vanishing gradient for positive activations)
- **Dying ReLU problem:** If a neuron's input is always negative, its gradient is always 0 — it permanently stops learning

**Leaky ReLU:**
```
LeakyReLU(x) = max(αx, x)   where α ≈ 0.01–0.1
```
Fixes dying ReLU by allowing a small gradient for negative inputs.

**Sigmoid:**
```
σ(x) = 1 / (1 + e^(-x))
```
Outputs in (0, 1). Used in detection heads to predict probabilities. Suffers from **vanishing gradients** at saturation (|x| >> 0 → gradient ≈ 0).

**Softmax (multi-class):**
```
softmax(xᵢ) = e^(xᵢ) / Σⱼ e^(xⱼ)
```
Converts a vector of arbitrary values to a probability distribution summing to 1.

#### 3.4 Pooling Layers

Pooling reduces spatial dimensions, increasing receptive field without adding parameters.

**Max pooling (2×2, stride 2):**
```
output[x, y] = max(input[2x, 2y], input[2x+1, 2y], input[2x, 2y+1], input[2x+1, 2y+1])
```
Takes the maximum activation in each 2×2 window. This:
- Halves H and W (4× fewer values)
- Provides **translation invariance** — a feature detected 1 pixel off-center still passes through

**Average pooling:** Takes the mean instead of max. Less aggressive information reduction.

**Global average pooling (GAP):** Computes a single mean value per feature map (collapses H×W to 1×1). Used at the end of modern networks to replace fully-connected layers — dramatically reducing parameters.

#### 3.5 Fully Connected (Dense) Layers

After the convolutional backbone, features are flattened to a 1D vector and processed by fully connected layers:

```
output = W · input + b
```

Where `W` is a `(output_dim × input_dim)` matrix. Every output neuron is connected to every input neuron — no spatial structure, just learned linear combinations followed by activation.

### 3.2 Training — Backpropagation & Gradient Descent

CNNs are trained by **minimizing a loss function** `L(y_pred, y_true)` over a training dataset. The optimization uses **Stochastic Gradient Descent (SGD)** or its variants (Adam, etc.).

**Forward pass:** Input propagates through all layers, producing predictions.

**Loss computation:** Compare predictions to ground truth (e.g., cross-entropy loss for classification).

**Backward pass (backpropagation):** Compute `∂L/∂W` for every weight `W` in the network, using the **chain rule** of calculus applied layer-by-layer from output to input:

```
∂L/∂W_layer1 = ∂L/∂output · ∂output/∂W_layer1  (chain rule)
```

**Weight update:**
```
W ← W - η · ∂L/∂W
```

Where `η` (eta) is the **learning rate** — how large a step to take toward the gradient minimum.

### 3.3 Receptive Field

The **receptive field** of a neuron is the region of the original input image that can influence that neuron's activation. It grows with network depth:
- After 1 conv layer with 3×3 kernel: receptive field = 3×3
- After 2 conv layers: receptive field = 5×5
- After 3 conv layers: receptive field = 7×7
- After stride-2 downsampling: receptive field doubles in effective coverage

For a face detector, neurons in deep layers need **large receptive fields** to "see" the whole face at once. This is why detection networks must be deep.

---

## 4. Depthwise Separable Convolutions

This is the key efficiency innovation in both YuNet and MobileNet-family networks.

### Standard vs. Depthwise Separable

**Standard convolution:** A single operation on all input channels simultaneously.
- Parameters: `K × K × C_in × C_out`
- FLOPs: `H × W × K² × C_in × C_out`

**Depthwise separable convolution:** Split into two sequential steps:

#### Step 1 — Depthwise Convolution

Apply a **separate** `K×K` filter to **each input channel independently**:

```
for c in range(C_in):
    output[:, :, c] = input[:, :, c] * K_depthwise[:, :, c]
```

- Parameters: `K × K × C_in` (one filter per input channel, not one per output channel)
- FLOPs: `H × W × K² × C_in`
- Output shape: `H × W × C_in` (same channel count as input)

#### Step 2 — Pointwise Convolution

Apply a **1×1 convolution** across all channels to mix them and produce `C_out` output channels:

```
output[:, :, k] = Σ_c input[:, :, c] · W_1x1[c, k] + b[k]
```

- Parameters: `C_in × C_out`
- FLOPs: `H × W × C_in × C_out`

#### Efficiency Comparison

**Total FLOPs ratio (depthwise separable / standard):**

```
Ratio = (H·W·K²·C_in + H·W·C_in·C_out) / (H·W·K²·C_in·C_out)
      = 1/C_out + 1/K²
```

For typical values (C_out = 64, K = 3):
```
Ratio = 1/64 + 1/9 ≈ 0.127 → ~8× fewer FLOPs
```

For C_out = 256, K = 3:
```
Ratio ≈ 1/256 + 1/9 ≈ 0.115 → ~8.7× fewer FLOPs
```

**The efficiency gain is approximately `K²` = 9× for 3×3 kernels**, nearly independent of channel count for large C_out. This is why YuNet can run in real-time on a Raspberry Pi 4 CPU despite being a deep neural network.

**What do you lose?**  
The depthwise step applies filters to each channel independently — it cannot learn **cross-channel interactions** at the spatial level. The pointwise 1×1 step recovers cross-channel mixing but only at single-pixel resolution (no spatial context). In practice, the empirical accuracy loss vs. standard convolution is very small (a few percent) for classification/detection tasks, making it an excellent tradeoff for embedded deployment.

---

## 5. Feature Pyramid Networks (FPN)

### The Multi-Scale Problem

Faces in a camera frame can appear at wildly different sizes:
- A person far away: face might be 20×20 pixels
- A person close up: face might be 300×300 pixels

A single-scale detector operating only on the original resolution struggles to detect small faces (they lack enough pixels to define face features) and fails to use spatial context for large faces.

### The Naive Approach — Image Pyramids

The traditional solution: scale the input image to multiple resolutions and run the detector on each scale independently.

```
[640×480] → detect
[320×240] → detect
[160×120] → detect
→ merge results
```

**Problem:** This is 3× the computation. For N scales, N× the computation. Not viable for real-time embedded systems.

### FPN — The Elegant Solution

FPN (Feature Pyramid Network, Lin et al. 2017) builds a **feature pyramid inside the network itself**, at nearly no extra computational cost, by reusing feature maps already computed during the forward pass.

**Architecture:**

```
Input Image (640×480)
        │
[Conv layers — bottom-up pathway, each stride-2 halves resolution]
        │
    C1 (320×240, low-level features: edges, colors)
    C2 (160×120, mid-level features: textures, parts)
    C3 (80×60,   high-level features: object semantics)
    C4 (40×30,   very high-level, small spatial resolution)
        │
[Top-down pathway — upsample + lateral connections]
        │
    P4 ← C4  (small objects: seen from large feature context)
    P3 ← C3 + upsample(P4)  (medium objects)
    P2 ← C2 + upsample(P3)  (large objects: seen at high resolution)
    P1 ← C1 + upsample(P2)
```

The **lateral connections** (element-wise addition after 1×1 conv) merge semantic information from deep layers with spatial detail from shallow layers. The result: every scale in the pyramid has **both high spatial resolution AND high semantic content** — the best of both worlds.

**Detection heads** are placed at each pyramid level. Small faces are detected at the high-resolution pyramid levels (P1, P2); large faces at low-resolution levels (P3, P4).

**In YuNet specifically:** A lightweight variant of FPN is used, adapted for face-specific features. The pyramid outputs feed into the detection head that predicts bounding boxes, landmarks, and confidence scores simultaneously.

---

## 6. YuNet — Face Detection Model

### Overview

YuNet (Yu et al., 2021, updated 2023) is an ultra-lightweight anchor-free face detector designed for deployment on edge devices. It achieves competitive accuracy to much larger models (like RetinaFace, MTCNN) with dramatically fewer parameters (~75K) and FLOPs.

### Anchor-Free Detection

Classical detectors (SSD, RetinaFace) tile the image with **anchors** — predefined bounding boxes of fixed aspect ratios and scales. The network predicts **offsets** from each anchor to the actual face location.

**Problems with anchors:**
- Require careful hand-tuning of anchor sizes and aspect ratios
- Generate thousands of anchor boxes per image (most are background)
- Training is imbalanced: ~99% of anchors are negative (background)
- The anchor scale must match the training data distribution — poor generalization to different camera distances

**Anchor-free detection (used in YuNet):**  
Instead of predicting offsets from anchors, the network predicts the face's **center point** directly, plus the width/height and landmark offsets from that center.

```
For each location (x, y) on the feature map:
  p_face  = P(face exists at this location)   [sigmoid → 0..1]
  dx, dy  = offset from (x,y) to face center  [real values]
  dw, dh  = log-scale width/height offsets     [real values]
  lx₀..lx₄, ly₀..ly₄ = landmark offsets      [real values × 10]
```

The face bounding box is decoded as:
```
cx = x + dx·stride
cy = y + dy·stride
w  = anchor_ref × exp(dw)    [exponential keeps w > 0]
h  = anchor_ref × exp(dh)
```

This formulation is simpler, more general, and trains more stably than anchor-based methods.

### YuNet Architecture (Simplified)

```
Input: H × W × 3 (BGR image)
│
├── Backbone (depthwise separable conv blocks)
│   ├── Stage 1: 3×3 DW conv, stride 2 → H/2 × W/2 × 16
│   ├── Stage 2: 3×3 DW conv, stride 2 → H/4 × W/4 × 32
│   ├── Stage 3: 3×3 DW conv, stride 2 → H/8 × W/8 × 64
│   └── Stage 4: 3×3 DW conv, stride 2 → H/16 × W/16 × 128
│
├── Neck (Feature Pyramid, 3 scales)
│   ├── P1: H/8  × W/8  × 64  (detects small faces)
│   ├── P2: H/16 × W/16 × 64  (detects medium faces)
│   └── P3: H/32 × W/32 × 64  (detects large faces)
│
└── Head (per pyramid level, shared weights)
    ├── Classification branch: → confidence score (sigmoid)
    └── Regression branch:    → [dx,dy,dw,dh, 5×(lx,ly)] = 14 values
```

**Total parameters: ~75,000** (compare to ResNet-50: 25 million, VGG-16: 138 million).

### Training

YuNet was trained on the **WIDER FACE dataset** (32,203 images, 393,703 labeled face annotations spanning extreme variation in scale, pose, occlusion, and illumination).

**Training loss:**

```
L_total = L_cls + λ₁·L_bbox + λ₂·L_landmark
```

- `L_cls` = Binary cross-entropy for face/background classification
- `L_bbox` = DIoU loss (Distance-IoU) for bounding box regression
- `L_landmark` = L1 smooth loss for 5 landmark locations
- `λ₁, λ₂` = balancing weights

**DIoU Loss (used for bounding box regression):**  
Standard IoU loss has a flat gradient when boxes don't overlap at all. DIoU adds a penalty term based on the distance between box centers:

```
DIoU = 1 - IoU + ρ²(b, b_gt) / c²
```

Where `ρ` = Euclidean distance between box centers, `c` = diagonal of the smallest enclosing box. This gives meaningful gradients even for non-overlapping boxes and faster convergence.

### Inference Speed on Pi 4

With OpenCV DNN on Pi 4 CPU (4× Cortex-A72 @ 1.8 GHz):
- **640×480 input:** ~25–50 ms per frame (~20–40 fps ceiling)
- **Actually runs at:** ~12–15 fps effective detection rate (due to Python overhead and multi-threading)

YuNet is one of the few face detectors that achieves near-real-time speed on ARM CPUs without hardware acceleration.

---

## 7. Non-Maximum Suppression (NMS)

### The Problem

A face detector with an FPN produces predictions at **every spatial location** of every pyramid level. For a 640×480 input with 3 pyramid levels of sizes (80×60), (40×30), (20×15):

```
Total prediction locations = 80×60 + 40×30 + 20×15 = 4,800 + 1,200 + 300 = 6,300
```

Most of these predict background (low confidence score). Of those that predict a face, many overlapping locations near the same face all "see" the face and predict it independently, producing dozens of overlapping boxes for a single face. NMS collapses these to one clean detection.

### Intersection over Union (IoU)

The key metric NMS uses to measure box overlap:

```
IoU(A, B) = Area(A ∩ B) / Area(A ∪ B)
```

Where `A ∩ B` is the intersection (overlap) and `A ∪ B` is the union (combined area).

```
Area(A ∩ B):
  x_left   = max(A.x1, B.x1)
  y_top    = max(A.y1, B.y1)
  x_right  = min(A.x2, B.x2)
  y_bottom = min(A.y2, B.y2)
  
  if x_right < x_left or y_bottom < y_top:
      Area = 0  (no overlap)
  else:
      Area = (x_right - x_left) × (y_bottom - y_top)

Area(A ∪ B) = Area(A) + Area(B) - Area(A ∩ B)

IoU = Area(A ∩ B) / Area(A ∪ B)
```

IoU ranges from 0 (no overlap) to 1.0 (perfect overlap / identical boxes).

### The NMS Algorithm

```
Input:  B = list of all boxes with confidence scores
        threshold = 0.3 (nms_threshold in YuNet config)
Output: S = list of surviving boxes

1. Sort B by confidence score, descending
2. S = []
3. While B is not empty:
   a. Take box b* with highest score from B
   b. Add b* to S
   c. Remove b* from B
   d. For each remaining box bᵢ in B:
      - If IoU(b*, bᵢ) > threshold:
          Remove bᵢ from B  (suppress as duplicate)
4. Return S
```

**`nms_threshold = 0.3`** means: if two boxes overlap by more than 30% of their union area, they're considered to be detecting the same face. The lower-confidence one is discarded.

**Effect of threshold value:**
- **Lower threshold (0.1–0.2):** Very aggressive suppression — even slightly overlapping boxes are removed. Risk of suppressing legitimately distinct close-together faces.
- **Higher threshold (0.5–0.7):** Lenient — many overlapping boxes survive, producing cluttered detections. Risk of reporting 3–4 boxes per face.
- **0.3** is a standard choice for face detection, where faces rarely overlap and clean single-detection output is desired.

### Soft-NMS (Not Used Here, But Important Theory)

Classic NMS is hard: it either keeps or deletes a box. **Soft-NMS** instead decays the score of overlapping boxes:

```
score(bᵢ) ← score(bᵢ) × (1 - IoU(b*, bᵢ))
```

This allows boxes with moderate overlap to survive with reduced scores rather than being deleted outright — useful in crowd scenes where faces legitimately overlap.

---

## 8. Facial Landmark Detection

### What Are Landmarks?

Facial landmarks are **semantic keypoints** at anatomically defined locations on a face:
- Left eye center / right eye center
- Nose tip
- Left mouth corner / right mouth corner

YuNet detects **5 landmarks** simultaneously with the bounding box, output as part of the same detection head (no separate processing step).

### Why These 5 Points?

These 5 points form the minimal set needed for **3D pose estimation** and **affine alignment**:
- 2 eye centers define the rotation angle (face tilt)
- Nose tip defines the approximate face center depth relative to mouth
- 2 mouth corners define the lower face width

More landmarks (68-point models, 98-point models) give higher-fidelity geometry but are overkill for alignment correction — 5 points are sufficient to compute a similarity transform (rotation + scale + translation) that normalizes most pose variation.

### How Landmarks Are Regressed

In the YuNet head, landmark positions are predicted as **offsets from the detection center**:

```
lx_i = center_x + Δx_i × stride
ly_i = center_y + Δy_i × stride
```

Where `Δx_i, Δy_i` are the network's predictions for landmark `i`'s offset from the anchor center. This is trained with a smooth L1 (Huber) loss:

```
SmoothL1(x) = { 0.5 × x²      if |x| < 1
               { |x| - 0.5    if |x| ≥ 1
```

The Huber loss is less sensitive to outliers than L2 (squared error) — occasionally mislabeled or ambiguous landmark annotations don't catastrophically distort training.

---

## 9. Affine Transformations & Face Alignment

### Why Alignment Is the Most Important Preprocessing Step

Face recognition networks are trained on **aligned faces** — faces where the eyes are always at fixed positions. The training process assumes this normalization. If you feed an unaligned (tilted, scaled, shifted) face crop to the recognizer, it outputs a completely different 128-D vector than an aligned version of the same face, causing recognition failure.

**Empirical impact:** Recognition accuracy drops from ~95% on aligned faces to ~60–70% on unaligned faces for typical real-world variation. Alignment is not optional.

### Similarity Transform

The alignment used by SFace's `alignCrop` is a **similarity transform** — a restricted affine transform that preserves angles and ratios (no shearing or independent x/y scaling):

```
[x']   [a  -b  tx] [x]
[y'] = [b   a  ty] [y]
[1 ]   [0   0   1] [1]
```

With 4 degrees of freedom: `a, b, tx, ty`.
- Rotation angle: `θ = atan2(b, a)`
- Scale: `s = √(a² + b²)`
- Translation: `(tx, ty)`

This is solved as a **least-squares problem**: given the detected landmark positions `{(lx_i, ly_i)}` and the target positions `{(tx_i, ty_i)}` in the 112×112 template, find the transform matrix `M` that minimizes:

```
min_M Σᵢ ||M·[lx_i, ly_i, 1]ᵀ - [tx_i, ty_i]ᵀ||²
```

The **target template positions** for 5 landmarks in 112×112 output (learned from the SFace training procedure):

| Landmark | Target X | Target Y |
|----------|----------|----------|
| Right eye | 38.3 | 51.7 |
| Left eye | 73.5 | 51.7 |
| Nose | 56.0 | 71.7 |
| Right mouth | 41.6 | 92.4 |
| Left mouth | 70.8 | 92.4 |

### Warp Affine

Once the transform matrix `M` (2×3) is computed, OpenCV applies it via:

```
output(x', y') = input(M⁻¹ · [x', y', 1]ᵀ)
```

For each pixel in the 112×112 output, compute the corresponding source location in the input frame and sample it (with bilinear interpolation for sub-pixel positions).

**Bilinear interpolation:** When the inverse-mapped source coordinate is not an integer pixel, the value is computed as a weighted average of the 4 nearest pixels:

```
I(x+Δx, y+Δy) ≈ (1-Δx)(1-Δy)·I(x,y)   + Δx·(1-Δy)·I(x+1,y)
               + (1-Δx)·Δy·I(x,y+1) + Δx·Δy·I(x+1,y+1)
```

---

## 10. Face Embeddings — The Geometry of Identity

### Embedding Space Intuition

A face recognition network maps every face image to a point in an N-dimensional vector space (N=128 for SFace). The training process **shapes this space** so that:

- All images of the same person cluster tightly together (small intra-class distance)
- Images of different people are far apart (large inter-class distance)

Once this space is shaped correctly, recognition becomes simple geometric nearest-neighbor lookup.

### Why 128 Dimensions?

There's no theoretically derived "correct" dimensionality. Empirically:
- **Too few dimensions (8–32):** Cannot capture enough variation to distinguish large populations
- **Too many dimensions (512–4096):** More storage and compute, diminishing returns in accuracy, risk of overfitting
- **128 dimensions:** Empirically found (since FaceNet, 2015) to be a practical sweet spot — sufficient capacity for millions-scale face databases with fast comparison

The 128-D space is often called a **hypersphere** because the vectors are L2-normalized (unit length), constraining all embeddings to lie on the surface of a 128-dimensional unit ball.

### L2 Normalization

```
v̂ = v / ||v||₂    where ||v||₂ = √(Σᵢ vᵢ²)
```

After L2 normalization:
- `||v̂||₂ = 1` exactly
- All embeddings lie on the unit hypersphere
- **Cosine similarity simplifies to dot product** (since `cos(θ) = v̂₁·v̂₂ / (||v̂₁|| ||v̂₂||) = v̂₁·v̂₂` when both are unit vectors)

### Why L2 Normalize?

**Scale invariance:** Without normalization, two photos of the same person in different lighting would produce vectors of different magnitudes. The direction (angle) carries the identity information; the magnitude carries brightness/contrast information. L2 normalization discards magnitude and retains direction — extracting only identity.

---

## 11. SFace — Face Recognition Model

### Overview

SFace (Sigmoid-Constrained Hypersphere Loss, Zhong & Deng, 2021) is a compact yet high-accuracy face recognition CNN. It builds on insights from ArcFace and SphereFace but introduces a novel loss function that is easier to optimize and generalizes better.

### Architecture — MobileFaceNet Base

SFace uses a **MobileFaceNet** backbone — a MobileNet variant specifically tuned for face recognition:

```
Input: 112×112×3 (aligned face, RGB)
│
├── Conv 3×3, stride 1 → 112×112×64
├── Depthwise separable block, stride 2 → 56×56×64
├── Depthwise separable block, stride 2 → 28×28×128
├── Depthwise separable block, stride 2 → 14×14×128
├── Depthwise separable block, stride 2 → 7×7×128
├── Conv 1×1 → 7×7×512
├── Depthwise Conv 7×7 (full kernel = global aggregation) → 1×1×512
├── Conv 1×1 → 1×1×128    [the 128-D pre-embedding]
│
└── BN → L2 normalize → 128-D unit vector
```

The **7×7 depthwise conv** at the end is a critical design choice — using the full 7×7 spatial extent as the kernel (same size as the feature map) aggregates global spatial information without losing detail through premature global average pooling.

**Total parameters: ~1 million** — extremely compact for a face recognition system. Commercial systems use models with 30–100M parameters, but SFace achieves ~90%+ accuracy on LFW (Labeled Faces in the Wild) benchmark.

### The Face Recognition Problem Formally

Given:
- A **query** face embedding `q ∈ ℝ¹²⁸`
- A **gallery** of known face embeddings `{g₁, g₂, ..., gₙ}` with labels `{y₁, y₂, ..., yₙ}`

**Recognition:** Find the gallery entry with maximum similarity to the query, accept if similarity > threshold:

```
ŷ = argmax_i cos(q, gᵢ)

if cos(q, g_ŷ) > τ:
    accept: identity = y_ŷ
else:
    reject: UNKNOWN
```

In this system: `τ = SIMILARITY_THRESHOLD = 0.39`

### Why a Low Threshold?

The threshold `τ` controls the **operating point** on the ROC curve (Receiver Operating Characteristic):
- **Higher τ** → fewer false positives (fewer unknowns matched to known people) but more false negatives (more known people called UNKNOWN)
- **Lower τ** → more false positives but fewer false negatives

The system uses `τ = 0.39` (lower than typical ~0.5) because:
1. False negatives (known family member treated as unknown and triggering alarm) are more disruptive than false positives (unknown person scoring a borderline match)
2. The **voting system** (`MIN_MATCH_COUNT = 2`) compensates for false positives — a single borderline match across 5 stored embeddings doesn't trigger recognition

---

## 12. Loss Functions in Face Recognition

Understanding the loss function is essential to understanding why embeddings have the geometric properties they do.

### 12.1 Softmax Loss (Baseline)

Standard multi-class classification:

```
L_softmax = -log( e^(W_yᵢᵀ·xᵢ + b_yᵢ) / Σⱼ e^(Wⱼᵀ·xᵢ + bⱼ) )
```

Where `W_yᵢ` is the weight vector for the correct class. This **does not** explicitly enforce that embeddings for the same person cluster tightly or that different persons are far apart — it only requires that the linear classifier can correctly assign training identities. Embeddings can still be relatively loose.

### 12.2 Triplet Loss (FaceNet)

Used by Google's FaceNet (2015). For each training sample, a **triplet** `(anchor, positive, negative)` is selected:
- **Anchor:** reference face of person A
- **Positive:** different photo of person A (same identity)
- **Negative:** photo of person B (different identity)

```
L_triplet = max(0, ||f(anchor) - f(positive)||² - ||f(anchor) - f(negative)||² + margin)
```

This directly pushes anchor-positive distance below anchor-negative distance by at least `margin`. While powerful, it requires **hard triplet mining** (finding the most informative triplets) which is computationally expensive.

### 12.3 ArcFace Loss (State of the Art)

ArcFace (Deng et al., 2019) adds an **angular margin** `m` to the softmax loss in the embedding space:

```
L_arcface = -log( e^(s·cos(θ_yᵢ + m)) / (e^(s·cos(θ_yᵢ + m)) + Σⱼ≠yᵢ e^(s·cos(θⱼ)) ) )
```

Where:
- `θ_yᵢ` = angle between embedding `xᵢ` and class weight `W_yᵢ`
- `m` = angular margin (typically 0.5 radians = ~28.6°)
- `s` = feature scale (typically 64)

By penalizing correct classifications that aren't yet `m` radians away from the decision boundary, ArcFace forces all faces of a person to cluster within a tight angular region on the hypersphere, with clear angular separation between different identities.

**Geometric interpretation:** On the unit hypersphere, each person's embeddings must lie within a spherical cap of angular radius `θ_class - m`, and different persons' caps must not overlap.

### 12.4 SFace Loss — Sigmoid-Constrained Hypersphere

SFace proposes a novel formulation that avoids a key problem with ArcFace: **the fixed angular margin is the same for all pairs**, but face appearance varies enormously (some pairs of same-person photos are very similar; others from extreme angles are very different).

**SFace introduces adaptive margins** controlled by sigmoid functions:

```
L_sface = -log( σ(s·(cos(θ_yᵢ) - t_pos)) / 
                (σ(s·(cos(θ_yᵢ) - t_pos)) + Σⱼ≠yᵢ σ(s·(t_neg - cos(θⱼ)))) )
```

Where:
- `t_pos` = positive threshold (embeddings of same person should score above this)
- `t_neg` = negative threshold (embeddings of different people should score below this)
- `σ(·)` = sigmoid function providing smooth, bounded gradients

**Key property:** The sigmoid prevents **gradient vanishing** that occurs with ArcFace when easy training samples (very correct or very wrong) produce near-zero gradients. The sigmoid keeps gradients non-zero throughout training, leading to faster convergence and better generalization on small datasets — important for embedded deployment scenarios where you can't assume millions of training identities.

---

## 13. Cosine Similarity & Distance Metrics

### Cosine Similarity Derivation

For two unit vectors `u, v ∈ ℝ¹²⁸` (both L2-normalized):

```
cos(θ) = (u · v) / (||u|| · ||v||) = u · v    [since ||u|| = ||v|| = 1]

u · v = Σᵢ₌₁¹²⁸ uᵢ · vᵢ
```

The result is the **cosine of the angle θ** between the two vectors in 128-D space.

```
cos(θ) = 1.0   → θ = 0°    → identical vectors (same person, same photo)
cos(θ) = 0.9   → θ = 26°   → very similar (same person, different photos)
cos(θ) = 0.5   → θ = 60°   → moderate similarity (borderline)
cos(θ) = 0.0   → θ = 90°   → orthogonal (completely unrelated)
cos(θ) = -0.5  → θ = 120°  → anti-correlated (rare for face embeddings)
```

### Why Cosine Over Euclidean Distance?

**Euclidean distance:**
```
d_euclidean(u, v) = ||u - v||₂ = √(Σᵢ (uᵢ - vᵢ)²)
```

On L2-normalized vectors (unit hypersphere), Euclidean distance and cosine similarity are **monotonically related**:

```
||u - v||² = ||u||² - 2(u·v) + ||v||² = 2 - 2cos(θ) = 2(1 - cos(θ))
```

So for unit vectors, minimizing Euclidean distance is equivalent to maximizing cosine similarity. They give the same ranking of nearest neighbors.

**Why prefer cosine?**
- Cosine similarity is bounded to [-1, 1], making threshold selection intuitive
- Euclidean distance depends on vector magnitude (scale), which is removed by L2 normalization anyway
- Cosine captures **directional** similarity — the actual geometric quantity that face recognition embeddings are trained to represent
- For non-normalized vectors (if normalization were omitted), cosine is more robust: a photo with high contrast (larger magnitude vector) would have larger Euclidean distance to everything vs. a dim photo (smaller magnitude), even if they're the same person

### The THRESHOLD = 0.39 — What It Means Geometrically

A threshold of 0.39 corresponds to:
```
θ = arccos(0.39) ≈ 67°
```

Any two face vectors within **67° of each other** on the 128-D unit hypersphere are considered potential matches. This is a relatively wide cone — large enough to accommodate significant pose, lighting, and expression variation within a single person's photos.

For reference, typical values from SFace paper on LFW benchmark:
- Same-person pairs: average cosine similarity ≈ 0.60–0.85
- Different-person pairs: average cosine similarity ≈ 0.10–0.30
- Equal Error Rate (EER) threshold: ≈ 0.35–0.45

The chosen 0.39 sits right at the EER operating point — equal false accept rate and false reject rate on the benchmark dataset.

---

## 14. k-Nearest Neighbor Voting

### The Recognition as k-NN

The multi-embedding voting system in this project is a direct implementation of **k-Nearest Neighbor (k-NN) classification** applied to the face embedding space.

**Formal definition:**

Given:
- Query embedding `q`
- Training set `T = {(gᵢ, yᵢ)}` where `gᵢ` are gallery embeddings and `yᵢ` are identity labels
- Threshold `τ = 0.39`
- Minimum votes `k = 2`

**Classification rule:**

```
1. Compute similarities: sᵢ = cos(q, gᵢ) for all i
2. Filter:  C = {(gᵢ, yᵢ) : sᵢ ≥ τ}   (threshold-filtered neighbors)
3. Vote:    v(y) = |{(gᵢ, yᵢ) ∈ C : yᵢ = y}| for each unique y
4. Decide:  ŷ = argmax_y v(y)
5. Accept if v(ŷ) ≥ k, else UNKNOWN
```

### Why Not Just Take the Single Best Match?

**Problem with 1-NN:** A single stored embedding might happen to be close to a query from a different person due to:
- A training photo taken at an unusual angle
- The enrollment photo having an artifact (glasses, partial occlusion)
- Two people genuinely having similar facial geometry

With only 1 vote required, any single "lucky" similarity spike triggers a false recognition.

**With k=2 votes (out of up to 5 stored embeddings per person):** At least 2 of the 5 representations of a known person must independently corroborate the match. This is statistically much more reliable — the probability of 2 independent false matches by chance is much smaller than 1 false match.

### The Mean Embedding

```python
known_features.append(np.mean(person_features, axis=0))
```

The mean of N embedding vectors:
```
μ = (1/N) Σᵢ fᵢ
```

In 128-D space, this mean vector represents the **centroid** of all training embeddings for that person — a kind of "average face" in embedding space. It has the property of being **closest to all individual embeddings** in the mean-squared sense, making it a robust representative.

However, note that the mean of unit vectors is **not itself a unit vector** (its norm is < 1). For proper use in cosine similarity, it should be re-normalized:
```
μ̂ = μ / ||μ||₂
```

The current code stores the raw mean (not re-normalized) — this slightly reduces the geometric purity of the comparison but works acceptably in practice because the individual training embeddings for one person are tightly clustered (their mean is close to unit norm).

---

## 15. Gaussian Blur — Signal Processing Theory

### The Gaussian Function

The 2D Gaussian function:

```
G(x, y) = (1 / (2πσ²)) · exp(-(x² + y²) / (2σ²))
```

Where `σ` (sigma) controls the spread. Larger σ → wider blur.

For a discrete 5×5 kernel with `σ = 1.0`:

```
K ≈ (1/273) ×
⎡ 1   4   7   4   1 ⎤
⎢ 4  16  26  16   4 ⎥
⎢ 7  26  41  26   7 ⎥
⎢ 4  16  26  16   4 ⎥
⎣ 1   4   7   4   1 ⎦
```

The center has the highest weight (41/273 ≈ 15%) and weights decay smoothly with distance. The sum of all weights = 1.0 (the kernel is normalized), preserving average image brightness.

### Why Gaussian Blur Removes Noise

Camera sensor noise (photon shot noise, thermal noise) is approximately **additive white Gaussian noise (AWGN)**:

```
I_measured(x, y) = I_true(x, y) + η(x, y)   where η ~ N(0, σ_noise²)
```

Noise samples at different pixels are **independent** (white noise). When we apply a Gaussian blur (weighted averaging of neighboring pixels), the signal (spatially correlated) averages constructively, while the noise (spatially uncorrelated) averages destructively:

**Signal after blur:** `I_true_blurred ≈ I_true * G` — smoothed version of true signal (slightly blurred edges)  
**Noise after blur:** `σ_noise_blurred = σ_noise × ||G||_F / √N` — noise standard deviation is **reduced** by roughly `1/√N` where N is the effective kernel support

For a 5×5 kernel (25 pixels contributing), noise standard deviation is reduced by approximately:
```
σ_noise_blurred ≈ σ_noise / √(some_effective_N) ≈ σ_noise / 4–5
```

This is why blurring before frame differencing dramatically reduces false motion detections from sensor noise.

### Gaussian Blur as a Low-Pass Filter

In the frequency domain (via Fourier transform), Gaussian blur is a **Gaussian low-pass filter**:
- **Low frequencies** (large-scale structures, faces, furniture) → pass through with high attenuation
- **High frequencies** (pixel-to-pixel noise, sharp edges, texture details) → strongly attenuated

The Fourier transform of a Gaussian is another Gaussian:
```
G(σ) ---FFT--→ G(1/σ)
```
Larger spatial σ → narrower frequency-domain Gaussian → passes fewer high frequencies → more aggressive smoothing.

This frequency-domain interpretation explains why Gaussian blur is the optimal noise-reducing filter for AWGN: it maximally attenuates the high-frequency noise while minimally distorting the low-frequency signal content.

---

## 16. Frame Differencing & Motion Detection Theory

### Temporal Differencing

Frame differencing exploits **temporal redundancy** — in a static scene, consecutive frames are nearly identical. Any significant difference must be due to:
- Motion of objects in the scene
- Illumination changes (lights switching, shadows moving)
- Camera motion (not applicable here — fixed mount)

**Absolute frame difference:**
```
D(x, y, t) = |I(x, y, t) - I(x, y, t-1)|
```

This produces a **residual image** where moving regions are bright and static regions are dark.

### Why Absolute Difference Instead of Signed Difference?

Signed difference `I(t) - I(t-1)` would be positive where the scene brightened (object moved into position) and negative where it darkened (object moved away). Both represent motion. Taking the absolute value combines both into a single positive motion magnitude map.

### Pixel Change Threshold — Noise Floor Analysis

After Gaussian blur, any remaining per-pixel variation in a static scene is primarily:
- **Sensor thermal noise:** ~2–4 intensity units (8-bit scale)
- **ISP processing noise:** ~1–3 intensity units
- **JPEG-style blocking artifacts:** not applicable (raw frames)
- **Total noise floor:** approximately **±5–8 intensity units**

The threshold at **25** provides a **noise margin** of approximately 3–5× the noise standard deviation:
```
Margin = 25 / 5 = 5σ
```
At 5σ above the noise mean, the probability of a noise-only pixel exceeding the threshold is:
```
P(noise > 25) = P(N(0,5) > 25) ≈ 3.4 × 10⁻⁷
```

With 6,912 pixels in the downscaled frame, expected false-positive motion pixels per frame from noise alone:
```
Expected = 6,912 × 3.4×10⁻⁷ ≈ 0.002 pixels per frame
```

Far below the `MOTION_THRESHOLD = 500` — noise alone almost never triggers motion detection.

### The `MOTION_THRESHOLD = 500` — Statistical Interpretation

At 96×72 resolution, 500 pixels = **7.2% of the frame** must show significant change. This corresponds to approximately:
- A person of average size at moderate distance occupying ~5–15% of the frame
- Any moving object large enough to be a genuine security concern

Smaller perturbations (waving hand at distance, small animal) would not reach this threshold.

### Limitations of Simple Frame Differencing

**Aperture problem:** Slow-moving large objects (person creeping slowly) might produce differential values below the threshold if the movement per frame is smaller than the noise floor. At 30 fps, a person moving at 0.01 m/frame (= 0.3 m/s = walking speed) shifts a face by approximately 5–10 pixels in the 96×72 downscaled frame — well above the threshold for normal walking.

**Double-counting:** When a person moves, they leave a "ghost" at their previous position and appear at the new position. Both regions show as motion. The motion mask has **two activated regions** per moving object, not one. This doesn't matter here (motion detection is binary — either motion or not), but is important for applications that need to track motion regions.

**Illumination changes:** A sudden light switch or sun emerging from clouds could activate many pixels simultaneously. The `MOTION_COOLDOWN = 3.0s` helps here — transient illumination events don't sustain motion detection for 3 seconds, so the subsequent face detection would find no face and the system returns to idle.

---

## 17. Thresholding & Binarization

### Global Thresholding

```python
_, thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)
```

For each pixel in the difference image `delta`:
```
thresh(x, y) = { 255  if delta(x, y) > 25
               { 0    otherwise
```

This converts the **grayscale motion magnitude image** (values 0–255) into a **binary mask** (values 0 or 255) where 255 indicates "significant change" and 0 indicates "no change."

### Otsu's Method (Alternative, More Sophisticated)

The hardcoded threshold of 25 works for this specific hardware setup but is not adaptive. **Otsu's thresholding** automatically finds the optimal threshold by maximizing **inter-class variance**:

```
σ²_between(t) = ω₀(t)·ω₁(t)·[μ₀(t) - μ₁(t)]²
```

Where:
- `ω₀(t)` = fraction of pixels below threshold `t`
- `ω₁(t)` = fraction of pixels above threshold `t`
- `μ₀(t)` = mean intensity of pixels below `t`
- `μ₁(t)` = mean intensity of pixels above `t`

The optimal threshold maximizes separation between the two classes (background pixels vs. motion pixels) in the histogram. Otsu's method is adaptive to scene content and lighting conditions, but requires computing the histogram first (slight overhead). For a fixed camera in fixed lighting, a hardcoded threshold is acceptable and faster.

### `cv2.countNonZero`

```python
changed = cv2.countNonZero(thresh)
```

Counts pixels with value > 0 in the binary mask — the number of pixels that exceeded the motion threshold. This is a single O(N) pass over the image and is essentially free computationally.

---

## 18. ONNX & Model Inference Engines

### ONNX — Open Neural Network Exchange

ONNX is an **open standard for representing machine learning models** as a computation graph. It was developed by Microsoft and Facebook (Meta) in 2017 to enable models trained in one framework (PyTorch, TensorFlow, Caffe2) to be deployed in any runtime that supports the standard.

**ONNX model structure:**
```
ONNX Model
├── Graph (directed acyclic computation graph)
│   ├── Nodes (operators: Conv, BN, ReLU, Add, Reshape, ...)
│   ├── Edges (tensors: data flowing between nodes)
│   ├── Initializers (weight tensors, stored as binary blobs)
│   └── Metadata (input/output names, shapes, data types)
└── Opset version (which set of operators is used)
```

### OpenCV DNN Module

OpenCV's DNN module is an inference engine capable of loading ONNX models and executing them. It supports multiple **backends** (compute engines) and **targets** (hardware):

| Backend | Target | Use case |
|---------|--------|----------|
| `DNN_BACKEND_OPENCV` | `DNN_TARGET_CPU` | Default — pure C++ BLAS on ARM CPU |
| `DNN_BACKEND_CUDA` | `DNN_TARGET_CUDA` | NVIDIA GPU acceleration |
| `DNN_BACKEND_OPENCV` | `DNN_TARGET_OPENCL` | GPU via OpenCL (works on some ARM GPUs) |
| `DNN_BACKEND_INFERENCE_ENGINE` | various | Intel OpenVINO (best for Intel hardware) |

In this system: **CPU backend only** (Pi 4 has no NVIDIA GPU). The CPU backend uses **OpenBLAS** or **ARM Compute Library** (if installed) for matrix multiplication, which is the most computationally intensive operation in every convolutional layer.

### Quantization (Why It Matters for Pi Deployment)

The YuNet and SFace models are loaded as **float32** (32-bit floating point). Each weight is 4 bytes. Post-training **quantization** to **int8** (8-bit integer) would:
- Reduce model size by 4×
- Increase inference speed by 2–4× on ARM CPUs that have SIMD int8 instructions (Cortex-A72 has NEON which supports int8)
- Minor accuracy degradation (~0.5–1% on benchmark)

The `.onnx` files used here are not quantized — this is a potential optimization for faster real-time performance.

### Memory Layout — NCHW vs NHWC

Neural networks store tensors in different memory orders:
- **NCHW** (Batch, Channels, Height, Width): PyTorch default, CUDA-optimized
- **NHWC** (Batch, Height, Width, Channels): TensorFlow default, ARM NEON-optimized

OpenCV DNN uses **NCHW** internally. When you pass a BGR image (stored as NHWC by NumPy), OpenCV's `blobFromImage()` (used internally by `detect()`) automatically transposes to NCHW and applies normalization:

```
blob[0, c, h, w] = (image[h, w, c] - mean[c]) × scalefactor
```

For YuNet and SFace, mean = [0, 0, 0] and scalefactor = 1/255.0 (normalizes to 0–1 range), matching the preprocessing used during training.

---

## 19. Multi-Threading Theory for Real-Time Pipelines

### The Producer-Consumer Pattern

The camera capture (producer) and DNN inference (consumer) run at different rates:
- Camera: 30 fps (33 ms per frame) — **fast producer**
- DNN inference: ~6 fps (150 ms per frame) — **slow consumer**

Without buffering, either:
- The producer blocks waiting for the consumer (display drops to 6 fps), or
- The consumer blocks waiting for the producer (frames are processed in batches — high latency)

**Queue-based decoupling:**

```
[Camera thread] →→→ [Queue, size=1] →→→ [DNN thread]
```

The queue decouples production rate from consumption rate. With `maxsize=1` and forced eviction on full:
```python
if queue.full():
    queue.get_nowait()   # discard stale frame
queue.put_nowait(frame)  # add newest frame
```

The consumer always processes the **most recently produced frame** when it becomes available. Stale frames (produced while the consumer was busy) are discarded. This minimizes **end-to-end latency** at the cost of **frame utilization** (some frames are never processed).

### Python Global Interpreter Lock (GIL)

CPython (the standard Python interpreter) uses a **Global Interpreter Lock** — a mutex that allows only one thread to execute Python bytecode at any moment. This prevents true parallel execution of Python code across multiple CPU cores.

**Does this break the threading model?**  
Not in practice, for three reasons:

1. **I/O operations release the GIL:** `time.sleep()`, `input()`, `Queue.get()` (when blocking), file reads — all release the GIL, allowing other threads to run.

2. **C extension code releases the GIL:** OpenCV's DNN inference runs in compiled C++ with `Py_BEGIN_ALLOW_THREADS` / `Py_END_ALLOW_THREADS` blocks, explicitly releasing the GIL during the computation-intensive forward pass. The Pi's 4 cores can all be active during DNN inference.

3. **True parallelism where it matters:** The camera capture (C-level DMA), ISP processing (hardware), DNN inference (C++), and Python orchestration (GIL-bound) can overlap concurrently.

### Thread Safety Analysis

**`Queue` class:** Python's `queue.Queue` is **fully thread-safe** — it uses an internal lock to ensure that `put()` and `get()` operations are atomic. No external synchronization is needed.

**`threading.Event` (`_shutdown`):** Also thread-safe — `set()` and `is_set()` are atomic.

**`GPIO.output()` / `GPIO.input()`:** The RPi.GPIO library uses a **file lock** on `/dev/gpiomem` internally — multiple threads can safely call GPIO functions concurrently. The benign race between button thread and prompt thread both calling `stm_low()` is handled by GPIO's internal atomicity.

**NumPy arrays passed to threads:** The `frame.copy()` when submitting to the face processor is critical. Without it, the main loop might overwrite the frame buffer before the DNN thread finishes reading it — a **data race** that would corrupt inference results. The copy creates an independent snapshot.

### Daemon Threads

```python
Thread(target=_fn, daemon=True)
```

A **daemon thread** in Python is one that does not prevent the process from exiting. When all non-daemon threads finish (or the main thread exits), daemon threads are **immediately killed** — they don't get to finish their current work.

This is appropriate for:
- Background monitors (button polling) — losing one poll at exit is harmless
- Image savers — losing one save at exit is acceptable (no in-flight save is worth preventing clean shutdown)
- Prompt threads — no point waiting for user input if the program is exiting

Non-daemon threads (like a database commit thread) should **not** be daemon threads — you need them to finish before exiting.

---

## 20. Full Algorithm Interaction Map

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│ MATHEMATICAL FOUNDATIONS                                                          │
│                                                                                  │
│  Discrete 2D Convolution          Cosine Similarity           Affine Transform  │
│  (I * K)[x,y] = ΣΣ I[x-i,y-j]·K[i,j]    cos(θ)=u·v/‖u‖‖v‖    M·p = p'       │
│            │                                    │                    │            │
│            ▼                                    ▼                    ▼            │
└─────────────────────────────────────────────────────────────────────────────────-┘
              │                                    │                    │
              ▼                                    ▼                    ▼
┌─────────────────────┐              ┌──────────────────────┐  ┌───────────────────┐
│  CNN Building Blocks│              │  Embedding Space     │  │  Face Alignment   │
│  · Conv layers      │              │  · 128-D hypersphere │  │  · 5 landmarks    │
│  · Batch Norm       │              │  · L2 normalization  │  │  · Least-squares  │
│  · ReLU activation  │              │  · Tight clustering  │  │    similarity     │
│  · Pooling          │              │    per identity      │  │    transform      │
│  · Depthwise sep.   │              └──────────┬───────────┘  └────────┬──────────┘
└──────────┬──────────┘                         │                        │
           │                                    │                        │
           ▼                                    ▼                        ▼
┌───────────────────────────────┐  ┌──────────────────────┐  ┌───────────────────────┐
│  YuNet Face Detector          │  │  SFace Recognizer     │  │  alignCrop()          │
│  · Depthwise sep. backbone    │  │  · MobileFaceNet base │  │  Rotate + scale +    │
│  · Feature Pyramid Network    │  │  · SFace loss trained │  │  translate face      │
│  · Anchor-free detection head │  │  · 128-D unit vector  │  │  to 112×112 template │
│  · 5 landmark regression      │  │  output per face      │  └───────────┬───────────┘
│  · DIoU + Huber losses        │  └──────────┬───────────┘              │
└──────────┬────────────────────┘             │                           │
           │                                  └───────────────────────────┘
           ▼                                                │
┌─────────────────────────┐                               ▼
│  NMS                    │              ┌────────────────────────────────┐
│  · IoU calculation      │              │  k-NN Voting                   │
│  · Sort by confidence   │              │  · Compare vs all stored       │
│  · Greedy suppression   │              │    embeddings                  │
│  · threshold=0.3        │              │  · Count votes ≥ τ = 0.39      │
└──────────┬──────────────┘              │  · Accept if votes ≥ 2         │
           │                             └──────────────┬─────────────────┘
           │                                            │
           ▼                                            ▼
┌────────────────────────────────────────────────────────────────────────────────┐
│  DETECTION PIPELINE (real-time, threaded)                                      │
│                                                                                 │
│  Camera (MIPI CSI) → ISP → BGR frame                                          │
│          │                                                                      │
│          ▼ every frame                                                          │
│  [Gaussian Blur (5×5)] → [Frame Difference (absdiff)] → [Threshold (25)]      │
│                                                 │                               │
│          ┌──────────────────────────────────────┘                               │
│          │ if countNonZero(thresh) ≥ 500                                        │
│          ▼ every 5th frame                                                      │
│  [YuNet detect] → [NMS] → face_boxes + landmarks                               │
│          │                                                                      │
│          ▼ per face                                                             │
│  [alignCrop] → [SFace feature] → [Cosine similarity × N] → [k-NN vote]        │
│          │                                                                      │
│          ▼                                                                      │
│  FAMILY → display green box                                                    │
│  THREAT → immediate GPIO HIGH → STM32 → Buzzer                                │
│  UNKNOWN → 3s timer → GPIO HIGH → STM32 → Buzzer                              │
│                                                                                 │
│  SILENCE ← Button (BCM18, active-low, 50ms poll, edge-detected)               │
│          ← Terminal input ('yes', blocking I/O in daemon thread)               │
└────────────────────────────────────────────────────────────────────────────────┘
```

---

## Summary Table — All Algorithms at a Glance

| Algorithm | Type | Where Used | Key Parameter | Computational Cost |
|-----------|------|-----------|---------------|-------------------|
| Bilinear resize | Signal processing | Motion detection | `fx=0.15` | O(H·W) — trivial |
| Grayscale (ITU-R BT.601) | Color space math | Motion detection | Coefficients 0.114/0.587/0.299 | O(H·W) — trivial |
| Gaussian blur | Convolution / low-pass filter | Motion detection | 5×5 kernel | O(H·W·K²) — trivial at 96×72 |
| Absolute frame differencing | Temporal signal processing | Motion detection | threshold=25 | O(H·W) — trivial |
| Global thresholding | Binarization | Motion detection | value=25 | O(H·W) — trivial |
| Depthwise sep. convolution | Neural network op | YuNet, SFace | K=3×3 | ~8–9× cheaper than standard conv |
| Feature Pyramid Network | Multi-scale feature extraction | YuNet | 3 pyramid levels | Negligible over backbone |
| Anchor-free detection head | Regression + classification | YuNet | — | Small fraction of total FLOPs |
| Non-Maximum Suppression | Deduplication | YuNet output | IoU threshold=0.3 | O(N² log N) — N small |
| Affine transform (alignCrop) | Geometric normalization | Pre-SFace | 5-point similarity transform | O(H·W) — fast |
| Bilinear interpolation | Image warping | alignCrop | — | Included in warpAffine |
| SFace CNN forward pass | Deep inference | Face recognition | 128-D output | ~50–150 ms on Pi 4 |
| L2 normalization | Vector normalization | SFace output | unit sphere | O(D=128) — trivial |
| Cosine similarity | Metric | k-NN comparison | τ=0.39 | O(D·N) per face |
| k-NN voting | Classification | Recognition decision | k=2, τ=0.39 | O(D·N·K_faces) |
| Mean embedding | Statistical aggregation | Enrollment | up to 4 images per person | O(D·N_images) |

---

*This document covers the complete theoretical underpinning of every computational step in the threat detection pipeline — from raw photon capture to buzzer activation.*

*References: YuNet (Yu et al. 2021), SFace (Zhong & Deng 2021), ArcFace (Deng et al. 2019), FPN (Lin et al. 2017), MobileNet (Howard et al. 2017), FaceNet (Schroff et al. 2015), OpenCV DNN documentation.*
