# Viva Preparation Guide
## Real-Time Face-Based Threat Detection System
### Raspberry Pi 4 · YuNet · SFace · OpenCV · STM32 · GPIO

> **How to use this guide:** Every question is followed by a concise answer you can speak aloud, then a deeper background section for when the examiner probes further. Read the concise answer first — memorise it. Read the background to handle follow-ups confidently.

---

## Table of Contents

1. [Project Overview Questions](#1-project-overview-questions)
2. [Hardware & Electronics Questions](#2-hardware--electronics-questions)
3. [Computer Vision Pipeline Questions](#3-computer-vision-pipeline-questions)
4. [Motion Detection Questions](#4-motion-detection-questions)
5. [YuNet Face Detection Questions](#5-yunet-face-detection-questions)
6. [SFace Face Recognition Questions](#6-sface-face-recognition-questions)
7. [Deep Learning Theory Questions](#7-deep-learning-theory-questions)
8. [OpenCV & Software Questions](#8-opencv--software-questions)
9. [Multi-Threading & Real-Time Systems Questions](#9-multi-threading--real-time-systems-questions)
10. [GPIO & Embedded Communication Questions](#10-gpio--embedded-communication-questions)
11. [System Design & Tradeoff Questions](#11-system-design--tradeoff-questions)
12. [Accuracy, Evaluation & Limitations Questions](#12-accuracy-evaluation--limitations-questions)
13. [Possible Trick / Deep Theory Questions](#13-possible-trick--deep-theory-questions)
14. [Quick-Fire Definitions Glossary](#14-quick-fire-definitions-glossary)

---

## 1. Project Overview Questions

---

**Q1. In one sentence, what does your project do?**

**Answer:**
It is a real-time embedded security system that uses a Raspberry Pi 4 camera to detect motion, identify faces using two deep neural network models, classify them as family, threat, or unknown, and immediately signals an STM32 microcontroller via GPIO to activate a physical buzzer alarm.

---

**Q2. What problem does your project solve?**

**Answer:**
Traditional security cameras only record footage — they do not respond in real time. This system adds automated intelligence: it distinguishes between known safe persons, known threats, and unknown individuals, triggering a physical alert only when necessary. This reduces false alarms (known family members do not trigger the buzzer) and ensures faster response to genuine threats compared to passive recording systems.

---

**Q3. Why did you choose the Raspberry Pi 4 as your platform?**

**Answer:**
The Pi 4 has a quad-core Cortex-A72 ARM CPU capable of running OpenCV's DNN module for neural network inference without dedicated GPU hardware. It also has native CSI camera support for low-latency high-bandwidth capture, built-in GPIO pins for direct hardware interfacing with the STM32, runs Linux (enabling Python, OpenCV, and threading libraries), and is cost-effective (~$35–55). It is the most accessible platform that balances compute power, I/O capability, and community support for embedded vision projects.

---

**Q4. What are the three categories your system classifies a detected face into?**

**Answer:**
- **FAMILY** — a known, safe person enrolled in the `known_faces/` directory (any folder not named `intruder`)
- **THREAT** — a known dangerous person enrolled specifically in the `intruder/` subfolder
- **UNKNOWN** — a detected face that does not match any stored embedding above the similarity threshold

Each category triggers a different response: FAMILY shows a green box and no alarm; THREAT triggers an immediate alarm; UNKNOWN triggers an alarm after a 3-second confirmation timer.

---

**Q5. Walk me through the complete pipeline from camera frame to buzzer activation.**

**Answer:**
1. The Pi Camera captures a BGR888 frame at 640×480 via MIPI CSI-2 interface, processed by the onboard ISP
2. Every frame goes to the motion detector — it downsizes to 15%, converts to grayscale, applies Gaussian blur, computes absolute difference from the previous frame, and counts pixels above threshold 25
3. If motion pixel count ≥ 500, every 5th frame is submitted to the background face processor thread
4. YuNet DNN detects faces — outputs bounding boxes and 5 facial landmarks
5. SFace DNN aligns each face via affine transform, extracts a 128-D embedding
6. Cosine similarity is computed between the embedding and all stored known-person embeddings
7. A voting system requires ≥ 2 votes above threshold 0.39 to confirm identity
8. If THREAT: GPIO BCM16 goes HIGH immediately; if UNKNOWN: a 3-second presence timer triggers GPIO HIGH
9. 3.3V signal on BCM16 reaches STM32 PA0, firmware drives a transistor, buzzer sounds
10. Operator silences via button press (BCM18 active-low) or terminal input

---

## 2. Hardware & Electronics Questions

---

**Q6. What is MIPI CSI-2 and why is it used for the camera interface?**

**Answer:**
MIPI CSI-2 (Camera Serial Interface 2) is a high-speed serial interface standard from the MIPI Alliance designed specifically for connecting image sensors to application processors. It uses **differential signaling (D-PHY)** — data is transmitted as a voltage difference between paired wires rather than a single voltage vs ground. This makes it extremely resistant to electromagnetic noise. At up to 1 Gbps per lane with 2 data lanes, it delivers the bandwidth needed for 640×480 @ 30fps (≈26 MB/s of pixel data). It is far more suitable than USB or SPI for continuous high-speed image streaming with minimal CPU involvement — data flows via DMA directly into RAM.

---

**Q7. Why is the Pi's GPIO logic 3.3V and not 5V? What are the implications for connecting to STM32?**

**Answer:**
The Raspberry Pi 4 uses a Broadcom BCM2711 SoC manufactured on a 28nm process. Modern deep-submicron transistors use lower supply voltages (3.3V or lower) to reduce power consumption and prevent gate oxide breakdown. The GPIO I/O cells are designed for 3.3V logic. Connecting 5V directly to Pi GPIO would damage the SoC permanently.

For STM32 communication: most STM32 variants (F1, F4, L4 series) also operate at 3.3V logic, making direct connection safe. The Pi's HIGH output (~3.2V) exceeds the STM32 input HIGH threshold (V_IH ≥ 0.7 × VDD = 2.31V at 3.3V). If an STM32 running at 5V were used, a level shifter or voltage divider would be required.

---

**Q8. What is an internal pull-up resistor and why is it used on the button pin?**

**Answer:**
An internal pull-up resistor is a resistor (~50 kΩ on the BCM2711) connected inside the SoC between the GPIO pin and the 3.3V supply rail. When the button is open (not pressed), the pull-up holds the pin at 3.3V — reads as HIGH. When the button is pressed (shorting the pin to GND), current flows through the pull-up to GND, and the pin is held at 0V — reads as LOW. This is called active-low logic.

The pull-up eliminates the need for an external resistor and ensures the pin is never floating (undefined state). A floating input picks up stray capacitive coupling and electromagnetic interference, randomly reading HIGH or LOW — completely unreliable for edge detection.

---

**Q9. Why does the STM32 need a transistor to drive the buzzer? Why can't it connect directly?**

**Answer:**
STM32 GPIO output pins can source or sink a maximum of **25 mA** (some variants 8 mA). A magnetic or piezo buzzer typically requires **50–200 mA** at 5V to produce audible sound. Connecting the buzzer directly would exceed the GPIO's current rating, causing the output driver to overheat and permanently fail.

A small NPN transistor (e.g. 2N2222, BC547) is used as a **saturated switch**:
- Base resistor (~1kΩ) limits base current to a safe ~3mA from STM32
- With β (current gain) of ~100, collector current up to 300mA is available — more than enough for the buzzer
- When STM32 PA0 goes HIGH → transistor saturates → buzzer current flows
- When PA0 goes LOW → transistor cuts off → buzzer is electrically disconnected

---

**Q10. What is the purpose of `GPIO.output(STM_SIGNAL_PIN, GPIO.LOW)` immediately after `GPIO.setup()`?**

**Answer:**
After `GPIO.setup()` configures a pin as output, its state is **undefined** — it could be HIGH or LOW depending on the previous state of the SoC registers. If it happens to be HIGH, the STM32 would immediately see a threat signal and activate the buzzer during system boot, before any face detection has run. Explicitly driving it LOW immediately after setup ensures a clean, known, safe starting state. This is a critical practice in embedded systems — always initialize output pins to a safe state before any logic runs.

---

## 3. Computer Vision Pipeline Questions

---

**Q11. What is the BGR color format and why does OpenCV use it instead of RGB?**

**Answer:**
BGR means each pixel stores Blue, Green, Red channel bytes in that order in memory. RGB stores Red, Green, Blue. They contain identical information — just different byte ordering.

OpenCV uses BGR because of historical reasons: when OpenCV was first developed (early 2000s) for Windows, the Windows BITMAPINFOHEADER structure stored image data in BGR byte order (matching Intel's little-endian memory layout and Windows GDI conventions). OpenCV adopted this convention for compatibility and has maintained it ever since.

The practical implication: all OpenCV functions (imshow, imwrite, DNN preprocessing) expect BGR. The YuNet and SFace models were trained on RGB images, so the code converts BGR → RGB before feeding to the DNN for accurate recognition.

---

**Q12. What does the ISP (Image Signal Processor) do, and why does it matter?**

**Answer:**
The ISP is a dedicated hardware block inside the BCM2711 SoC that processes raw sensor data into usable image frames. It performs:
- **Demosaicing:** The camera sensor captures only one color per pixel (Bayer pattern: RGGB). The ISP reconstructs full RGB at every pixel by interpolating from neighboring pixels
- **Auto White Balance (AWB):** Adjusts R/G/B channel gains so white objects appear white under any lighting condition
- **Auto Exposure Control (AEC):** Adjusts shutter speed and gain to maintain target brightness as a feedback loop
- **Noise reduction:** Temporal and spatial filtering to suppress sensor noise
- **Gamma correction:** Applies a non-linear tone curve matching human visual perception

This runs entirely in hardware on dedicated silicon — the ARM CPU cores are completely free for Python code. Without the ISP, every frame would be raw Bayer mosaic data requiring CPU-side processing, consuming most of the Pi's compute budget before any face detection even begins.

---

**Q13. Why is there a `time.sleep(2)` after `picam2.start()`?**

**Answer:**
The AWB and AEC control loops inside the ISP need time to **converge** from their initial default values to the correct settings for the actual scene lighting. These are integrating feedback loops — they adjust incrementally each frame. On the first frame after startup, exposure and white balance may be severely wrong (all-white overexposed, or all-black underexposed, or strong color cast). At 30 fps, 2 seconds = 60 frames of convergence time — sufficient for both AWB and AEC to stabilize. Starting face detection before convergence would result in washed-out or incorrectly colored frames that the DNN models would struggle to accurately process.

---

## 4. Motion Detection Questions

---

**Q14. Why do you downsample the frame to 15% for motion detection?**

**Answer:**
At 640×480 (307,200 pixels), even simple operations take measurable time at 30 fps. At 15% scale — 96×72 (6,912 pixels) — the motion detection pipeline processes **44× fewer pixels**. The entire motion detection stage (resize + grayscale + blur + diff + threshold + count) completes in under 1 millisecond on the Pi 4. At full resolution it would take ~5–15 ms per frame, consuming 15–45% of the 33ms frame budget just for this cheap gate operation. Motion detection doesn't require fine spatial detail — whether a person is present or not is a coarse, low-frequency signal that is perfectly detectable at 96×72.

---

**Q15. Why apply Gaussian blur before frame differencing?**

**Answer:**
Camera sensors produce **additive white Gaussian noise** — random per-pixel intensity fluctuations of ±5–8 intensity units even in a completely static scene. Frame differencing amplifies this noise: the difference of two noisy frames has variance = 2× the single-frame noise variance.

Without blur, in a static scene approximately 10–30% of pixels in the downscaled frame might exceed the threshold of 25 intensity units purely from noise, resulting in constant false motion detections. Gaussian blur applies a low-pass filter that averages out pixel noise: noise is spatially uncorrelated (each pixel's noise is independent) so it averages destructively. Real motion is spatially correlated (a moving person changes many neighboring pixels in the same direction) so it survives averaging. After a 5×5 Gaussian blur, the noise standard deviation drops by roughly 4–5×, and false positives essentially disappear.

---

**Q16. What is the significance of `MOTION_THRESHOLD = 500`?**

**Answer:**
At 96×72 resolution (6,912 total pixels), 500 pixels = 7.2% of the frame. This represents the minimum fraction of the scene that must show significant change to conclude motion is happening. Practically:

- A person of average height at typical indoor security camera distance occupies approximately 10–30% of a 640×480 frame → after 15% scaling → 5–15% of pixels → generally above 500
- A leaf blowing, a small animal, or lighting flicker typically activates < 1–3% of pixels → below 500
- This threshold filters out environmental noise while ensuring any person-sized movement is detected

It is intentionally conservative: better to occasionally miss a very slow-moving person (who generates < 7.2% pixel change per frame) than to constantly run expensive DNN inference on static scenes.

---

**Q17. What is `MOTION_COOLDOWN = 3.0` and what problem does it solve?**

**Answer:**
After motion is no longer detected (changed pixel count drops below 500), the system stays in "MOTION ACTIVE" state for 3 additional seconds before returning to IDLE. This solves the **hysteresis problem**: a person who is present but momentarily still (pausing mid-movement) would cause the system to flip between MOTION and IDLE many times per second, constantly starting and stopping face detection. The 3-second cooldown ensures the system keeps running face detection for a short time after motion apparently stops — the person is almost certainly still there. It also handles the case where motion detection misses one or two frames due to slow movement or poor lighting.

---

## 5. YuNet Face Detection Questions

---

**Q18. What is YuNet and what makes it suitable for Raspberry Pi deployment?**

**Answer:**
YuNet is an ultra-lightweight anchor-free face detector developed by the OpenCV team (2021, updated 2023). It is designed specifically for real-time face detection on edge/embedded devices. Its suitability for Pi comes from:

1. **Tiny parameter count (~75,000)** — compared to 25 million for ResNet-50 or 138 million for VGG-16
2. **Depthwise separable convolutions** — ~8-9× fewer FLOPs than standard convolutions of equivalent capacity
3. **3-level Feature Pyramid** — detects faces at multiple scales in one forward pass without re-running the network at different resolutions
4. **Anchor-free design** — no complex anchor box matching during inference, simpler and faster post-processing
5. **ONNX format** — portable, runs on OpenCV's CPU backend using ARM NEON SIMD instructions

On Pi 4 CPU: ~25–50ms per detection at 640×480, enabling ~20–40 fps ceiling (actual system runs at ~6fps detection rate due to deliberate throttling every 5 frames).

---

**Q19. What is an anchor-free detector? How does YuNet detect faces without anchors?**

**Answer:**
Traditional detectors (SSD, RetinaFace) pre-tile the image with **anchor boxes** — hundreds or thousands of predefined bounding boxes of fixed aspect ratios and scales — and train the network to predict offsets from each anchor to the real face location. This requires carefully hand-tuning anchor sizes, creates massive class imbalance (99% of anchors are background), and requires complex anchor-matching logic during training.

YuNet is anchor-free: for each spatial location `(x, y)` on each feature pyramid level, the network directly predicts:
- `p_face` — probability that a face center is at this location (sigmoid output)
- `dx, dy` — offset from this location to the actual face center
- `dw, dh` — log-scale face width and height
- 10 values — x,y offsets for 5 facial landmarks

The bounding box is decoded simply as:
```
cx = x + dx × stride
w  = anchor_reference × exp(dw)
```

No anchor matching during inference. Faster post-processing, simpler training, and better generalization to unusual face sizes.

---

**Q20. What is Non-Maximum Suppression and why is it necessary?**

**Answer:**
When YuNet scans a 640×480 image with a 3-level feature pyramid, it generates predictions at thousands of spatial locations. For a single face, dozens of nearby locations all "see" the face and each independently predict a slightly different bounding box with different confidence scores. Without NMS, the output would be a dense cluster of overlapping boxes all claiming to detect the same face.

NMS resolves this by:
1. Sorting all candidate boxes by confidence score (highest first)
2. Taking the highest-confidence box as a confirmed detection
3. Computing IoU (Intersection over Union) between this box and all remaining candidates
4. Suppressing (deleting) any candidate with IoU > 0.3 (the nms_threshold) — they are detecting the same face
5. Repeating with the next highest-confidence remaining box

IoU = Area of Overlap / Area of Union. At threshold 0.3: two boxes overlapping by more than 30% of their combined area are considered duplicates of the same detection.

---

**Q21. What are the 5 facial landmarks YuNet detects and why are they important?**

**Answer:**
The 5 landmarks are:
1. Right eye center
2. Left eye center
3. Nose tip
4. Right mouth corner
5. Left mouth corner

They are important primarily for **face alignment** before recognition. SFace (the recognition model) was trained on faces where eyes are at fixed positions in a 112×112 crop. Real-world faces appear at different angles (tilted, rotated), distances, and positions in the frame. Using the 5 landmark positions, an affine similarity transform is computed that rotates, scales, and translates the face region so eyes always land at the same fixed pixel coordinates in the 112×112 crop. Without this alignment, the same person's face at different angles produces wildly different 128-D embeddings, causing recognition failure.

---

**Q22. What is a Feature Pyramid Network and why does YuNet use one?**

**Answer:**
Faces appear at wildly different sizes in camera frames — someone 2 meters away might have a 30×30 pixel face; someone 0.5 meters away might have a 200×200 pixel face. A single-scale detector struggles with this range.

A Feature Pyramid Network (FPN) builds a multi-scale feature pyramid inside the network itself. During the forward pass, the backbone produces feature maps at multiple resolutions (e.g., 80×60, 40×30, 20×15 for a 640×480 input). The FPN adds a top-down pathway with lateral connections:

```
Deep features (semantic, low-res) flow upward via upsampling
Shallow features (spatial detail, high-res) receive merged information via lateral add
```

The result is that every pyramid level has both high spatial resolution AND high semantic content. Small faces are detected at high-resolution pyramid levels; large faces at low-resolution levels. Crucially, this costs almost no additional computation compared to running the backbone once — the pyramid is built by reusing already-computed feature maps.

---

## 6. SFace Face Recognition Questions

---

**Q23. What does SFace output and how is it used for recognition?**

**Answer:**
SFace takes a 112×112 aligned face image and outputs a **128-dimensional floating-point vector** (embedding). This vector is L2-normalized — it has unit length (magnitude = 1.0). The vector encodes the geometric identity of the face in an abstract mathematical space where:
- Different photos of the same person produce vectors that are close together (high cosine similarity, ~0.6–0.9)
- Photos of different people produce vectors that are far apart (low cosine similarity, ~0.1–0.3)

For recognition, this query vector is compared against all stored vectors (loaded from the pickle cache) using cosine similarity. A voting system counts how many stored vectors for each known person score above the threshold 0.39. If a person gets ≥ 2 votes, they are recognized.

---

**Q24. What is cosine similarity? Why use it instead of Euclidean distance?**

**Answer:**
Cosine similarity measures the **angle** between two vectors regardless of their magnitude:

```
cos(θ) = (A · B) / (‖A‖ × ‖B‖)
```

Since SFace outputs L2-normalized vectors (‖A‖ = ‖B‖ = 1), this simplifies to just the dot product: `A · B`.

Result: 1.0 = identical direction (same person), 0.0 = perpendicular (unrelated), -1.0 = opposite.

Why not Euclidean distance?
- Euclidean distance is sensitive to vector magnitude (scale). A photo taken in bright lighting might produce a larger-magnitude vector than one in dim lighting, inflating Euclidean distances even for the same person.
- L2 normalization removes magnitude — only direction remains. Cosine similarity on unit vectors captures exactly what the network was trained to encode: directional identity.
- For unit vectors, Euclidean distance and cosine similarity are mathematically equivalent in ranking (minimizing one is equivalent to maximizing the other), so the choice is mainly about interpretability. Cosine gives a clean [-1, 1] range with intuitive threshold selection.

---

**Q25. What is the significance of the threshold `SIMILARITY_THRESHOLD = 0.39`?**

**Answer:**
0.39 corresponds geometrically to an angle of `arccos(0.39) ≈ 67°` on the 128-D unit hypersphere. Any two face embeddings within 67° of each other are considered potential matches.

In SFace's benchmark evaluation on the LFW (Labeled Faces in the Wild) dataset:
- Same-person pairs score approximately 0.60–0.85 average cosine similarity
- Different-person pairs score approximately 0.10–0.30 average cosine similarity
- The **Equal Error Rate (EER)** — where false accept rate equals false reject rate — occurs at approximately 0.35–0.45

So 0.39 is deliberately set near the EER point. It is intentionally lower than a "strict" threshold (0.5+) because:
1. False negatives (known family member treated as unknown and triggering false alarm) are worse than false positives
2. The voting system (≥2 votes required) compensates for the lower threshold by demanding multiple corroborating matches

---

**Q26. What is face alignment and why is it critical?**

**Answer:**
Face alignment is the process of geometrically normalizing a detected face so that anatomical landmarks (eyes, nose, mouth) appear at standardized positions in the cropped image. It uses the 5 landmarks from YuNet to compute a similarity transform (rotation + scale + translation) that maps the detected landmark positions to fixed target positions in a 112×112 pixel template.

It is critical because SFace was trained exclusively on aligned faces. The network has learned to associate specific pixel regions with specific facial features — in an aligned face, the left eye is always around pixel (38, 51) and the right eye around (73, 51). If you feed a face rotated 30° without alignment, the eye regions are now in completely different pixel positions — the network has never been trained on such input and outputs a meaningless, arbitrary embedding. Experiments show recognition accuracy drops from ~95% on aligned faces to ~60–70% on unaligned faces for typical head pose variation.

---

**Q27. What is the voting system and why is it used instead of a simple threshold?**

**Answer:**
During enrollment, up to 5 embeddings are stored per person: 1 mean embedding (average of all training photos) and up to 4 individual photo embeddings. During recognition, the query is compared against all stored embeddings for all people. For each person, the system counts how many of their stored embeddings score above 0.39 (votes). Recognition is only confirmed if `votes ≥ MIN_MATCH_COUNT = 2`.

Why not just take the single highest match?

A single stored embedding might be close to a query from a different person due to: an unusual angle in the training photo, partial face similarity between two people, or a training image artifact (glasses, occlusion). With only 1 vote required, any such coincidental similarity spike causes false recognition.

With k=2 required: at least 2 of the 5 independent representations must independently agree. The probability of 2 independent coincidental matches is the square of the probability of 1 — much smaller. This is a direct implementation of **k-Nearest Neighbor majority voting** — a standard machine learning classification strategy.

---

## 7. Deep Learning Theory Questions

---

**Q28. What is a convolutional neural network? Why is it used for face detection and recognition?**

**Answer:**
A Convolutional Neural Network (CNN) is a deep learning architecture that uses learnable convolutional filters to extract hierarchical features from images. Key properties that make it ideal for vision:

1. **Spatial invariance:** A filter that detects a vertical edge detects it everywhere in the image — you don't pre-specify where to look
2. **Hierarchical features:** Early layers detect simple patterns (edges, colors); middle layers detect parts (eyes, nose); deep layers detect complex patterns (whole faces, identities)
3. **Parameter sharing:** The same filter weights are applied everywhere — dramatically fewer parameters than fully connected networks on image data
4. **Translation equivariance:** If a face moves 10 pixels right, the feature maps shift 10 pixels right — the network naturally handles faces at different positions

For faces specifically: the structural anatomy of human faces (two eyes above a nose above a mouth) is perfectly suited for hierarchical CNN feature learning. CNNs have dominated face detection and recognition benchmarks since AlexNet (2012).

---

**Q29. What is Batch Normalization and why is it important?**

**Answer:**
Batch Normalization (BN) normalizes the activations after each convolutional layer:

```
BN(x) = γ × (x - μ_B) / √(σ²_B + ε) + β
```

Where μ_B and σ²_B are the mean and variance of activations across the current training batch, and γ, β are learned scale and shift.

**Why it matters:**
- Without BN, as weights update during training, the distribution of inputs to each layer constantly shifts (internal covariate shift). Deeper layers must continuously re-adapt to changing input distributions, requiring very small learning rates and careful weight initialization.
- BN normalizes each layer's inputs to zero mean and unit variance, stabilizing the training dynamics
- This allows **10–100× higher learning rates**, dramatically faster convergence
- Acts as mild regularization (reduces overfitting)
- During inference, the training-time running statistics (μ, σ) are frozen — BN becomes a simple affine transformation that does not depend on the batch

---

**Q30. What are depthwise separable convolutions and what is their efficiency advantage?**

**Answer:**
Standard convolution applies `C_out` filters of size `K × K × C_in`, costing:
```
FLOPs = H × W × K² × C_in × C_out
```

Depthwise separable convolution splits this into two steps:

**Step 1 — Depthwise conv:** Apply one `K×K` filter per input channel independently (no cross-channel mixing):
```
FLOPs_DW = H × W × K² × C_in
```

**Step 2 — Pointwise conv:** Apply 1×1 convolutions to mix channels:
```
FLOPs_PW = H × W × C_in × C_out
```

**Efficiency ratio:**
```
(FLOPs_DW + FLOPs_PW) / FLOPs_standard = 1/C_out + 1/K²
```

For K=3, C_out=64: ratio ≈ 1/9 ≈ 11% — about **9× fewer FLOPs**. This is what enables YuNet and SFace to run in real time on a CPU without GPU acceleration.

---

**Q31. What loss function does SFace use and why is it better than standard softmax?**

**Answer:**
SFace uses **Sigmoid-Constrained Hypersphere Loss**:

```
L = -log( σ(s·(cos(θ_yi) - t_pos)) / 
          (σ(s·(cos(θ_yi) - t_pos)) + Σ_{j≠yi} σ(s·(t_neg - cos(θ_j)))) )
```

Where t_pos and t_neg are positive/negative thresholds, s is a scale factor, and σ is the sigmoid.

**Why better than softmax:**
- **Standard softmax** trains the network to classify training identities but does not explicitly enforce tight clustering or large inter-class separation in embedding space. Embeddings can be loosely arranged — acceptable for the training identities but poor for new unseen people at test time.
- **ArcFace** (a popular alternative) adds a fixed angular margin in softmax but the margin is the same for all pairs — ignores that some same-person pairs are naturally harder than others (extreme angles).
- **SFace's sigmoid constraints** use adaptive soft boundaries (t_pos, t_neg) — pairs above t_pos are treated as clearly same-person; pairs below t_neg as clearly different; the region between is a soft margin where gradient is strongest. The sigmoid prevents gradient vanishing that occurs with ArcFace for easy samples, leading to better generalization on small enrollment datasets.

---

**Q32. What is the embedding space? What does "unit hypersphere" mean?**

**Answer:**
The embedding space is a **128-dimensional Euclidean space** (ℝ¹²⁸) into which every face image is mapped by SFace. The training loss shapes this space so that the same person's faces cluster tightly together and different persons' faces are far apart.

**Unit hypersphere:** After L2 normalization, every embedding vector has magnitude exactly 1.0 (`‖v‖₂ = 1`). This constrains all embeddings to lie on the surface of a 128-dimensional sphere of radius 1 centered at the origin — the "unit hypersphere." In 3D space this would be the ordinary surface of a ball; in 128D it's the same concept generalized.

**Why constrain to the hypersphere?**
- Removes magnitude as a variable — only direction carries identity information
- Makes cosine similarity equivalent to the dot product (fast to compute)
- Puts all embeddings on equal footing — no embedding is "stronger" just because it was computed from a bright photo

---

## 8. OpenCV & Software Questions

---

**Q33. What is OpenCV and what roles does it play in your project?**

**Answer:**
OpenCV (Open Source Computer Vision Library) is a comprehensive C++ library with Python bindings covering image processing, computer vision, and deep learning inference. In this project it serves six distinct roles:

1. **DNN inference engine** — loads and runs both YuNet and SFace ONNX models on the CPU backend
2. **Face detection API** — `cv2.FaceDetectorYN` wraps YuNet, handles preprocessing, inference, NMS, and result decoding
3. **Face recognition API** — `cv2.FaceRecognizerSF` wraps SFace, performs alignCrop and cosine similarity matching
4. **Image processing** — all motion detection operations (resize, grayscale, blur, absdiff, threshold, countNonZero)
5. **Drawing/annotation** — bounding boxes, text labels, progress bars drawn directly on frames
6. **Display and file I/O** — `imshow()` for window display, `imwrite()` for JPEG saving

---

**Q34. What is ONNX format and why are models stored in it?**

**Answer:**
ONNX (Open Neural Network Exchange) is an open standard for representing trained machine learning models as a portable computation graph. The graph contains:
- **Nodes** — mathematical operators (Conv, BatchNorm, ReLU, Reshape, etc.)
- **Edges** — tensors (data flowing between nodes)
- **Initializers** — weight matrices stored as binary blobs
- **Metadata** — input/output names, shapes, data types

ONNX is framework-agnostic: a model trained in PyTorch can be exported to ONNX and deployed with TensorFlow, OpenCV DNN, ONNX Runtime, or TensorRT — without retraining. For this project: YuNet and SFace were originally trained in PyTorch/Caffe, exported to ONNX, and are loaded directly by OpenCV's DNN module — no framework installation needed, just OpenCV.

---

**Q35. What is a pickle file and why is it used to cache face encodings?**

**Answer:**
Python's `pickle` module serializes Python objects (any type — lists, NumPy arrays, dictionaries) into a binary file that can be saved to disk and reloaded later, perfectly reconstructing the original Python object.

The face encodings cache (`face_encodings_cache.pkl`) stores:
```python
{'features': [list of 128-D NumPy arrays],
 'names':     [list of person name strings],
 'categories': [list of 'FAMILY'/'THREAT' strings]}
```

**Why cache?** Building encodings requires running SFace forward pass on every training image — takes 2–10 seconds depending on the number of known persons. On every system startup, this would be slow and wasteful. With caching, encoding is done once; subsequent startups load the pre-computed vectors in milliseconds. The `r` key triggers a force-rebuild if new persons are added.

---

## 9. Multi-Threading & Real-Time Systems Questions

---

**Q36. Why is face processing done in a separate thread?**

**Answer:**
Face detection + recognition takes **100–300 ms per frame** on the Pi 4 CPU. If done synchronously in the main loop, the display frame rate would drop to 3–10 fps — the camera preview would be jerky and unresponsive to keyboard input. By running the DNN in a background thread:

- The main loop captures frames, runs motion detection, reads cached results, draws annotations, and calls `imshow()` — all fast operations maintaining smooth display at ~25–30 fps
- The background thread picks up frames asynchronously, processes them at ~4–6 fps (limited by DNN speed), and posts results to an output queue
- The main loop reads the latest available results from the output queue (non-blocking `get_nowait()`) — it displays slightly stale face labels (1–3 frames old) but the display remains smooth

This is the standard **producer-consumer threading pattern** used in all real-time vision systems.

---

**Q37. What is the Python GIL and does it affect your threading?**

**Answer:**
The Global Interpreter Lock (GIL) is a mutex in CPython (the standard Python interpreter) that allows only one thread to execute Python bytecode at a time. This prevents true parallel Python execution across CPU cores.

However, it does NOT break the threading model here for three reasons:

1. **I/O-bound operations release the GIL:** `time.sleep()`, `Queue.get()` (blocking), `input()`, file I/O — all release the GIL, allowing other threads to execute Python during these waits

2. **C extension code releases the GIL:** OpenCV's DNN forward pass (`detect()`, `feature()`) runs in compiled C++ code that explicitly releases the GIL during computation. The Pi's 4 Cortex-A72 cores can all be active simultaneously during DNN inference — true parallelism

3. **The bottleneck is compute, not Python:** The slow operation is neural network inference (C++, GIL released) — not Python bytecode (GIL held). The architecture is designed around this reality.

---

**Q38. Why does the input queue have `maxsize=1` with forced frame eviction?**

**Answer:**
The camera produces frames at 30 fps; the DNN consumes frames at ~6 fps. Without bounded queue size, unprocessed frames accumulate in memory until the Pi runs out of RAM (each 640×480 BGR frame = 900 KB; 100 queued frames = 90 MB).

`maxsize=1` limits the queue to 1 pending frame. When the DNN is busy and a new frame arrives:
```python
if queue.full():
    queue.get_nowait()  # discard the waiting (now stale) frame
queue.put_nowait(frame)  # put the newest frame
```

This implements **newest-frame-wins** semantics: the DNN always processes the most recently captured frame when it finishes. This minimizes **end-to-end detection latency** — from the moment a person enters the frame, their face is detected based on the most current image, not an image captured 5 seconds ago. The tradeoff: some frames are never processed (frame utilization is low), but for security detection, current state matters far more than historical completeness.

---

**Q39. What is a daemon thread? Why are your background threads daemon threads?**

**Answer:**
A daemon thread is a thread with `daemon=True` — it does not prevent the Python process from exiting. When all non-daemon threads finish (including the main thread), daemon threads are automatically killed without waiting for them to complete their current work.

The button monitor, prompt thread, and image saver threads are daemon threads because:
- They have no critical cleanup work — losing one button poll, one unfinished prompt, or one in-flight image save on exit is acceptable
- If they were non-daemon, the program would hang after the main loop exits, waiting for `input()` (which never returns without user input) or `time.sleep(0.05)` to complete
- Since the shutdown is handled by `_shutdown.set()` → threads check `_shutdown.is_set()` → exit cleanly, and daemon=True is just an additional safety net if a thread somehow misses the event

---

## 10. GPIO & Embedded Communication Questions

---

**Q40. Why is BCM pin numbering used instead of BOARD numbering?**

**Answer:**
`GPIO.BCM` numbering uses the Broadcom SoC's internal GPIO register numbers, which is what the BCM2711 datasheet and most Pi GPIO diagrams reference. `GPIO.BOARD` uses physical header pin positions.

BCM is preferred because:
- GPIO register numbers correspond directly to memory-mapped register addresses — useful for low-level documentation
- Most online Pi GPIO diagrams, tutorials, and tooling (e.g. WiringPi, gpiozero) reference BCM numbers
- It's consistent across Pi models (BCM16 is BCM16 on Pi 3 and Pi 4); BOARD numbers shift between models as the physical connector layout changes

The critical rule: you cannot mix BCM and BOARD in the same program. The code sets `GPIO.setmode(GPIO.BCM)` once at the start, and all subsequent `GPIO.setup()` and `GPIO.output()` calls use BCM numbers.

---

**Q41. Explain the button debounce mechanism in your code.**

**Answer:**
Mechanical pushbutton contacts are made of metal springs that physically bounce on contact — they open and close rapidly for 1–20 ms before settling. Without debouncing, a single button press would be read as 10–50 rapid press/release events.

This code uses **software time-based debounce via polling interval:**
```python
time.sleep(0.05)  # poll every 50 ms
```

By the time the next read occurs (50 ms later), the mechanical bounce has completely settled (bounce duration < 20 ms). The button state is now stable.

Additionally, the `button_was_pressed` flag implements **edge detection** — the action fires only once on the LOW transition (button newly pressed), not repeatedly while the button is held:
```python
if pressed and not button_was_pressed:
    stm_low()              # fires ONCE on press
    button_was_pressed = True
elif not pressed:
    button_was_pressed = False   # rearms for next press
```

---

**Q42. What happens if `GPIO.cleanup()` is not called on exit?**

**Answer:**
Without `GPIO.cleanup()`:
1. **GPIO pins remain in OUTPUT mode** configured from this run. On the next script execution, `GPIO.setup()` would print "RuntimeWarning: This channel is already in use" — while usually harmless, it indicates unexpected shared state
2. **BCM16 might remain HIGH** if the script crashed mid-alert — the STM32 would see a permanent HIGH signal and leave the buzzer on indefinitely until power is cycled
3. **The `/dev/gpiomem` file descriptor is not properly released** — repeated runs without cleanup can leak OS resources
4. **Safety:** Any GPIO OUTPUT pin left in HIGH state after program exit could supply unexpected current to connected hardware

`GPIO.cleanup()` resets all configured pins to INPUT mode with no pull resistors (high-impedance, safe state), and releases the memory mapping. It is always called in the `finally` block to ensure it runs even on crashes.

---

## 11. System Design & Tradeoff Questions

---

**Q43. Why does the unknown person alert wait 3 seconds but the threat alert fires immediately?**

**Answer:**
These represent two different threat models:

**THREAT (known dangerous person):** The system has a stored embedding for this person — recognition is based on multiple votes above a similarity threshold. False recognition of a complete stranger as a known threat person is statistically very unlikely given the voting system. When a known threat is confirmed, every second of delay increases danger. Immediate alert is justified.

**UNKNOWN (unrecognized face):** This fires for anyone not in the database — including legitimate visitors, delivery persons, neighbors, or anyone briefly walking past. An immediate alarm for every unrecognized face would be practically unusable (constant false alarms). The 3-second confirmation timer filters out:
- People briefly passing the camera field of view
- Faces partially in frame (angle recognition failure)
- Momentary misclassification on a difficult frame
Only someone who lingers in the camera view for 3+ seconds — consistent with loitering behavior — triggers the alarm.

---

**Q44. Why process only every 5th frame for face detection?**

**Answer:**
At 30 fps, submitting every frame to the face processor would flood the input queue — the DNN can only process ~6 fps. The queue's `maxsize=1` with forced eviction would simply discard 80% of frames anyway. `PROCESS_EVERY_N_FRAMES = 5` makes this explicit and controlled:

- Effective face detection rate: 30/5 = **6 fps**
- This is sufficient: a person moves at most ~15–30 pixels between frames at walking speed — face detection is stable at 6 fps
- Saves ~80% of the CPU overhead from the Python-side frame submission and queue operations (even though the DNN itself is the bottleneck, avoiding unnecessary thread synchronization overhead is good practice)
- Reduces heat output and power consumption — important for a device that runs continuously

---

**Q45. What is `SAVE_SCALE = 0.5` and why not save at full resolution?**

**Answer:**
Detected threat/unknown face images are saved at 50% of the display resolution (320×240 instead of 640×480). At 50% scale:
- JPEG file size: ~15–60 KB vs ~60–230 KB at full resolution
- Still retains sufficient detail for human visual verification (is this the same person?)
- JPEG compression at 320×240 is approximately **4× faster** than at 640×480 — reduces the time the async save thread holds the frame in memory
- On an SD card used as the Pi's storage medium, write speed is limited (~10–30 MB/s); smaller files reduce I/O time and SD card wear

The operator reviewing saved images for identification needs enough resolution to recognise a face — 320×240 is more than sufficient for this purpose. Saving at 4K would be wasteful with no practical benefit.

---

**Q46. What is the purpose of the `_shutdown` Event and why is it a `threading.Event` rather than a simple boolean?**

**Answer:**
`_shutdown` is a flag that signals all background threads to exit their loops cleanly. It is set (`_shutdown.set()`) in the `finally` block before GPIO cleanup.

**Why `threading.Event` over a plain `global bool`?**

1. **Thread safety:** `Event.set()` and `Event.is_set()` are atomic operations backed by an internal condition variable and mutex. A plain `global bool = True` assignment is technically atomic in CPython due to the GIL, but `threading.Event` is the semantically correct primitive — it works correctly even if the GIL is ever removed (as in Python 3.13's experimental free-threading mode)

2. **Blocking wait support:** `Event.wait(timeout)` allows a thread to block efficiently until the event is set, rather than polling. The button monitor thread uses `is_set()` with a 50ms sleep — but a future refactor could use `_shutdown.wait(0.05)` which is more efficient (wakes immediately on set rather than waiting for the sleep to expire)

3. **Clarity:** `_shutdown.is_set()` is more readable and self-documenting than a plain boolean named `should_exit`

---

## 12. Accuracy, Evaluation & Limitations Questions

---

**Q47. How do you evaluate the accuracy of your face recognition system?**

**Answer:**
Face recognition systems are evaluated on two key metrics:

**False Acceptance Rate (FAR):** Fraction of impostor pairs (different people) that are incorrectly matched. In this system: an unknown person being matched to a known family member.

**False Rejection Rate (FRR):** Fraction of genuine pairs (same person) that are incorrectly rejected. In this system: a known family member being called UNKNOWN and triggering the alarm.

**Equal Error Rate (EER):** The operating point where FAR = FRR. The SFace model achieves ~0.3–0.5% EER on the LFW benchmark. The threshold 0.39 is tuned near the EER point.

In practice, the enrollment set is small (few photos per person), so the effective accuracy depends heavily on enrollment quality — frontal, well-lit photos give much better accuracy than side-angle or dim photos.

---

**Q48. What are the main limitations of your system?**

**Answer:**

1. **Single GPIO bit communication:** The Pi can only tell the STM32 "alert active" or "not active" — no identity information is transmitted. Using UART would allow sending `THREAT:PersonName\n`
2. **Small enrollment set:** With 2–5 photos per person, the embedding coverage of each person's appearance space is limited. Extreme angles or unusual lighting not represented in training photos may cause false rejections
3. **CPU-only DNN inference:** ~6 fps effective detection rate. A Google Coral USB accelerator or NCNN optimization could achieve 30+ fps
4. **Fixed threshold:** `SIMILARITY_THRESHOLD = 0.39` is not adaptive to scene conditions (different lighting conditions affect embedding quality)
5. **SD card storage:** Continuous operation generates write load that degrades SD card lifespan over weeks/months
6. **No encryption on pickle cache:** The face encodings file could be tampered to spoof known persons
7. **Single camera:** No coverage of multiple angles or blind spots
8. **Motion detector lighting sensitivity:** Sudden illumination changes (headlights, clouds) can trigger motion detection and load the DNN unnecessarily

---

**Q49. How would you improve the system if you had more time?**

**Answer:**

1. **UART communication with STM32** for bidirectional messaging — send person name, receive acknowledgment
2. **INT8 quantization of YuNet and SFace** — reduce model size 4× and inference time 2–3× on ARM NEON
3. **Larger enrollment dataset per person** — capture 10–20 photos at different angles, lighting, expression
4. **Adaptive similarity threshold** — calibrate per-person based on enrollment set compactness
5. **Face tracking between detections** — use optical flow to maintain bounding boxes at 30fps without running DNN on every frame
6. **Encrypted encodings cache** — hash verification on load to detect tampering
7. **Web dashboard** — replace terminal `input()` with a local Flask/FastAPI dashboard accessible on the home network
8. **Multi-camera support** — additional Pi Cameras or USB cameras for wider coverage

---

## 13. Possible Trick / Deep Theory Questions

---

**Q50. The code does `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`. But OpenCV's imshow expects BGR. Doesn't this break the display?**

**Answer:**
This is a subtle but intentional decision. The Picamera2 is configured with `format: BGR888` and returns BGR arrays. The code converts to RGB immediately after capture.

The RGB frame is used for:
- YuNet detection (which processes it correctly as RGB)
- SFace recognition (trained on RGB, requires RGB for accurate embedding)
- Motion detection (grayscale conversion — channel order doesn't affect luminance value computed from OpenCV's COLOR_BGR2GRAY formula, which would be incorrect on RGB... actually this is a subtle bug — if the frame is RGB but OpenCV's cvtColor treats it as BGR, the luminance coefficients would be swapped: 0.114×R + 0.587×G + 0.299×B instead of correct ITU-R)
- `cv2.imshow()` — which expects BGR, so the displayed colors would be wrong (R and B channels swapped, giving an orange/cyan tint)

In practice, the human eye often doesn't notice subtle color errors in grayscale motion detection, and the face recognition may still work because the training data preprocessing matches the inference preprocessing. But strictly speaking, this is a color handling inconsistency that could be cleaned up.

---

**Q51. Why is the mean embedding stored separately from individual embeddings? Wouldn't just using individual embeddings be sufficient?**

**Answer:**
Both serve different purposes in the voting system:

**Mean embedding:** Represents the centroid of all training photos in embedding space — the "average face" for this person. It is the single most representative vector for the person's typical appearance. For someone walking in normal conditions, the query embedding should be close to this mean. It provides one guaranteed high-quality vote.

**Individual embeddings:** Capture edge-case appearances that get averaged away in the mean. If training photos include one photo with glasses and one without, the mean embedding is "between" these — it may not be particularly close to either extreme. An individual embedding from the "with glasses" photo will score high for a query showing the person wearing glasses.

Together: the mean handles normal conditions well; individual embeddings handle appearance variations that deviate from the average. The voting system benefits from both — the mean provides a stable anchor vote; individuals provide coverage of the appearance manifold.

**The subtle math issue:** The mean of unit vectors is not a unit vector — `‖mean‖ < 1`. Ideally it should be re-normalized to unit length before storing. The code does not do this, which slightly reduces the accuracy of cosine similarity for the mean embedding (since it computes `A·B / (‖A‖·‖B‖)` but treats ‖mean‖ as 1). In practice the error is small because tightly clustered embeddings (same person) produce a mean with ‖mean‖ close to 1.

---

**Q52. Could two different people have very similar face embeddings? What happens?**

**Answer:**
Yes — this is the **false acceptance problem** (impostor matching). In practice it can occur with:
- **Identical twins:** Genuinely very similar facial geometry → embeddings may differ by only ~0.05–0.10 cosine units — potentially both above the threshold
- **Very similar facial structure:** Some unrelated people share similar bone structure, creating embedding similarity ~0.35–0.45 (near the threshold)
- **Poor enrollment photos:** If the only training photo of person A is a side profile, their mean embedding may be closer to frontal-face strangers than to their own frontal-face queries

The voting system with `MIN_MATCH_COUNT = 2` partially mitigates this — all 5 stored embeddings of a person would need to simultaneously be close to the impostor's embedding. This is much less likely than a single close match.

For production security applications, a higher threshold (0.5–0.6) plus liveness detection (checking for eye blinks, depth, IR reflection pattern) would be necessary. This system is a prototype/learning project rather than a production security product.

---

**Q53. What would happen if you set `PROCESS_EVERY_N_FRAMES = 1`?**

**Answer:**
Every frame (30 fps) would be submitted to the face processor queue. Since the DNN can only process ~6 fps, the `maxsize=1` queue would immediately be full on the second frame. The submission code would:
```python
if queue.full():
    queue.get_nowait()  # discard the waiting frame
queue.put_nowait(frame)  # add current frame
```

So 29 out of every 30 frames would be silently discarded. The effective DNN processing rate would still be ~6 fps — identical to `PROCESS_EVERY_N_FRAMES = 5`. The difference: with `N=1`, there is more thread contention on the queue lock (30 lock acquisitions per second vs 6), more Python function call overhead, and slightly more CPU time spent on these queue operations. Setting `N=5` makes the intended behavior explicit and saves these marginal overheads.

---

## 14. Quick-Fire Definitions Glossary

These are single-sentence answers for rapid-fire questioning.

| Term | Definition |
|------|-----------|
| **CNN** | A neural network using learnable convolutional filters to extract hierarchical spatial features from images |
| **Embedding** | A dense low-dimensional vector representation that encodes semantic identity — similar inputs map to nearby vectors |
| **Cosine Similarity** | The dot product of two unit vectors; measures the angle between them in high-dimensional space (1.0 = identical, 0.0 = orthogonal) |
| **NMS** | Non-Maximum Suppression — algorithm that collapses overlapping bounding boxes to the single highest-confidence detection |
| **IoU** | Intersection over Union — ratio of overlapping area to total combined area of two bounding boxes |
| **Affine Transform** | A geometric transformation (rotation + scale + translation) that maps points from one coordinate system to another |
| **Feature Pyramid** | Multi-scale representation built inside a CNN by merging feature maps from different depth levels |
| **Depthwise Separable Conv** | Factored convolution (depthwise + pointwise) that achieves ~9× fewer FLOPs than standard convolution |
| **Batch Normalization** | Layer that normalizes activations to zero mean and unit variance per batch, stabilizing training |
| **Anchor-free detector** | A detector that predicts face center and size directly without matching to predefined anchor boxes |
| **ONNX** | Open Neural Network Exchange — portable model format enabling deployment across frameworks |
| **GIL** | Global Interpreter Lock — CPython mutex allowing only one thread to execute Python bytecode at a time |
| **Active-low logic** | A signaling convention where the active/asserted state corresponds to a LOW (0V) voltage level |
| **Pull-up resistor** | Resistor connecting a signal pin to VCC, holding it HIGH when undriven |
| **Debounce** | Filtering out rapid spurious transitions from mechanical switch bounce |
| **MIPI CSI-2** | Camera Serial Interface 2 — high-speed differential serial protocol for connecting image sensors to SoCs |
| **ISP** | Image Signal Processor — dedicated hardware that converts raw sensor Bayer data to processed color images |
| **Bayer Filter** | Color filter mosaic (RGGB) placed over image sensor pixels, with 50% green for luminance accuracy |
| **L2 Normalization** | Dividing a vector by its magnitude so it has unit length, constraining it to the unit hypersphere |
| **EER** | Equal Error Rate — the threshold where False Accept Rate equals False Reject Rate |
| **DNN** | Deep Neural Network — a neural network with many hidden layers |
| **NCHW** | Tensor layout (Batch, Channels, Height, Width) — PyTorch/CUDA convention used by OpenCV DNN |
| **Softmax** | Function converting logit vector to probability distribution (values sum to 1) |
| **ReLU** | Rectified Linear Unit — `max(0, x)` activation function, the most common non-linearity in CNNs |
| **Hypersphere** | N-dimensional generalization of a sphere — all points at unit distance from the origin |
| **k-NN** | k-Nearest Neighbor — classification by majority vote of k closest training examples |
| **SIMD/NEON** | Single Instruction Multiple Data — ARM CPU feature executing the same operation on 4+ data elements in parallel |
| **Daemon Thread** | A thread that is automatically killed when the main thread exits without waiting to complete |
| **Producer-Consumer** | Threading pattern where one thread generates data and another consumes it via a shared queue |
| **GPIO** | General Purpose Input/Output — configurable digital I/O pins on a microprocessor/SoC |

---

## Final Prep Tips

```
Before your viva:

1. Be able to DRAW the full pipeline on a whiteboard in under 2 minutes
   Camera → Motion → YuNet → SFace → GPIO → STM32 → Buzzer

2. Know these numbers cold:
   - 640×480 frame resolution
   - 15% resize for motion = 96×72
   - 5 facial landmarks
   - 128-D embedding dimension
   - Similarity threshold 0.39
   - Min votes = 2, max stored embeddings = 5
   - 3 seconds unknown confirmation timer
   - 3.3V Pi GPIO logic level
   - BCM pin 16 (alert), BCM pin 18 (button)
   - ~75K params (YuNet), ~1M params (SFace)

3. Be ready to explain WHY every design choice was made:
   "Why 0.39?" "Why 3 seconds?" "Why every 5th frame?"
   Every constant in the code has a reason — know it.

4. If you don't know something: say
   "My understanding is X, but I would verify that against the paper/datasheet"
   Never guess hardware specs or mathematics.
```

---

*Prepared from full source analysis of threat_detection.py*  
*Models: YuNet (2023), SFace (2021) | Platform: Raspberry Pi 4 + STM32 | Framework: OpenCV 4.x + RPi.GPIO*
