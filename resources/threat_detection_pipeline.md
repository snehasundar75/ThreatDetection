# Threat Detection System — Full Technical Pipeline Documentation

> **System:** Raspberry Pi 4 · Picamera2 · OpenCV DNN (YuNet + SFace) · RPi.GPIO · STM32 Alert  
> **Purpose:** Real-time face-based threat detection with hardware buzzer alerting  
> **Architecture:** Multi-threaded, multi-stage computer vision pipeline with GPIO inter-chip communication

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Hardware Architecture](#2-hardware-architecture)
3. [Stage 0 — Boot, Environment & GPIO Initialization](#3-stage-0--boot-environment--gpio-initialization)
4. [Stage 1 — Camera Capture (MIPI CSI-2)](#4-stage-1--camera-capture-mipi-csi-2)
5. [Stage 2 — Motion Detection (CPU Fast-Gate)](#5-stage-2--motion-detection-cpu-fast-gate)
6. [Stage 3 — Face Detection (YuNet DNN)](#6-stage-3--face-detection-yunet-dnn)
7. [Stage 4 — Face Recognition (SFace DNN)](#7-stage-4--face-recognition-sface-dnn)
8. [Stage 5 — STM32 GPIO Signaling](#8-stage-5--stm32-gpio-signaling)
9. [Stage 6 — Alert & Silence System](#9-stage-6--alert--silence-system)
10. [Stage 7 — Threading Model](#10-stage-7--threading-model)
11. [Stage 8 — Shutdown & Cleanup](#11-stage-8--shutdown--cleanup)
12. [Data Flow Summary](#12-data-flow-summary)
13. [Power & Electrical Considerations](#13-power--electrical-considerations)
14. [Known Limitations & Improvements](#14-known-limitations--improvements)

---

## 1. System Overview

This system is a **real-time embedded security camera** built on a Raspberry Pi 4. It uses a three-stage cascade to minimize CPU usage:

```
[Camera] → [Motion Gate] → [Face Detection] → [Face Recognition] → [GPIO Alert] → [STM32 Buzzer]
```

The key design philosophy is **computational frugality** — each stage is a filter that only passes work to the next, more expensive stage when necessary. Motion detection is dirt-cheap and blocks the expensive neural network from running on empty frames. Face detection only runs when motion is confirmed. Face recognition only runs when a face is detected.

A secondary design goal is **non-blocking UI** — the display runs at full frame rate regardless of how long the neural network takes, achieved through a dedicated background thread with a drop-newest-frame queue.

---

## 2. Hardware Architecture

### Component Map

| Component | Role | Interface |
|-----------|------|-----------|
| Raspberry Pi 4 | Main compute unit | — |
| Pi Camera Module | Image source | MIPI CSI-2 |
| BCM GPIO Pin 16 | Alert signal to STM32 | 3.3 V digital output |
| BCM GPIO Pin 18 | Silence button input | 3.3 V digital input (pull-up) |
| STM32 Microcontroller | Buzzer driver | GPIO input (PA0) |
| Buzzer | Audible alert | Driven via transistor from STM32 |
| Pushbutton | Silence input | Active-low, wired to GND |

### Schematic (Simplified)

```
Pi GPIO BCM16 ──────────────────────────── STM32 PA0
  (3.3V out)         [optional 330Ω]         (GPIO_IN / EXTI)
                                                   │
                                              STM32 PWM out
                                                   │
                                            NPN transistor base
                                                   │
                                     Collector ── Buzzer ── VCC (5V)
                                     Emitter  ── GND

Pi GPIO BCM18 ──── [Button] ──── GND
  (internal 50kΩ pull-up to 3.3V, active-low)
```

### Why a Transistor for the Buzzer?

STM32 GPIO output pins are rated for a maximum of **25 mA** source/sink. A typical piezo or magnetic buzzer draws **50–200 mA** at 5 V. Directly connecting the buzzer would destroy the STM32's output driver. A small NPN transistor (e.g. 2N2222, BC547) configured as a **saturated switch** solves this:
- Base current (~1–5 mA from STM32 pin) controls a much larger collector current (the buzzer load)
- When PA0 goes HIGH → base current flows → transistor saturates → buzzer current flows through collector
- When PA0 goes LOW → no base current → transistor cuts off → buzzer is disconnected from VCC

---

## 3. Stage 0 — Boot, Environment & GPIO Initialization

### Environment Variables

```python
os.environ["DISPLAY"] = ":0"
os.environ["QT_QPA_PLATFORM"] = "xcb"
```

These lines must be set **before** importing OpenCV. On a headless Raspberry Pi 4 running a desktop session over HDMI:
- `DISPLAY=:0` tells the X11 display server which display socket to use. Without this, `cv2.imshow()` has no target and crashes with "cannot open display"
- `QT_QPA_PLATFORM=xcb` forces OpenCV's Qt backend to use **XCB** (X protocol C binding), the modern replacement for Xlib. The Pi's default might attempt Wayland or a virtual framebuffer, both of which fail for real window rendering

### GPIO Mode Selection

```python
GPIO.setmode(GPIO.BCM)
```

The Pi exposes two numbering schemes for its 40-pin header:

| Mode | Meaning | Example: Physical Pin 36 |
|------|---------|--------------------------|
| `GPIO.BCM` | Broadcom SoC pin number | BCM 16 |
| `GPIO.BOARD` | Physical header position | Pin 36 |

`BCM` mode is used here because it maps directly to the SoC's internal register addresses, and it matches the pin numbers shown in most Pi GPIO diagrams and datasheets. Mixing modes in a project causes silent wiring errors.

### Pin Setup Details

```python
GPIO.setup(STM_SIGNAL_PIN, GPIO.OUT)          # BCM16 → output, starts LOW
GPIO.output(STM_SIGNAL_PIN, GPIO.LOW)
GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)  # BCM18 → input, pull-up
```

**BCM16 as output:**
- Initializing immediately to `GPIO.LOW` is critical — after `GPIO.setup()`, the pin state is **undefined** until you explicitly write to it. A floating output could momentarily appear HIGH to the STM32 and trigger a false alarm during boot.

**BCM18 as input with internal pull-up:**
- The Pi BCM2711 SoC has internal pull-up resistors of approximately **50 kΩ** connected to the 3.3 V rail
- When the button is open: `V_pin = 3.3V × (R_load / (R_pullup + R_load))` — with no load, `V_pin ≈ 3.3V` → reads HIGH
- When button is pressed (pin shorted to GND): current flows through pull-up to GND, pin is held at 0 V → reads LOW
- The 50 kΩ pull-up limits the short-circuit current to `3.3V / 50kΩ = 66 µA` — completely safe

---

## 4. Stage 1 — Camera Capture (MIPI CSI-2)

### Physical Interface — MIPI CSI-2 Protocol

The Raspberry Pi Camera Module connects via a **15-pin or 22-pin flat flex cable (FFC)** into the board's CSI (Camera Serial Interface) connector. CSI-2 is a MIPI Alliance standard designed for high-speed, low-power image sensor connectivity in mobile/embedded devices.

**Key CSI-2 characteristics:**
- **Differential signaling (D-PHY):** Data is transmitted as a voltage *difference* between two wires in a pair (e.g., D+ = +150 mV, D− = −150 mV → logical 1). This makes the signal nearly immune to common-mode noise from power supply ripple or nearby RF sources
- **Lane configuration:** The Pi Camera V2 uses 2 data lanes + 1 clock lane. Each lane can run at up to **1 Gbps**, giving a peak throughput of **2 Gbps** total
- **LP/HS modes:** CSI-2 uses a Low-Power (LP) state for control signaling and a High-Speed (HS) state for bulk pixel data transfer, automatically switching between them per frame

### Picamera2 & ISP Pipeline

```python
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "BGR888"},
    controls={"FrameRate": 30}
)
picam2.set_controls({"AwbEnable": True})
```

The raw data from the sensor is **not** what your Python code receives. Before it reaches Python, it passes through the Pi's **ISP (Image Signal Processor)** — a dedicated hardware block inside the BCM2711 SoC:

```
Sensor (Bayer RAW) → Demosaicing → Noise Reduction → AWB → AEC → Gamma → BGR888
```

- **Bayer RAW:** Camera sensors capture one color per pixel (R, G, G, or B in a mosaic pattern). The ISP reconstructs full RGB for each pixel via **demosaicing** (interpolation from neighboring pixels)
- **AWB (Auto White Balance):** Adjusts R/G/B channel gains so that a white object appears white under any lighting (tungsten, fluorescent, daylight). Enabled here with `AwbEnable: True`
- **AEC (Auto Exposure Control):** Adjusts shutter speed and analog gain to maintain a target brightness. Runs as a feedback control loop entirely in hardware
- **Gamma correction:** Applies a non-linear tone curve to match human vision perception

**Data bandwidth:**
`640 × 480 × 3 bytes/pixel × 30 fps = 27,648,000 bytes/sec ≈ 26.4 MB/s`

This data flows from the ISP directly into a Pi RAM buffer via **DMA (Direct Memory Access)** — the ARM CPU cores are not involved in the transfer at all, keeping them free for processing.

### The Color Format Curiosity

```python
# Config says BGR888 from camera
frame = picam2.capture_array()
frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # converts to RGB
```

This appears to convert BGR → RGB, but the face drawing code later uses OpenCV functions which expect BGR. The conversion ensures the frame is in the format the DNN models were trained on. The models (YuNet, SFace) were trained on RGB images; feeding BGR would subtly degrade accuracy because the model has learned "what a face looks like" in RGB color space. The `cv2.imshow()` call at the end handles the final display correctly regardless.

### The 2-Second Warm-Up Delay

```python
picam2.start()
time.sleep(2)
```

This is not optional. The AWB and AEC control loops need time to **converge** from their initial default values to the correct settings for the current scene. The ISP runs these as integrating feedback loops — on the first frame, exposure might be wildly wrong (all white or all black). Approximately 20–60 frames are needed for the loops to stabilize. At 30 fps, 2 seconds = 60 frames — just enough to guarantee stable image quality before detection begins.

---

## 5. Stage 2 — Motion Detection (CPU Fast-Gate)

### Why This Stage Exists

Running a neural network on every single frame at 30 fps would consume nearly 100% of the Pi 4's quad-core CPU and produce ~3–5 fps of actual display throughput. Motion detection acts as a **computationally cheap gate**: on a static scene with no intruder, the expensive DNN never runs at all.

### Processing Pipeline

```python
small = cv2.resize(frame, (0,0), fx=0.15, fy=0.15)   # 640×480 → 96×72
gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)        # 3 channels → 1
gray  = cv2.GaussianBlur(gray, (5,5), 0)               # noise suppression
delta = cv2.absdiff(self.prev_frame, gray)              # frame difference
_, thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)  # binarize
changed = cv2.countNonZero(thresh)                     # count motion pixels
```

**Step-by-step math:**

| Step | Pixels | Data size |
|------|--------|-----------|
| Original frame | 640×480 = 307,200 | 900 KB |
| After 15% resize | 96×72 = 6,912 | 6.8 KB |
| After grayscale | 6,912 | 6.8 KB |
| **Reduction factor** | **44×** | **132×** |

At 96×72 pixels, the entire motion detection stage completes in **< 1 ms** on the Pi 4.

**Gaussian Blur (5×5 kernel):**
Each output pixel is a weighted average of a 5×5 neighborhood of input pixels. The weights follow a Gaussian bell curve — center pixels contribute more than edge pixels. This smooths out high-frequency pixel-to-pixel noise (thermal noise, shot noise, compression artifacts) that would otherwise create thousands of false "motion" detections.

**`absdiff` + threshold at 25:**
- `absdiff` computes `|current - previous|` for every pixel
- The threshold at 25 (out of 255) sets a **noise floor** — pixel fluctuations smaller than ~10% of full scale are ignored. Only genuine scene changes (a person moving) produce differences above 25

**`MOTION_THRESHOLD = 500` pixels:**
At 96×72 (6,912 total pixels), 500 pixels = 7.2% of the frame must change. This prevents:
- A single pixel artifact from triggering detection
- Minor lighting fluctuations (a cloud passing over the sun) from triggering detection
- The shadow of a branch swaying from triggering detection

### State Machine

```
IDLE ──[changed ≥ 500]──→ MOTION ──[no motion for 3.0s]──→ IDLE
          ↑                                                      │
          └──────────────────────────────────────────────────────┘
```

The `MOTION_COOLDOWN = 3.0s` is deliberate hysteresis — it prevents rapid toggling between states when someone pauses, partially exits frame, or moves slowly. The system stays "active" for 3 seconds after the last detected movement.

---

## 6. Stage 3 — Face Detection (YuNet DNN)

### The Model — YuNet Architecture

YuNet is a **lightweight convolutional neural network** specifically designed for real-time face detection on resource-constrained devices. It was developed by the OpenCV team and published in 2023.

**Architecture highlights:**
- Uses **depthwise separable convolutions** (introduced in MobileNet) instead of standard convolutions. A standard 3×3×C_in convolution with C_out filters has `3×3×C_in×C_out` parameters. Depthwise separable replaces it with a `3×3×C_in` depthwise conv + `1×1×C_in×C_out` pointwise conv, reducing parameters and FLOPs by a factor of ~8–9×
- **Multi-scale feature pyramid:** Detects faces at different sizes by processing the image at multiple resolutions within the network
- **Anchor-free detection:** Unlike older face detectors that tile fixed anchor boxes across the image, YuNet predicts face centers directly, reducing hyperparameters and post-processing complexity

**ONNX format:**
The `.onnx` (Open Neural Network Exchange) file is a **hardware-agnostic model representation**. OpenCV's DNN module reads it and executes it on the Pi's CPU backend using its own optimized BLAS (Basic Linear Algebra Subprograms) routines. There is no GPU acceleration here — the Pi 4's VideoCore VI GPU does not support GPGPU compute via OpenCV.

### Detection Output Format

Each detected face returns a row of **15 floating-point values**:

```
[x, y, w, h,              ← bounding box (top-left corner + size)
 x_reye, y_reye,          ← right eye landmark
 x_leye, y_leye,          ← left eye landmark
 x_nose, y_nose,          ← nose tip
 x_rmou, y_rmou,          ← right mouth corner
 x_lmou, y_lmou,          ← left mouth corner
 confidence]              ← detection score (0.0–1.0)
```

The landmark extraction in `draw_face()` uses:
```python
for i in range(5):
    lx = int(face_box[4 + i*2])    # x coordinate of landmark i
    ly = int(face_box[4 + i*2 + 1]) # y coordinate of landmark i
```
This iterates over the 5 landmark pairs starting at index 4.

### NMS — Non-Maximum Suppression

When the detector scans an image, it generates many overlapping candidate boxes around each face. NMS is the algorithm that collapses them into one:

1. Sort all candidates by confidence score (highest first)
2. Take the highest-confidence box — it's a keeper
3. Calculate IoU (Intersection over Union) with all remaining boxes
4. Discard any box with IoU > `nms_threshold (0.3)` — they overlap too much with the keeper
5. Repeat from step 2 with remaining boxes

`nms_threshold=0.3` means two boxes that overlap by more than 30% of their union area are considered duplicates.

### `score_threshold=0.6`

The detector only returns faces it's at least 60% confident about. This eliminates:
- Poster faces in the background
- Shadows that resemble face outlines
- Partial faces at extreme angles

### Input Size Synchronization

```python
def set_input_size(self, w, h):
    self.detector.setInputSize((w, h))
```

YuNet is **not resolution-agnostic**. Its anchor grid and receptive field are calibrated to the input dimensions. If you change the frame size (e.g., for saving at a different resolution), you must update the detector's expected input size, otherwise face coordinates will be wrong.

---

## 7. Stage 4 — Face Recognition (SFace DNN)

### The Model — SFace Architecture

SFace (Sigmoid-constrained Hypersphere Loss) is a **face recognition CNN** that maps any face image to a **128-dimensional embedding vector** in a hyperspherical space. It was trained to satisfy two properties:

- **Intra-class compactness:** All photos of the same person map to nearby points in the 128-D space
- **Inter-class separability:** Photos of different people map to distant points

The model file is approximately **37 MB** and takes **50–150 ms** to process one face on the Pi 4.

### `alignCrop` — Why Alignment Is Critical

```python
aligned = self.recognizer.alignCrop(frame, face_box)
```

This function uses the 5 facial landmarks from YuNet to perform an **affine transformation**:
1. Calculate the target positions for the eye centers in a standard 112×112 template
2. Compute the affine matrix that maps the detected landmark positions to the template positions
3. Apply `cv2.warpAffine()` to rotate, scale, and translate the face region

**Without alignment:** A face tilted 20° produces a wildly different 128-D vector than the same face upright. The network learned features assuming eyes are always roughly horizontal. A tilted face literally looks like a different person to the network.

**After alignment:** The eyes are always at approximately (38.3, 51.7) and (73.5, 51.7) in the 112×112 output — the same position regardless of the face's original orientation or size in the frame.

### Feature Extraction

```python
feature = self.recognizer.feature(aligned)  # aligned 112×112 → 128-D vector
```

The output is a **unit-normalized 128-dimensional float32 vector** (L2 norm = 1.0). Each dimension captures some abstract geometric property of the face — not explicitly interpretable, but learned to be discriminative.

### Cosine Similarity Matching

```python
sim = self.recognizer.match(feat1, feat2, cv2.FaceRecognizerSF_FR_COSINE)
```

Cosine similarity between two unit vectors `A` and `B`:

```
similarity = A · B / (|A| × |B|)
```

Since both vectors are already unit-normalized (|A| = |B| = 1.0):

```
similarity = A · B  (just the dot product)
```

This ranges from **−1.0** (opposite directions, completely different) to **+1.0** (same direction, identical). In practice for real faces vs. known faces, values range from ~0.1 (different person) to ~0.9+ (same person).

**`SIMILARITY_THRESHOLD = 0.39`** is deliberately low. Many production systems use 0.5–0.6. The lower threshold:
- Catches more true positives (higher recall) — less likely to miss a known person
- Produces more false positives (lower precision) — more borderline matches
- Compensated by the **voting system** that requires `MIN_MATCH_COUNT = 2` votes

### Multi-Embedding Voting System

During the enrollment phase (`load_known_faces`), for each person with N training photos:

```python
known_features.append(np.mean(person_features, axis=0))  # 1 mean embedding
for feat in person_features[:4]:                          # up to 4 individual embeddings
    known_features.append(feat)
# Total: up to 5 embeddings per person
```

During recognition, the query face is compared against **all stored embeddings for all people**. For each person, votes are counted:

```python
person_votes.setdefault(pname, 0)
if sim >= SIMILARITY_THRESHOLD:
    person_votes[pname] += 1
```

Only if `votes ≥ 2` is the person declared a match. This implements a **k-Nearest Neighbor (k-NN) majority vote** — a single fluky high-similarity match against a stored embedding does not declare a match.

**Why store both mean and individual embeddings?**
- The **mean embedding** represents the person's average appearance (most lighting/angle variations averaged out)
- The **individual embeddings** capture extreme poses or lighting conditions that might be averaged away in the mean
- Together they provide better coverage of the person's appearance manifold in embedding space

### UNKNOWN Confirmation Timer

```python
UNKNOWN_CONFIRM_SECONDS = 3.0

if unknown_present:
    if unknown_first_seen is None:
        unknown_first_seen = current_time
    elapsed = current_time - unknown_first_seen
    if elapsed >= UNKNOWN_CONFIRM_SECONDS and not unknown_alerted:
        unknown_alerted = True
        ask_user_prompt("UNKNOWN", "UNKNOWN")
```

**Why a timer instead of immediate alerting?**
- A person walking past the camera might appear for 0.5 seconds — not worth alerting
- A face partially in frame at an angle might misclassify as UNKNOWN for 1–2 frames
- 3 seconds of continuous unknown presence is a strong signal of deliberate loitering

The **progress bar** drawn on-screen gives the operator visual feedback about how close the timer is to triggering:
```python
progress = min(elapsed / UNKNOWN_CONFIRM_SECONDS, 1.0)
filled   = int(200 * progress)
cv2.rectangle(frame, (10,100), (10+filled, 116), (0,220,255), -1)
```

**THREAT detection has no timer** — it fires immediately on first recognition, because a known threat person's presence is inherently urgent regardless of duration.

---

## 8. Stage 5 — STM32 GPIO Signaling

### Signal Characteristics

```python
GPIO.output(STM_SIGNAL_PIN, GPIO.HIGH)  # 3.3V → STM32 PA0
GPIO.output(STM_SIGNAL_PIN, GPIO.LOW)   # 0.0V → STM32 PA0
```

This is a **bare digital logic signal** — no protocol, no clock, no encoding. The Pi sets the pin voltage high or low; the STM32 reads it as a digital input. The semantics are entirely application-defined:

| Pi Output | Voltage | Meaning |
|-----------|---------|---------|
| HIGH | 3.3 V | Alert active — buzzer should sound |
| LOW | 0.0 V | Safe — buzzer should be silent |

### Voltage Level Compatibility

The Raspberry Pi 4's GPIO is strictly **3.3 V logic**. The Pi's BCM2711 SoC GPIO pins:
- Output HIGH: typically 3.2–3.3 V (slightly below rail due to output resistance ~25 Ω)
- Output LOW: typically 0.0–0.1 V
- Max output current: 16 mA per pin, 50 mA total all GPIO

The STM32 (assuming 3.3 V powered variant):
- Input HIGH threshold (`V_IH`): minimum `0.7 × VDD = 2.31 V`
- Input LOW threshold (`V_IL`): maximum `0.3 × VDD = 0.99 V`

Pi HIGH (3.2 V) > STM32 `V_IH` (2.31 V) ✓ — Direct connection is safe.

**5V STM32 variants:** Some STM32 boards run at 5 V (uncommon but possible). In this case, a **logic level shifter** or **voltage divider** on the Pi → STM32 signal line would be required. Feeding 3.3 V into a 5 V STM32 input: `V = 3.3V < V_IH = 3.5V` → the signal would be **read as LOW** even when high — no damage, but no communication either.

### Protection Resistor (Best Practice)

Though not in the code (since resistors are hardware), a **330 Ω series resistor** on BCM16 → STM32 PA0 is strongly recommended:
- If PA0 is accidentally configured as OUTPUT on the STM32 and the Pi also drives its pin simultaneously, both pins could contend. The resistor limits short-circuit current to `3.3V / 330Ω ≈ 10 mA` — within safe limits for both chips.

### GPIO Latency

`GPIO.output()` in Python's RPi.GPIO library involves:
1. Python bytecode interpretation
2. A C library function call
3. A Linux kernel syscall (`/dev/gpiomem` memory-mapped write)
4. Physical pin voltage change (< 1 µs propagation)

Total observed latency: **10–50 µs** in typical conditions. This is completely irrelevant for this application (alerts are on a seconds timescale), but important to understand for anyone considering adapting this code for time-critical protocols.

### STM32 Side (Inferred)

The STM32 firmware likely:
1. Configures PA0 as GPIO_INPUT (or EXTI external interrupt)
2. On rising edge (LOW → HIGH from Pi): starts buzzer PWM output
3. On falling edge (HIGH → LOW from Pi): stops buzzer PWM output

Using EXTI (external interrupt) rather than polling is better practice on STM32 — it allows the MCU to sleep in low-power mode and wake instantly on signal change, without wasting cycles polling the pin.

---

## 9. Stage 6 — Alert & Silence System

### Two Parallel Silence Paths

The system implements two independent ways to silence the buzzer:

```
Active Alert (STM32 pin HIGH)
        │
        ├──[Terminal: type 'yes']──→ stm_low()
        │
        └──[Button press BCM18]────→ stm_low()
```

Both paths ultimately call `stm_low()` which sets BCM16 to 0 V.

### Button Monitor Thread

```python
def _monitor():
    button_was_pressed = False
    while not _shutdown.is_set():
        pressed = (GPIO.input(BUTTON_PIN) == GPIO.LOW)  # active-low
        if pressed and not button_was_pressed:
            stm_low()
            button_was_pressed = True
        elif not pressed:
            button_was_pressed = False
        time.sleep(0.05)
```

**Software edge detection:** The `button_was_pressed` flag tracks the previous state. The action (`stm_low()`) only fires on the **LOW-going edge** (button newly pressed), not while the button is held down. This prevents `stm_low()` from being called 20 times per second while the button is held.

**50 ms polling interval:**
- Polling at 20 Hz is responsive enough for a human button press (a human press lasts ~100–300 ms)
- Also serves as implicit **debounce**: mechanical button contacts bounce for ~1–20 ms on press. By the time the next poll occurs (50 ms later), the bounce has settled

**`daemon=True`:** The thread is a daemon thread, meaning it does **not prevent program exit** — if the main thread finishes, daemon threads are automatically killed. This is intentional — on program exit, you don't want this thread to keep the process alive.

### Terminal Prompt Thread

```python
Thread(target=_prompt, daemon=True).start()
```

`input()` is a **blocking system call** — it suspends the calling thread until the user presses Enter. Running this in a daemon thread ensures:
- The camera display loop runs at full frame rate regardless
- Multiple alerts can theoretically be queued (though in practice, one at a time)
- The operator can respond at their own pace

**Race condition handling:**
Both the button and terminal path can silence the buzzer simultaneously. The code addresses this with a check-before-act pattern:

```python
# Before prompting, check if button already silenced it
already_low = (GPIO.input(STM_SIGNAL_PIN) == GPIO.LOW)
if already_low:
    print(">> Buzzer already silenced by button press.")
    break
```

This is **not a true mutex** (it's a read-then-act pattern with a potential race window of ~10 µs between the read and the GPIO output call). However, since the consequence of the race is at worst an redundant `stm_low()` call (setting an already-LOW pin to LOW), it's a benign race — no crash, no incorrect behavior.

### Async Image Saving

```python
def save_image_async(path, frame, scale=SAVE_SCALE):
    def _save():
        small = cv2.resize(frame, ...)
        cv2.imwrite(path, small)
    Thread(target=_save, daemon=True).start()
```

`cv2.imwrite()` involves JPEG compression (CPU-intensive) and a disk write (I/O-intensive). Doing this synchronously in the main loop would drop frames. By spawning a one-shot daemon thread per save:
- The frame is captured in memory immediately (snapshot semantics)
- JPEG compression and disk write happen concurrently with camera capture
- **Important:** The `frame` passed to the thread is a separate copy — if the original frame buffer were reused before the thread finished, the saved image would be corrupted. The code passes `frame.copy()` in the main loop and `frame` directly in the saver — verify this carefully if modifying the code

**`SAVE_SCALE = 0.5`:** Saved images are scaled to 50% of display resolution (320×240). This reduces file size from ~230 KB to ~60 KB (JPEG) while retaining enough detail for human verification — a sensible tradeoff for log storage on an SD card.

---

## 10. Stage 7 — Threading Model

### Thread Inventory

| Thread | Type | Blocking call | Purpose |
|--------|------|--------------|---------|
| Main | Primary | `picam2.capture_array()` | Capture, display, orchestration |
| FaceProcessor._thread | Daemon | `Queue.get(timeout=0.05)` | DNN inference |
| Button monitor | Daemon | `time.sleep(0.05)` | GPIO button polling |
| Prompt thread (per alert) | Daemon | `input()` | Terminal interaction |
| Image saver (per save) | Daemon | `cv2.imwrite()` | Async disk write |

### Python GIL Considerations

Python's **Global Interpreter Lock (GIL)** allows only one thread to execute Python bytecode at a time. This seems to make threading useless — but it's not, for two reasons:

1. **I/O-bound threads release the GIL:** When a thread calls a blocking I/O operation (`input()`, `time.sleep()`, disk write), it releases the GIL, allowing other threads to run. This is why the button monitor and prompt threads don't block the camera loop.

2. **C extension threads bypass the GIL:** OpenCV's DNN inference runs in compiled C++ code which releases the GIL during computation. So the FaceProcessor thread genuinely runs in parallel with the main Python thread during inference.

**Practical implication:** The bottleneck is not the GIL but the CPU — face detection + recognition take 100–300 ms of C++ compute time on a single core. The Pi 4 has 4 cores, and these C++ workloads can use them.

### The Queue Pattern

```python
self.input_queue  = Queue(maxsize=1)  # frames to process
self.output_queue = Queue(maxsize=1)  # results from processing
```

**`maxsize=1` with forced eviction:**
```python
if self.input_queue.full():
    try: self.input_queue.get_nowait()  # drop stale frame
    except Empty: pass
self.input_queue.put_nowait(frame)
```

This implements **newest-frame-wins** semantics. If the DNN thread is slow (processing a frame), and the main loop produces a new frame, the old unprocessed frame is discarded. The DNN always processes the most recent frame when it next becomes available. This trades temporal completeness for latency — in a security camera, seeing the current state is more valuable than processing every historical frame.

---

## 11. Stage 8 — Shutdown & Cleanup

### Why Cleanup Order Is Critical

```python
finally:
    _shutdown.set()           # 1. Stop all threads
    btn_thread.join(timeout=1.0)  # 2. Wait for button thread
    stm_low()                 # 3. Safe the GPIO output
    processor.stop()          # 4. Stop DNN thread
    cv2.destroyAllWindows()   # 5. Close display
    picam2.stop()             # 6. Stop camera
    GPIO.cleanup()            # 7. Release GPIO resources
```

**Why not call `GPIO.cleanup()` first?**
If `GPIO.cleanup()` ran before `_shutdown.set()`:
- The button monitor thread would be mid-execution, calling `GPIO.input(BUTTON_PIN)` on a now-cleaned-up pin
- This throws a `RuntimeError: GPIO not set up` exception in the thread
- The exception propagates, the thread dies abruptly
- BCM16 might be left in an undefined state — potentially HIGH → STM32 buzzer stays on indefinitely

**`_shutdown = threading.Event()`:**
- `Event.set()` is **thread-safe** (internally uses a mutex + condition variable)
- All threads check `_shutdown.is_set()` in their loop condition — setting it causes clean loop exits
- Far safer than `global bool` which has no memory visibility guarantees across threads (Python's GIL mostly saves you here, but `Event` is the semantically correct primitive)

**`btn_thread.join(timeout=1.0)`:**
- Waits up to 1 second for the button thread to finish its current loop iteration and exit
- After `_shutdown.set()`, the thread will exit on its next `time.sleep(0.05)` wakeup — so 50–100 ms at most
- The `timeout=1.0` prevents the main thread from hanging forever if the button thread somehow gets stuck

**`GPIO.cleanup()`:**
- Resets all used GPIO pins to **INPUT mode with floating state** (safe, high-impedance)
- This is why BCM16 is driven LOW (`stm_low()`) before `GPIO.cleanup()` — once cleanup runs, the pin floats, and the STM32 input might read it as HIGH due to internal pull-ups or noise. Ensuring LOW before cleanup is the safe state.
- Releases `/dev/gpiomem` file descriptor

---

## 12. Data Flow Summary

```
┌────────────────────────────────────────────────────────────────────────────┐
│  Pi Camera (Sony IMX sensor)                                               │
│  MIPI CSI-2 D-PHY, 2-lane, up to 2 Gbps                                  │
└─────────────────────────┬──────────────────────────────────────────────────┘
                          │ Raw Bayer sensor data
                          ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  BCM2711 ISP (hardware, not ARM CPU)                                       │
│  Demosaicing → Noise reduction → AWB → AEC → Gamma → BGR888              │
└─────────────────────────┬──────────────────────────────────────────────────┘
                          │ DMA → RAM  (27.6 MB/s)
                          ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Frame Buffer (640×480×3 bytes = 900 KB)                                  │
│  Picamera2 → NumPy array in Python                                         │
└─────────────────────────┬──────────────────────────────────────────────────┘
                          │ Every frame (30 fps)
                          ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  STAGE 2: Motion Detector  (Main Thread, CPU, < 1ms)                      │
│  Resize 15% → Grayscale → GaussianBlur → absdiff → threshold → count     │
└──────────┬──────────────────────────────────────────┬──────────────────────┘
           │ changed < 500                             │ changed ≥ 500
           ▼                                           ▼
    [IDLE — skip DNN]                    Every 5th frame → Queue(maxsize=1)
    Clear face results                                 │
    Reset unknown timer                                ▼
                                ┌──────────────────────────────────────────┐
                                │  STAGE 3: YuNet Face Detector            │
                                │  (Background Thread, ONNX CPU backend)   │
                                │  640×480 → face boxes + 5 landmarks      │
                                │  ~30–80 ms per frame                     │
                                └──────────────────┬───────────────────────┘
                                                   │ Per detected face
                                                   ▼
                                ┌──────────────────────────────────────────┐
                                │  STAGE 4: SFace Face Recognizer          │
                                │  alignCrop → 112×112 → 128-D vector      │
                                │  Cosine similarity vs all stored vectors  │
                                │  Voting (≥2 votes @ threshold 0.39)      │
                                │  ~50–150 ms per face                     │
                                └──────┬───────────────────┬───────────────┘
                                       │                   │
                          ┌────────────┴──┐          ┌─────┴──────────────┐
                          │ FAMILY / KNOWN│          │ THREAT / UNKNOWN   │
                          │ Green box     │          │ Immediate (THREAT) │
                          │ Display only  │          │ 3s timer (UNKNOWN) │
                          └───────────────┘          └─────────┬──────────┘
                                                               │
                                                               ▼
                                              ┌──────────────────────────────┐
                                              │  STAGE 5: GPIO Signal        │
                                              │  BCM16 → 3.3V HIGH           │
                                              │  Async image save            │
                                              │  Spawn prompt thread         │
                                              └──────────────┬───────────────┘
                                                             │ 3.3V logic signal
                                                             ▼
                                              ┌──────────────────────────────┐
                                              │  STM32 PA0 (GPIO_IN / EXTI) │
                                              │  → PWM output → transistor  │
                                              │  → BUZZER (VCC, ~100 mA)   │
                                              └──────────────────────────────┘
                                                             │
                                              SILENCE via:
                                              ┌─────────────┴────────────────┐
                                              │                              │
                                   [BCM18 button press]          [Terminal 'yes']
                                   Active-low, 50ms poll         Blocking input()
                                              │                              │
                                              └────────────┬─────────────────┘
                                                           │
                                                    BCM16 → 0V (LOW)
                                                    STM32 PA0 LOW
                                                    Buzzer OFF
```

---

## 13. Power & Electrical Considerations

### Raspberry Pi 4 Power Budget

| Component | Current draw |
|-----------|-------------|
| Pi 4 base system | ~600 mA @ 5V |
| Pi Camera V2 | ~250 mA @ 5V |
| GPIO outputs (BCM16) | < 1 mA (driving high-Z STM32 input) |
| Total | ~850 mA minimum |

**Recommended supply:** 5V / 3A USB-C supply. Using a 2A supply will cause the Pi to throttle under full DNN compute load, which occurs here when motion is detected.

**Power sequencing:** The Pi boots before the STM32 (assuming STM32 is powered separately or from Pi's 3.3V rail). During Pi boot, BCM16 is **undefined** until `setup_gpio()` runs. If the STM32 is already running, PA0 might see floating/noise on BCM16 during this window. A pull-down resistor on the STM32's PA0 line (~10 kΩ to GND) ensures it reads LOW (safe) during Pi boot.

### SD Card Wear

The system saves JPEG images on threat/unknown detections. Each save is ~60 KB (at 0.5× scale). At maximum save rate:
- Unknown cooldown: every 20 seconds → 3 saves/minute → 180 saves/hour → ~10.8 MB/hour
- Threat cooldown: every 30 seconds per person → depends on threat population

Consumer SD cards in the Pi are rated for ~10,000–100,000 program/erase cycles per cell. High-write applications should use **industrial-grade SD cards** (SLC NAND flash) rated for 100,000+ cycles, or redirect saves to a USB drive or NFS/SMB network share.

---

## 14. Known Limitations & Improvements

### Current Limitations

| Limitation | Impact | Suggested Fix |
|------------|--------|---------------|
| Single-core DNN inference | Face recognition limited to ~6 fps effective rate | Use OpenCV's `cv2.dnn.Net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)` if GPU available, or move to NCNN/TFLite |
| Polling-based button debounce | 50ms latency, not interrupt-driven | Use `GPIO.add_event_detect()` with `GPIO.RISING` edge and `bouncetime=200` |
| Plain `input()` terminal prompt | Unusable in systemd service (no stdin) | Replace with a web dashboard, local GUI button, or MQTT message |
| SD card as storage | Write wear, slow I/O | Log to tmpfs (RAM), periodically flush to network storage |
| Single GPIO wire communication | One-bit, one-directional | Use UART for bidirectional communication with STM32 — Pi can receive STM32 status |
| No encryption on face encodings cache | `.pkl` file can be tampered to spoof known faces | Hash the pickle file and verify on load |
| Thread-unsafe alert state | Multiple threats simultaneously could overlap alerts | Use a proper alert queue (`queue.Queue`) and a dedicated alert manager thread |

### Potential Enhancements

**UART for richer Pi ↔ STM32 communication:**
Instead of a single GPIO pin, wire Pi TX (BCM14) → STM32 RX and Pi RX (BCM15) → STM32 TX. Configure both sides at 115200 baud, 8N1. The Pi can then send `THREAT:PersonName\n` or `UNKNOWN\n` packets, and the STM32 can respond with `ACK\n` or `SILENCED\n` — enabling bidirectional state synchronization.

**Edge TPU or RKNN acceleration:**
A Google Coral USB Accelerator (~$60) can run quantized DNN models at **50–150x the speed** of Pi CPU inference, enabling true 30 fps face recognition with minimal CPU load.

**Database logging:**
Replace the JPEG-only logging with a SQLite database entry per event: `(timestamp, category, name, similarity_score, image_path, was_silenced, silenced_by)`. This enables trend analysis and audit trails.

---

*Documentation generated from source analysis of `threat_detection.py`*  
*Hardware: Raspberry Pi 4 Model B · Picamera2 · OpenCV 4.x · RPi.GPIO · STM32Fxxx*
