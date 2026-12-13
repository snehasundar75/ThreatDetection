# PPT Slide Content — Software Presentation
## Real-Time Face-Based Intrusion Detection System
### Raspberry Pi 4 · YuNet · SFace · OpenCV · STM32

> Each block below = one slide. TITLE = heading. CONTENT = bullets/body. SPEAKER NOTES = what you say aloud. [Brackets] = visual suggestions.

---

# SECTION 1 — SOFTWARE OVERVIEW

---

## SLIDE 1 — Software Architecture Overview

**TITLE:** Software Architecture — The 5-Stage Pipeline

**CONTENT:**
```
[Camera Input — 30 fps]
         ↓
  STAGE 1 — Motion Detection      (< 1 ms, runs every frame)
         ↓  only if motion detected
  STAGE 2 — Face Detection        (YuNet DNN, ~30–50 ms)
         ↓  only if face found
  STAGE 3 — Face Recognition      (SFace DNN, ~50–150 ms)
         ↓
  STAGE 4 — Classification        FAMILY / THREAT / UNKNOWN
         ↓
  STAGE 5 — Alert & Logging       GPIO + Image Save + Website
```

- Built in **Python** using **OpenCV 4.x**
- Runs on **Raspberry Pi 4** (Quad-core ARM Cortex-A72, 1.8 GHz)
- Each stage is a **filter** — expensive DNN only runs when needed
- Multi-threaded: display stays at **30 fps** regardless of DNN speed

**SPEAKER NOTES:**
"Our software follows a cascade design — each stage only activates the next if it finds something worth processing. Motion detection costs under 1 millisecond and acts as a gatekeeper. Only when motion is confirmed does the neural network wake up. This saves enormous amounts of CPU time in a real deployment where nothing happens most of the time."

---

## SLIDE 2 — Tools & Technologies

**TITLE:** Software Stack & Tools Used

**CONTENT:**

| Tool / Library | Purpose |
|----------------|---------|
| Python 3.11 | Primary programming language |
| OpenCV 4.x | DNN inference engine + all image processing |
| Picamera2 | Pi Camera capture via MIPI CSI-2 |
| RPi.GPIO | GPIO control — STM32 communication |
| NumPy | Array math on image frames |
| YuNet (2023) | Face detection ONNX model — 75K parameters |
| SFace (2021) | Face recognition ONNX model — 1M parameters |

- Both models in **ONNX format** — portable, no framework dependency
- Encodings cached in **pickle (.pkl)** — fast restart, no re-processing
- **Web dashboard** for remote monitoring over local network

**SPEAKER NOTES:**
"OpenCV is the backbone of this project — it loads and runs both neural network models, handles every image operation from resize to display, and draws the annotations you see on screen. Picamera2 is Raspberry Pi's official camera library."

---

---

# SECTION 2 — MOTION DETECTION

---

## SLIDE 3 — Motion Detection: The Gatekeeper

**TITLE:** Stage 1 — Motion Detection: Why It's the First Step

**CONTENT:**

**The problem without motion detection:**
- DNN inference takes **100–300 ms per frame**
- Running on every frame → only **3–5 fps** display
- 90% of real deployment time: **empty frames, no person present**

**Solution — Motion Gate:**
- Runs a cheap pixel-comparison check on **every frame** (< 1 ms)
- DNN only activates when motion is confirmed
- Result: **30 fps display + DNN running only ~5–10% of the time**

**Real-world impact (8-hour deployment):**
```
Without gate:  DNN runs 864,000 times
With gate:     DNN runs ~43,000 times  →  95% CPU saved
```

**[Visual: Two timelines — one showing DNN firing every frame (dense), one showing DNN firing only on motion bursts (sparse)]**

**SPEAKER NOTES:**
"Motion detection is not about detecting motion for its own sake — it's about protecting the CPU. In a real security camera deployment, the camera sits idle for hours. Running a neural network on empty frames is pure waste. Our motion gate costs under a millisecond and prevents 90–95% of unnecessary DNN calls."

---

## SLIDE 4 — Motion Detection: Algorithm

**TITLE:** Motion Detection Algorithm — Step by Step

**CONTENT:**

```
Input: 640×480 BGR frame (from camera)

Step 1: Resize to 15%  →  96×72 pixels  (44× fewer pixels)
Step 2: Convert to Grayscale  (ITU-R BT.601 luminance formula)
Step 3: Gaussian Blur 5×5  →  suppress sensor noise
Step 4: Absolute difference from previous frame
Step 5: Threshold at pixel value 25  →  binary motion mask
Step 6: Count white pixels (countNonZero)

If count ≥ 500  →  MOTION DETECTED  →  wake DNN
If count < 500  →  IDLE  →  skip DNN, clear face results
```

**Key design choices:**
| Parameter | Value | Reason |
|-----------|-------|--------|
| Resize factor | 15% (96×72) | 44× speedup, enough for motion |
| Blur kernel | 5×5 Gaussian | Removes sensor noise before diff |
| Threshold | 25 / 255 | Noise floor — ignores tiny flicker |
| Motion pixels | ≥ 500 | ~7% of frame = person-sized motion |
| Cooldown | 3 seconds | Prevents flicker between states |

**[Visual: 4 image strip — original frame → 96×72 downscaled → gaussian blurred → difference mask showing white blobs]**

**SPEAKER NOTES:**
"The algorithm is simple but effective. We shrink the frame to 15% of its size — 96 by 72 pixels — giving us a 44-times speedup. We apply Gaussian blur to remove sensor noise, then compute the absolute difference from the previous frame. Any pixel that changes by more than 25 intensity units is counted. If 500 or more pixels change, we declare motion and wake the DNN."

---

## SLIDE 5 — Why Gaussian Blur?

**TITLE:** Gaussian Blur — Eliminating False Alarms from Sensor Noise

**CONTENT:**

**Camera sensor noise:**
- Even in a perfectly static scene, each pixel randomly fluctuates ±5–8 intensity units
- Frame difference amplifies this: two noisy frames → many false motion pixels

**Without blur:**  ~20–30% of pixels exceed threshold 25 → constant false alarms

**Gaussian Blur (5×5):**

```
Kernel weights (normalized, center = highest weight):
  1   4   7   4   1
  4  16  26  16   4
  7  26  41  26   7   × (1/273)
  4  16  26  16   4
  1   4   7   4   1
```

**Why it works:**
- Noise: **random per pixel** (spatially uncorrelated) → **averages to zero**
- Motion: **correlated across neighbors** (person moves entire region) → **survives**

**After blur:** Expected false motion pixels per frame from noise alone ≈ **0.002**

**[Visual: Side by side — frame diff WITHOUT blur (noisy dots everywhere) vs WITH blur (only actual moving person highlighted)]**

**SPEAKER NOTES:**
"The Gaussian blur is a low-pass filter. Camera noise is high-frequency — it varies randomly from pixel to pixel. Real motion is low-frequency — a moving person changes many neighboring pixels together. The blur suppresses the high-frequency noise while preserving the low-frequency motion signal. This is signal processing theory applied directly to the problem."

---

---

# SECTION 3 — FACE DETECTION (YuNet)

---

## SLIDE 6 — YuNet: Introduction

**TITLE:** Stage 2 — Face Detection Using YuNet DNN

**CONTENT:**

**What is YuNet?**
- Lightweight CNN face detector by **OpenCV team** (2023 version)
- Only **~75,000 parameters** — compare: ResNet-50 has 25 million
- Runs in **25–50 ms** on Pi 4 CPU — no GPU required
- Trained on **WIDER FACE dataset** (393,703 annotated face images)
- File: `face_detection_yunet_2023mar.onnx`

**Output per detected face (15 values):**
```
[x, y, width, height]           → Bounding box
[right_eye_x, right_eye_y]      → Landmark 1
[left_eye_x,  left_eye_y]       → Landmark 2
[nose_x,      nose_y]           → Landmark 3
[right_mouth_x, right_mouth_y]  → Landmark 4
[left_mouth_x,  left_mouth_y]   → Landmark 5
[confidence]                    → Detection score (threshold: 0.6)
```

**[Visual: Camera frame with bounding box drawn + 5 yellow dots at landmarks + confidence % shown]**

**SPEAKER NOTES:**
"YuNet is our face finder. It scans the frame and returns the location of every face along with 5 key landmark points. These landmarks — the two eyes, nose tip, and two mouth corners — are not just for drawing dots on screen. They are critically important for the next stage of face recognition, as we'll see."

---

## SLIDE 7 — YuNet: Architecture

**TITLE:** YuNet Architecture — Fast by Design

**CONTENT:**

**Two key design choices that make YuNet fast:**

**1. Depthwise Separable Convolutions:**
```
Standard Conv:    FLOPs = H×W × K² × C_in × C_out
Depthwise Sep:    FLOPs = H×W × K² × C_in  +  H×W × C_in × C_out
                         (depthwise)              (pointwise 1×1)

Efficiency gain ≈ 9× fewer FLOPs for K=3 kernels
```

**2. 3-Level Feature Pyramid (detects faces at all sizes):**
```
Input (640×480)
→ Backbone produces feature maps at 3 scales:
    P1: 80×60   (detects SMALL faces — person far away)
    P2: 40×30   (detects MEDIUM faces)
    P3: 20×15   (detects LARGE faces — person close up)
→ Detection head runs on all 3 levels simultaneously
```

**Why pyramid?** One pass detects faces at ALL distances — no re-running at multiple scales

**[Visual: Pyramid diagram — 3 feature map levels, arrows showing which level handles which face size]**

**SPEAKER NOTES:**
"YuNet is fast for two reasons. Depthwise separable convolutions give it about 9 times fewer operations than a standard CNN of equivalent capacity. And the feature pyramid lets it detect faces at any distance in a single forward pass — no need to run the network multiple times at different scales."

---

## SLIDE 8 — Non-Maximum Suppression

**TITLE:** Cleaning Detections — Non-Maximum Suppression (NMS)

**CONTENT:**

**Problem:** For one face, YuNet generates **dozens of overlapping predictions**

**NMS Algorithm:**
```
1. Sort all candidate boxes by confidence (highest first)
2. Take the top box → confirmed detection
3. Calculate IoU with remaining boxes:
   IoU = Overlap Area / Union Area
4. Remove boxes with IoU > 0.3 → they are duplicates
5. Repeat with next highest remaining box
```

**Result: Dozens of overlapping boxes → One clean box per face**

**Parameters:**
- `nms_threshold = 0.3` — boxes overlapping > 30% are suppressed
- `score_threshold = 0.6` — only ≥ 60% confidence detections kept

**[Visual: Before NMS — 8 overlapping red boxes around one face. After NMS — single clean green box]**

**SPEAKER NOTES:**
"After the neural network runs, every region of the image that looks even slightly like a face gets a bounding box prediction. For one real face, there might be 20 overlapping predictions. NMS is the cleanup step — it keeps the most confident prediction and removes all others that substantially overlap with it, leaving one clean detection per face."

---

---

# SECTION 4 — FACE RECOGNITION (SFace)

---

## SLIDE 9 — SFace: The Identity Engine

**TITLE:** Stage 3 — Face Recognition Using SFace

**CONTENT:**

**What is SFace?**
- Face recognition CNN — **~1 million parameters**, MobileFaceNet base
- Trained with Sigmoid-Constrained Hypersphere Loss
- Output: **128-dimensional embedding vector** — unique face fingerprint
- File: `face_recognition_sface_2021dec.onnx`

**The embedding concept:**
```
Photo of Person A → SFace → [0.23, -0.71, 0.45, ... × 128 numbers]
Photo of Person A → SFace → [0.25, -0.68, 0.47, ... × 128 numbers]
                                    ↑ CLOSE TOGETHER (same person)

Photo of Person B → SFace → [0.82,  0.11, -0.63, ... × 128 numbers]
                                    ↑ FAR AWAY (different person)
```

**Training goal:** Same person → embeddings cluster tight; Different people → embeddings far apart

**Recognition = nearest neighbor search in 128-D space**

**[Visual: 3D scatter plot showing colored clusters — each color = one person, tight clusters per person, separated from each other]**

**SPEAKER NOTES:**
"SFace converts any face into a 128-number fingerprint called an embedding. The network is trained so that all your photos — different lighting, different angles, different expressions — all map to nearby points in this 128-dimensional space. A complete stranger's photos map to a completely different region. Recognition is then just finding which cluster the new face falls closest to."

---

## SLIDE 10 — Face Alignment: Critical Preprocessing

**TITLE:** Face Alignment — The Step That Makes Recognition Work

**CONTENT:**

**The problem:**
- SFace was trained on faces with eyes at **exact fixed pixel positions** in 112×112 crop
- Real detected faces: tilted, rotated, different sizes, different positions
- Unaligned face → wrong embedding → recognition fails (~60–70% accuracy)
- Aligned face → correct embedding → recognition works (~95% accuracy)

**alignCrop() — using YuNet's 5 landmarks:**
```
Step 1: Take detected landmark positions from YuNet
Step 2: Compute similarity transform:
        Rotate + Scale + Translate
        so that eye positions map to fixed template coordinates
Step 3: Apply warpAffine → 112×112 normalized face crop
```

**Target positions in 112×112 template:**
| Landmark   | X    | Y    |
|----------  |---   |--   -|
| Right eye  | 38.3 | 51.7 |
| Left eye   | 73.5 | 51.7 |
| Nose tip   | 56.0 | 71.7 |

**[Visual: 3 images — tilted face in frame → landmarks overlay → final clean 112×112 aligned crop]**

**SPEAKER NOTES:**
"This is the most important preprocessing step. If you fed a tilted face directly to SFace, it would produce a completely different embedding than the same face upright, because the network has never been trained on tilted faces. The alignCrop function uses the 5 landmarks from YuNet to compute the exact rotation, scaling, and translation needed so that the eyes always land at the same pixel coordinates in the 112 by 112 output crop. This is what connects YuNet and SFace — YuNet's landmarks are specifically needed for SFace's alignment."

---

## SLIDE 11 — Cosine Similarity

**TITLE:** Matching Faces — Cosine Similarity

**CONTENT:**

**SFace output is a unit vector** (L2 normalized — magnitude = 1.0)

**Cosine similarity between two face embeddings:**
```
similarity = A · B / (‖A‖ × ‖B‖)
           = A · B     [since both are unit vectors]
           = Σᵢ Aᵢ × Bᵢ  (dot product of 128 values)
```

**What the values mean:**

| Similarity | Angle  | Meaning                 |
|----------- |------- |---------                |
| 0.8 – 1.0  | 0–37°  | Very likely same person |
| 0.5 – 0.8  | 37–60° | Possibly same person    |
| **0.39**   | **67°**| **Our threshold**       |
| 0.1 – 0.39 | 67–84° | Different person        |
| 0.0 – 0.1  | 84–90° | Completely unrelated    |

**Why cosine and not Euclidean distance?**
- L2 normalization removes brightness/magnitude — only **face geometry direction** remains
- Cosine directly measures the angle → what the network was trained to optimize

**[Visual: Unit circle with two vectors, angle θ between them, cos(θ) = similarity labeled]**

**SPEAKER NOTES:**
"Cosine similarity measures the angle between two vectors in the 128-dimensional space. Since both embeddings are unit vectors, it simplifies to just a dot product — 128 multiplications and additions, which is extremely fast. Our threshold is 0.39, which corresponds to an angle of about 67 degrees. Any two faces whose embeddings are within 67 degrees of each other are flagged as potential matches."

---

## SLIDE 12 — Voting System & Classification

**TITLE:** Robust Recognition — k-NN Voting & Three-Class Output

**CONTENT:**

**Enrollment — stored embeddings per person (up to 5):**
```
1 × Mean embedding  (average of all training photos — robust central point)
4 × Individual photo embeddings  (cover different angles/lighting)
```

**Recognition voting:**
```
New face detected
      ↓
Compare embedding vs ALL stored embeddings for ALL people
      ↓
Count votes: how many of person X's embeddings score ≥ 0.39?
      ↓
votes ≥ 2  →  Recognized as person X
votes < 2 for everyone  →  UNKNOWN
```

**Three outcomes:**

| Result | Category | Alert? | Box Color |
|--------|----------|--------|-----------|
| Known person (non-intruder folder) | FAMILY | ❌ No alarm | 🟢 Green |
| Known person (intruder folder) | THREAT | ✅ Immediate | 🔴 Red |
| Not recognized | UNKNOWN | ⏱️ After 3s | 🟠 Orange |

**[Visual: Three side-by-side face boxes — green (Family: Suraj 78%), red (THREAT 82%), orange (UNKNOWN — ALERT IN 1.4s)]**

**SPEAKER NOTES:**
"We require 2 votes out of 5 stored embeddings to confirm a recognition. This prevents a single coincidental match from falsely identifying someone. The three outcomes lead to different responses. Family members get a green box and no alarm. Known intruders trigger an immediate alarm. Unknown faces start a 3-second confirmation timer — this eliminates false alarms from delivery persons or anyone just briefly passing the camera."

---

---

# SECTION 5 — THREADING & SYSTEM DESIGN

---

## SLIDE 13 — Multi-Threaded Architecture

**TITLE:** Multi-Threading — Keeping the System Responsive at 30 fps

**CONTENT:**

**Problem:** DNN takes 100–300 ms; display needs refresh every 33 ms

**Solution — 5 concurrent threads:**

| Thread | What it does | Key blocking call |
|--------|-------------|------------------|
| **Main** | Capture + display + orchestrate | `capture_array()` |
| **FaceProcessor** | YuNet + SFace inference | `Queue.get()` |
| **Button Monitor** | Watch BCM18 for press | `time.sleep(0.05)` |
| **Prompt Thread** | Operator terminal input | `input()` |
| **Image Saver** | JPEG compress + write | `imwrite()` |

**Frame Queue design (maxsize = 1):**
```
Camera (30 fps producer) → [Queue, size 1] → DNN (6 fps consumer)

If queue full when new frame arrives:
  → Discard old frame (stale)
  → Insert newest frame
→ DNN always processes MOST RECENT frame
```

**[Visual: Timeline — Main thread bar at 30fps, FaceProcessor bar at 6fps, queue handoff arrows between them]**

**SPEAKER NOTES:**
"Without threading, the camera display would freeze for 100–300 milliseconds every time the DNN runs. With threading, the main thread captures and displays at 30 fps continuously while the face processor runs independently at about 6 fps. They communicate through a single-slot queue — if the DNN is still busy when a new frame arrives, the old frame is discarded and the newest one takes its place. We always process the most current image."

---

---

# SECTION 6 — RESULTS & ANALYSIS

---

## SLIDE 14 — Live Detection Results

**TITLE:** Results — System Running Live

**CONTENT:**

**[INSERT YOUR LIVE DETECTION SCREENSHOTS HERE — 3 images side by side]**

**What to show:**

**Screenshot 1 — FAMILY detected:**
- Green bounding box around known person
- Name displayed (e.g., "Suraj") + similarity % (e.g., "78%")
- "STM:LOW" shown top-right (no alarm)
- FPS counter top-left (e.g., "FPS: 24.3")

**Screenshot 2 — UNKNOWN person:**
- Orange bounding box
- "UNKNOWN" label + countdown progress bar (e.g., "ALERT IN 1.8s")
- Timer bar filling up at bottom of HUD

**Screenshot 3 — THREAT detected:**
- Red bounding box
- "STM:HIGH" shown top-right — GPIO signal active
- Buzzer activated, operator prompt visible in terminal

**On-screen HUD elements to explain:**
- Top-left: FPS, Face count, Motion status
- Top-right: STM pin state (HIGH/LOW), Button state
- Bottom-left: Stage (SCANNING or IDLE — WATCHING)
- Orange bar: Unknown confirmation progress

**SPEAKER NOTES:**
"Here's the system running live. The green box shows a recognized family member with 78% similarity — well above our 0.39 threshold. The orange box shows an unknown person — notice the progress bar filling up as the 3-second timer counts down. In the third screenshot, a known threat has been detected — the STM:HIGH indicator in the top right confirms the GPIO signal has gone high and the STM32 has activated the buzzer."

---

## SLIDE 15 — Captured Evidence Images

**TITLE:** Results — Automatic Evidence Logging

**CONTENT:**

**[INSERT YOUR SAVED IMAGES FROM unknown_persons/ AND threat_persons/ FOLDERS]**

**How evidence is saved:**

| Event | Trigger | Save folder | Cooldown |
|-------|---------|-------------|---------|
| UNKNOWN | After 3s confirmed | `unknown_persons/` | 20 seconds |
| THREAT | Immediately | `threat_persons/` | 30 seconds |

**File naming:**
```
unknown_20241215_143022.jpg
threat_Suraj_20241215_150445.jpg
```

**Technical details:**
- Saved at **50% resolution** (320×240) — ~15–60 KB per file
- Saved **asynchronously** — does not pause the display
- Cooldown prevents storage overflow from repeated detections of same person

**[Visual: Grid showing 4–6 saved face images with their filenames and timestamps visible]**

**SPEAKER NOTES:**
"Every detection event creates a timestamped evidence file. The filename includes the date and time, so events can be reviewed chronologically. Images are saved at half resolution to keep storage manageable — about 15 to 60 kilobytes each — while still being clear enough to identify the person. The saving happens in a background thread so it never pauses the camera or detection."

---

## SLIDE 16 — Performance Metrics

**TITLE:** Results — Performance Analysis

**CONTENT:**

**Speed benchmarks on Raspberry Pi 4:**

| Stage | Time per frame | Rate |
|-------|---------------|------|
| Motion detection | < 1 ms | Every frame (30 fps) |
| YuNet face detection | 25–50 ms | ~6 fps (every 5th frame) |
| SFace recognition | 50–150 ms | Per detected face |
| GPIO signal | < 50 µs | Instant on detection |
| Image save (async) | 200–400 ms | Background thread |
| **Display frame rate** | **33 ms** | **~30 fps maintained** |

**Recognition parameters:**

| Parameter | Value | Effect |
|-----------|-------|--------|
| Similarity threshold | 0.39 | Near Equal Error Rate |
| Min votes | 2 of 5 | Robust, low false-accept |
| Unknown timer | 3.0 seconds | Eliminates brief false alarms |
| Frame skip | Every 5th | 80% DNN load reduction |

**[Visual: Bar chart — Motion detection bar tiny (< 1ms), YuNet bar medium (40ms), SFace bar large (100ms), all fitting within 30fps budget because they run in parallel threads]**

**SPEAKER NOTES:**
"The key performance achievement is maintaining 30 fps display while running neural networks that take 100 to 300 milliseconds. This is possible because of threading — the DNN runs in a background thread while the main thread keeps displaying. Motion detection taking under a millisecond means it truly adds no overhead to the display loop."

---

## SLIDE 17 — Web Dashboard

**TITLE:** Results — Remote Monitoring Web Dashboard

**CONTENT:**

**[INSERT SCREENSHOT OF YOUR WEBSITE — full page view]**

**Access details:**
```
URL:  http://[YOUR PI IP ADDRESS]:[YOUR PORT]
      (accessible from any device on the same Wi-Fi)
```

**Dashboard features:**
- 📸 **Live detection events** — each alert logged with image + timestamp
- 👤 **Classification label** — FAMILY / THREAT / UNKNOWN per event
- 📊 **Similarity score** displayed per recognition
- 🕐 **Event timeline** — full history of all detections
- 🔍 **Filter by category** — view threats only, unknowns only, or all

**How it works:**
- Web server runs **directly on the Raspberry Pi 4**
- No internet required — fully local network
- Access from **phone, laptop, or tablet** on same Wi-Fi
- Updates in real time as detections occur

**[Visual: Show website open on a phone next to the Pi hardware — showing it's accessible remotely]**

**SPEAKER NOTES:**
"We built a web dashboard that runs on the Raspberry Pi itself and is accessible from any device on the same local network. You don't need to be physically present at the camera — you can check detection events, see captured images, and monitor system status from your phone anywhere in the building. The IP address shown here is the Pi's address on our local network."

---

## SLIDE 18 — Website: Event Log

**TITLE:** Website — Detection Event Log & Evidence Gallery

**CONTENT:**

**[INSERT SCREENSHOT OF WEBSITE EVENT LOG PAGE — zoomed in on entries]**

**What each event entry shows:**
- 📅 **Timestamp** — date and exact time of detection
- 🏷️ **Category** — THREAT / UNKNOWN with color coding
- 👤 **Person name** (if recognized) + similarity score %
- 📷 **Captured face image** — thumbnail clickable to full size

**[INSERT: Close-up screenshot of one event entry — face thumbnail + label + timestamp + score]**

**Evidence gallery:**
- Browse all saved images organized by date
- Download individual images for reporting
- Search events by date range

**SPEAKER NOTES:**
"The event log creates a complete audit trail. Every detection is permanently recorded with the face image, the classification, and the exact time. This is useful for reviewing what happened overnight or after an incident. The face images are clickable to see the full saved image."

---

---

# SECTION 7 — CONCLUSION

---

## SLIDE 19 — Limitations

**TITLE:** Current Limitations & Challenges

**CONTENT:**

| Limitation | Impact | Potential Fix |
|-----------|--------|--------------|
| CPU-only DNN inference | ~6 fps detection (not 30) | Google Coral USB Accelerator |
| Small training set (2–5 photos/person) | Fails at extreme angles | 10–20 photos per person |
| Single GPIO bit to STM32 | Cannot send person name | Use UART protocol |
| Fixed similarity threshold | Not adaptive to lighting | Per-person adaptive threshold |
| No liveness detection | Photo of a face could spoof | Add IR depth sensor |
| Single camera | Blind spots | Multiple camera network |

**SPEAKER NOTES:**
"The most significant limitation is CPU-only inference giving us 6 fps recognition. For a production system you'd want a hardware accelerator like Google Coral to achieve true 30 fps. Our enrollment set of 2–5 photos per person is also limited — better enrollment with more photos at various angles and lighting would significantly improve accuracy."

---

## SLIDE 20 — Future Scope

**TITLE:** Future Improvements

**CONTENT:**

**Near-term:**
- 📸 Larger enrollment set — 10–20 photos per person, various angles
- ⚡ INT8 model quantization — 4× smaller, 2–3× faster, same accuracy
- 📡 UART communication — send person name to STM32 for smart response

**Medium-term:**
- 🔧 Google Coral USB Accelerator — 50–150× faster → true 30 fps recognition
- 🎯 Optical face tracking — maintain boxes at 30 fps between DNN frames
- 📱 Mobile push notifications — alert owner's phone on threat detection

**Long-term:**
- 📷 Multi-camera support — 360° coverage, angle-independent recognition
- ☁️ Cloud evidence backup — encrypted logs synced remotely
- 🔴 Liveness detection — reject printed photo spoofing attempts

---

## SLIDE 21 — Summary

**TITLE:** Summary — What We Built

**CONTENT:**

✅ **Real-time pipeline** — 30 fps display, 6 fps recognition, < 1ms motion gate

✅ **Two neural networks on edge hardware** — YuNet (75K params) + SFace (1M params)

✅ **Three-class classification** — FAMILY / THREAT / UNKNOWN with different responses

✅ **Hardware alerting** — GPIO → STM32 → Physical buzzer with dual silence inputs

✅ **Automatic evidence logging** — timestamped JPEG images with cooldown control

✅ **Remote monitoring** — web dashboard accessible on local network

✅ **Robust design** — motion gating, voting-based recognition, 3s confirmation timer

> *An edge AI system that doesn't just detect motion — it understands WHO is there, responds differently to known vs unknown persons, and creates evidence — all running on a $55 Raspberry Pi.*

---

---

# SLIDE ORDER REFERENCE

```
SECTION 1 — OVERVIEW
  Slide 1:  Software Architecture — 5-Stage Pipeline
  Slide 2:  Tools & Technologies Stack

SECTION 2 — MOTION DETECTION
  Slide 3:  Why Motion Detection Exists (gatekeeper concept)
  Slide 4:  Motion Detection Algorithm Step by Step
  Slide 5:  Gaussian Blur — Noise Suppression Explained

SECTION 3 — FACE DETECTION
  Slide 6:  YuNet Introduction & Output Format
  Slide 7:  YuNet Architecture (depthwise conv + pyramid)
  Slide 8:  Non-Maximum Suppression

SECTION 4 — FACE RECOGNITION
  Slide 9:  SFace Introduction & Embedding Concept
  Slide 10: Face Alignment — Critical Preprocessing
  Slide 11: Cosine Similarity Matching
  Slide 12: Voting System & Three-Class Classification

SECTION 5 — DESIGN
  Slide 13: Multi-Threaded Architecture

SECTION 6 — RESULTS
  Slide 14: Live Detection Screenshots    ← INSERT YOUR SCREENSHOTS
  Slide 15: Captured Evidence Images      ← INSERT SAVED IMAGES
  Slide 16: Performance Metrics Table
  Slide 17: Web Dashboard Overview        ← INSERT WEBSITE SCREENSHOT + IP
  Slide 18: Website Event Log             ← INSERT LOG SCREENSHOT

SECTION 7 — CONCLUSION
  Slide 19: Limitations
  Slide 20: Future Scope
  Slide 21: Summary
```

---

# TIMING GUIDE

```
Total slides: 21
Suggested time: 15–20 minutes

Section 1 (Overview):        2 min  — Slides 1–2
Section 2 (Motion):          3 min  — Slides 3–5
Section 3 (Face Detection):  3 min  — Slides 6–8
Section 4 (Recognition):     4 min  — Slides 9–12
Section 5 (Threading):       1 min  — Slide 13
Section 6 (Results):         5 min  — Slides 14–18
Section 7 (Conclusion):      2 min  — Slides 19–21
```

---

# KEY NUMBERS TO MENTION (memorize these)

```
→ 640×480 — camera resolution
→ 15% resize = 96×72 pixels (44× fewer)
→ < 1 ms — motion detection time
→ 75,000 parameters — YuNet
→ 1,000,000 parameters — SFace
→ 9× efficiency — depthwise separable convolution
→ 5 landmarks — eyes, nose, mouth corners
→ 112×112 — aligned face crop size for SFace
→ 128 dimensions — embedding vector size
→ 0.39 — similarity threshold (≈ Equal Error Rate)
→ 2 votes of 5 — minimum to confirm recognition
→ 3 seconds — unknown person confirmation timer
→ ~30 fps — display rate maintained
→ ~6 fps — effective DNN detection rate
→ BCM pin 16 — GPIO alert to STM32
→ BCM pin 18 — silence button input
→ 3.3V — Pi GPIO logic level
```
