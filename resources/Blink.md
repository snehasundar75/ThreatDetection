# Face Recognition Threat Detection System - Setup Documentation

## Project Overview
A real-time face recognition system that identifies family members via webcam and alerts when unknown persons are detected. Future phases include Raspberry Pi deployment and STM32 integration for smart lock control.

---

## Hardware & Software Requirements

### Hardware
- Intel laptop (8GB+ RAM recommended)
- Webcam
- Future: Raspberry Pi 4, STM32 microcontroller

### Software
- Windows 11
- Anaconda
- VS Code
- Python 3.10 (via Anaconda environment)

---

## Installation Steps

### Step 1: Create Anaconda Environment
Due to compatibility issues with Python 3.14, we created a dedicated environment with Python 3.10:

```bash
conda create -n face_detect python=3.10
conda activate face_detect
```

### Step 2: Install Required Libraries
```bash
pip install cmake
pip install dlib
pip install face_recognition
pip install opencv-python
pip install numpy
pip install plyer
```

### Step 3: Verify Installation
```bash
python -c "import face_recognition; import cv2; import plyer; print('All libraries loaded successfully!')"
```

Expected output: `All libraries loaded successfully!`

---

## Project Structure

### Current Structure (Simple)
```
C:\Users\sneha\Desktop\ThreatDetection\face_recog\
├── known_faces/
│   ├── person1.jpg
│   ├── person2.jpg
│   └── person3.jpg
└── main.py
```

### Recommended Professional Structure (Subfolders)
```
C:\Users\sneha\Desktop\ThreatDetection\face_recog\
├── known_faces/
│   ├── sneha/
│   │   ├── photo1.jpg
│   │   ├── photo2.jpg
│   │   └── photo3.jpg
│   ├── john/
│   │   ├── photo1.jpg
│   │   └── photo2.jpg
│   └── mom/
│       └── photo1.jpg
├── main.py
└── README.md
```

---

## Running the System

### Every Time You Start Your Computer:

1. **Open Anaconda Prompt**
   - Search "Anaconda Prompt" in Windows Start menu

2. **Activate Environment**
   ```bash
   conda activate face_detect
   ```

3. **Navigate to Project Folder**
   ```bash
   cd C:\Users\sneha\Desktop\ThreatDetection\face_recog
   ```

4. **Run the Program**
   ```bash
   python main.py
   ```

5. **Stop the Program**
   - Press `q` key on keyboard

---

## How the System Works

### Face Recognition Process
1. Loads all known face images from `known_faces/` folder
2. Creates face encodings for each person
3. Opens webcam feed
4. Detects faces in real-time
5. Compares detected faces with known encodings
6. Displays results with colored boxes:
   - **Green box** = Known family member (name displayed)
   - **Red box** = Unknown person (triggers alert)

### Alert System
- Desktop notification when unknown person detected
- Console log with timestamp
- 10-second cooldown between alerts (configurable)

---

## Key Configuration Parameters

Located in `main.py`:

```python
KNOWN_FACES_DIR = r"C:\Users\sneha\Desktop\ThreatDetection\face_recog\known_faces"
TOLERANCE = 0.6          # Lower = stricter matching
MODEL = 'hog'            # 'hog' for CPU, 'cnn' for GPU
ALERT_COOLDOWN = 10      # Seconds between alerts
```

---

## Technology Stack

### Model Choice: face_recognition Library
- Based on dlib's face recognition
- 99.38% accuracy on LFW benchmark
- Lightweight enough for Raspberry Pi
- Simple Python API

### Why NOT YOLO?
- YOLO is for object detection (finding faces)
- Our project needs face recognition (identifying who)
- face_recognition handles both detection + recognition

---

## Future Development Phases

### Phase 1: Current (Laptop) ✅
- [x] Face recognition working
- [x] Desktop notifications
- [x] Real-time webcam feed

### Phase 2: Raspberry Pi Deployment
- [ ] Port code to Raspberry Pi 4
- [ ] Optimize performance for ARM processor
- [ ] Test recognition speed

### Phase 3: STM32 Integration
- [ ] Raspberry Pi sends signals via UART/I2C/GPIO
- [ ] STM32 controls buzzer system
- [ ] Add smart lock integration

---

## Troubleshooting

### Issue: face_recognition module not found
**Solution:** Make sure environment is activated
```bash
conda activate face_detect
```

### Issue: No faces detected in photos
**Solution:** 
- Use clear, well-lit, front-facing photos
- Ensure face is clearly visible
- Try different angles

### Issue: Too many false positives
**Solution:** Lower the TOLERANCE value in main.py (e.g., from 0.6 to 0.5)

### Issue: Too many false negatives
**Solution:** 
- Increase TOLERANCE value (e.g., from 0.6 to 0.65)
- Add more photos of each person with varied angles/lighting

---

## Best Practices for Training Data

### Photo Quality
- Clear, front-facing photos
- Good lighting (not too dark/bright)
- Minimum 640x480 resolution
- Face clearly visible

### Photo Variety (10-20 photos per person)
- Different angles (straight, left, right, up, down)
- Different lighting conditions
- Different expressions
- With/without glasses (if applicable)
- Different distances from camera

### Naming Convention
**Current:** `person_name.jpg` (e.g., `sneha.jpg`, `john.jpg`)
**Recommended:** Subfolders with person names containing multiple photos

---

## Notes

- Environment persists after shutdown - no need to reinstall
- Add new family members by adding photos to `known_faces/`
- The system automatically loads all photos on startup
- Professional systems use subfolder organization (industry standard)

---

## Contact & Support

For issues or questions about this project, refer to:
- face_recognition documentation: https://github.com/ageitgey/face_recognition
- OpenCV documentation: https://docs.opencv.org/

---

**Last Updated:** January 26, 2026
**Python Version:** 3.10.x
**Environment Name:** face_detect