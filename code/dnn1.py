import os
import sys

# Fix display on RPi4
os.environ["DISPLAY"] = ":0"
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np
from datetime import datetime
import pickle
from picamera2 import Picamera2
import time
from threading import Thread, Event
from queue import Queue, Empty

# ================================================================
#  PATHS
# ================================================================
KNOWN_FACES_DIR  = "/home/suraj_ec/Desktop/face_rec/known_faces"
UNKNOWN_SAVE_DIR = "/home/suraj_ec/Desktop/face_rec/unknown_persons"
THREAT_SAVE_DIR  = "/home/suraj_ec/Desktop/face_rec/threat_persons"
ENCODINGS_CACHE  = "/home/suraj_ec/Desktop/face_rec/face_encodings_cache.pkl"

# OpenCV DNN model files (downloaded once — see INSTALL STEPS below)
MODELS_DIR       = "/home/suraj_ec/Desktop/face_rec/models"
DETECTOR_MODEL   = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
RECOGNIZER_MODEL = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")

# ================================================================
#  ACCURACY SETTINGS
# ================================================================
# SFace cosine similarity — higher = stricter match
# Range: 0.0 to 1.0  |  Recommended: 0.35–0.45
SIMILARITY_THRESHOLD = 0.40
MIN_MATCH_COUNT      = 2      # votes needed to confirm identity

# ================================================================
#  PERFORMANCE SETTINGS (RPi4 tuned)
# ================================================================
PROCESS_EVERY_N_FRAMES = 5
DISPLAY_WIDTH          = 640
DISPLAY_HEIGHT         = 480
FRAME_THICKNESS        = 2
FONT_THICKNESS         = 1

# ================================================================
#  SAVE COOLDOWNS (seconds)
# ================================================================
THREAT_SAVE_COOLDOWN  = 30
UNKNOWN_SAVE_COOLDOWN = 20

# ================================================================
#  MOTION DETECTION SETTINGS
# ================================================================
MOTION_THRESHOLD = 500     # changed pixels to trigger
MOTION_BLUR_SIZE = 5       # noise removal blur
MOTION_COOLDOWN  = 3.0     # seconds to keep active after motion stops
MOTION_RESIZE    = 0.15    # tiny resize just for motion check


# ================================================================
#  STAGE 1 — MOTION DETECTOR
#  Frame differencing — pure OpenCV, near-zero CPU when idle
# ================================================================
class MotionDetector:
    def __init__(self):
        self.prev_frame    = None
        self.last_motion   = 0.0
        self.motion_active = False

    def detect(self, frame):
        small = cv2.resize(frame, (0, 0), fx=MOTION_RESIZE, fy=MOTION_RESIZE)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray  = cv2.GaussianBlur(gray, (MOTION_BLUR_SIZE, MOTION_BLUR_SIZE), 0)
        now   = time.time()

        if self.prev_frame is None:
            self.prev_frame = gray
            return False

        delta       = cv2.absdiff(self.prev_frame, gray)
        self.prev_frame = gray
        _, thresh   = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)
        changed     = cv2.countNonZero(thresh)

        if changed >= MOTION_THRESHOLD:
            self.last_motion   = now
            self.motion_active = True
        elif (now - self.last_motion) > MOTION_COOLDOWN:
            self.motion_active = False

        return self.motion_active

    def status(self):
        if self.motion_active:
            return "● MOTION",  (0, 220, 255)
        return   "● IDLE",     (100, 100, 100)


# ================================================================
#  STAGE 2+3 — OPENCV DNN FACE PIPELINE
#
#  Uses two ONNX models from OpenCV model zoo:
#  ┌─────────────────────────────────────────────────────────┐
#  │  YuNet  — face detector                                 │
#  │    • SSD-based, runs directly on ARM via OpenCV DNN     │
#  │    • Much faster than dlib HOG on RPi4                  │
#  │    • Returns face box + 5 landmarks (eyes, nose, mouth) │
#  ├─────────────────────────────────────────────────────────┤
#  │  SFace  — face recognizer (ArcFace backbone)            │
#  │    • Produces a 128-dim feature vector per face         │
#  │    • Compares with cosine similarity (0–1 score)        │
#  │    • More accurate than dlib at same speed              │
#  └─────────────────────────────────────────────────────────┘
# ================================================================
class DNNFaceEngine:
    def __init__(self):
        # Verify model files exist
        for path in [DETECTOR_MODEL, RECOGNIZER_MODEL]:
            if not os.path.exists(path):
                print(f"ERROR: Model not found → {path}")
                print("  Run the install steps to download models.")
                sys.exit(1)

        # YuNet detector — input size set at runtime per frame
        self.detector = cv2.FaceDetectorYN.create(
            DETECTOR_MODEL,
            "",
            (DISPLAY_WIDTH, DISPLAY_HEIGHT),
            score_threshold=0.7,   # detection confidence
            nms_threshold=0.3,     # suppress overlapping boxes
            top_k=5                # max faces per frame
        )

        # SFace recognizer
        self.recognizer = cv2.FaceRecognizerSF.create(
            RECOGNIZER_MODEL, ""
        )

    def set_input_size(self, w, h):
        self.detector.setInputSize((w, h))

    def detect_faces(self, frame):
        """Returns list of face boxes or empty list."""
        h, w = frame.shape[:2]
        self.set_input_size(w, h)
        _, faces = self.detector.detect(frame)
        if faces is None:
            return []
        return faces  # shape: (N, 15) — box + landmarks + score

    def get_feature(self, frame, face_box):
        """Extract 128-dim feature vector for one face."""
        aligned = self.recognizer.alignCrop(frame, face_box)
        feature = self.recognizer.feature(aligned)
        return feature

    def compare(self, feat1, feat2):
        """Cosine similarity score — higher = more similar."""
        return self.recognizer.match(
            feat1, feat2,
            cv2.FaceRecognizerSF_FR_COSINE
        )


# ================================================================
#  BUILD / LOAD KNOWN FACE ENCODINGS
#  Uses SFace to extract features from training images
# ================================================================
def load_known_faces(engine, force_rebuild=False):

    if not force_rebuild and os.path.exists(ENCODINGS_CACHE):
        try:
            print("📦 Loading cached encodings (instant)...")
            with open(ENCODINGS_CACHE, 'rb') as f:
                data = pickle.load(f)
            print(f"✓ {len(data['names'])} encoding(s) | {len(set(data['names']))} person(s)\n")
            return data['features'], data['names'], data['categories']
        except Exception as e:
            print(f"⚠ Cache failed ({e}), rebuilding...")

    print("🔨 Building DNN encodings (one-time)...")

    if not os.path.exists(KNOWN_FACES_DIR):
        print("ERROR: known_faces/ not found!")
        sys.exit(1)

    categories = [d for d in os.listdir(KNOWN_FACES_DIR)
                  if os.path.isdir(os.path.join(KNOWN_FACES_DIR, d))]

    if not categories:
        print("ERROR: No person folders found!")
        sys.exit(1)

    print(f"Folders: {categories}\n")

    known_features   = []
    known_names      = []
    known_categories = []

    for category in categories:
        cat_path = os.path.join(KNOWN_FACES_DIR, category)
        cat_type = "THREAT" if category.lower() == "intruder" else "FAMILY"
        images   = [f for f in os.listdir(cat_path)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        print(f"  [{cat_type}] {category}: {len(images)} image(s)")
        person_features = []

        for filename in images:
            path = os.path.join(cat_path, filename)
            try:
                img   = cv2.imread(path)
                if img is None:
                    print(f"    ✗ Could not read: {filename}")
                    continue

                faces = engine.detect_faces(img)
                if len(faces) == 0:
                    print(f"    ✗ No face detected: {filename}")
                    continue

                # Use the highest-confidence face
                best_face = faces[0]
                feature   = engine.get_feature(img, best_face)
                person_features.append(feature)
                print(f"    ✓ {filename}")

            except Exception as e:
                print(f"    ✗ Error: {filename} → {e}")

        if not person_features:
            print(f"  ⚠ Skipping {category} — no valid features")
            continue

        # Store average feature (best generalisation)
        avg_feature = np.mean(person_features, axis=0)
        known_features.append(avg_feature)
        known_names.append(category)
        known_categories.append(cat_type)

        # Store top 3 individual features for voting
        for feat in person_features[:3]:
            known_features.append(feat)
            known_names.append(category)
            known_categories.append(cat_type)

        print(f"  ✓ {category}: {len(person_features)} images → {1 + min(3, len(person_features))} features stored")

    if not known_names:
        print("ERROR: No features built.")
        sys.exit(1)

    try:
        with open(ENCODINGS_CACHE, 'wb') as f:
            pickle.dump({'features':   known_features,
                         'names':      known_names,
                         'categories': known_categories}, f)
        print(f"\n✓ Cache saved → {ENCODINGS_CACHE}")
        print("  (Next run loads instantly)\n")
    except Exception as e:
        print(f"⚠ Cache save failed: {e}")

    print(f"TOTAL: {len(known_names)} features | {len(set(known_names))} person(s)\n")
    return known_features, known_names, known_categories


# ================================================================
#  STAGE 3 — FACE RECOGNITION THREAD
#  Runs detection + recognition in background
# ================================================================
class FaceProcessor:
    def __init__(self, engine, known_features, known_names, known_categories):
        self.engine           = engine
        self.known_features   = known_features
        self.known_names      = known_names
        self.known_categories = known_categories

        self.input_queue  = Queue(maxsize=1)
        self.output_queue = Queue(maxsize=1)

        self.face_boxes      = []
        self.face_names      = []
        self.face_categories = []
        self.face_scores     = []

        self._stop   = Event()
        self._thread = Thread(target=self._process_loop, daemon=True)
        self._thread.start()

    def _process_loop(self):
        while not self._stop.is_set():
            try:
                frame = self.input_queue.get(timeout=0.05)
            except Empty:
                continue

            try:
                # ── STAGE 2: Face Detection ──────────────────
                faces = self.engine.detect_faces(frame)

                boxes      = []
                names      = []
                categories = []
                scores     = []

                # ── STAGE 3: Face Recognition ────────────────
                for face in faces:
                    feature = self.engine.get_feature(frame, face)

                    # Compare against all known features
                    person_votes  = {}
                    person_best_s = {}

                    for i, known_feat in enumerate(self.known_features):
                        sim   = self.engine.compare(feature, known_feat)
                        pname = self.known_names[i]

                        if sim >= SIMILARITY_THRESHOLD:
                            person_votes.setdefault(pname, 0)
                            person_best_s.setdefault(pname, 0.0)
                            person_votes[pname] += 1
                            if sim > person_best_s[pname]:
                                person_best_s[pname] = sim

                    name     = "UNKNOWN"
                    category = "UNKNOWN"
                    score    = 0.0

                    if person_votes:
                        best_person = max(person_votes, key=person_votes.get)
                        vote_count  = person_votes[best_person]
                        best_score  = person_best_s[best_person]

                        if vote_count >= MIN_MATCH_COUNT:
                            name  = best_person
                            score = best_score
                            # Find category
                            for i, n in enumerate(self.known_names):
                                if n == best_person:
                                    category = self.known_categories[i]
                                    break
                            print(f"  ✓ {name} | votes={vote_count} sim={score:.2f}")
                        else:
                            print(f"  ✗ Rejected: {best_person} votes={vote_count} sim={best_score:.2f}")

                    # face[0:4] = x, y, w, h
                    boxes.append(face)
                    names.append(name)
                    categories.append(category)
                    scores.append(score)

                if self.output_queue.full():
                    try: self.output_queue.get_nowait()
                    except Empty: pass
                self.output_queue.put_nowait((boxes, names, categories, scores))

            except Exception as e:
                print(f"  Processor error: {e}")

    def submit_frame(self, frame):
        if self.input_queue.full():
            try: self.input_queue.get_nowait()
            except Empty: pass
        try: self.input_queue.put_nowait(frame)
        except Exception: pass

    def clear_results(self):
        self.face_boxes      = []
        self.face_names      = []
        self.face_categories = []
        self.face_scores     = []

    def get_results(self):
        try:
            boxes, names, cats, scores = self.output_queue.get_nowait()
            self.face_boxes      = boxes
            self.face_names      = names
            self.face_categories = cats
            self.face_scores     = scores
        except Empty:
            pass
        return self.face_boxes, self.face_names, self.face_categories, self.face_scores

    def reload(self, known_features, known_names, known_categories):
        self.known_features   = known_features
        self.known_names      = known_names
        self.known_categories = known_categories

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)


# ================================================================
#  DRAW HELPER
#  YuNet returns [x, y, w, h, ...landmarks..., score]
# ================================================================
def draw_face(frame, face_box, name, category, score):
    x, y, w, h = int(face_box[0]), int(face_box[1]), int(face_box[2]), int(face_box[3])

    if category == "THREAT":
        color = (0, 0, 255)       # Red
    elif category == "FAMILY":
        color = (0, 255, 0) if score >= 0.55 else (0, 180, 0)
    else:
        color = (0, 165, 255)     # Orange

    # Bounding box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, FRAME_THICKNESS)

    # Label background
    cv2.rectangle(frame, (x, y + h - 50), (x + w, y + h), color, cv2.FILLED)

    # Name
    cv2.putText(frame, name,
                (x + 5, y + h - 28),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), FONT_THICKNESS)

    # Score
    if score > 0:
        cv2.putText(frame, f"{score*100:.0f}%",
                    (x + 5, y + h - 8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

    # Draw 5 landmarks (eyes, nose, mouth corners)
    landmark_color = (255, 255, 0)
    for i in range(5):
        lx = int(face_box[4 + i * 2])
        ly = int(face_box[4 + i * 2 + 1])
        cv2.circle(frame, (lx, ly), 2, landmark_color, -1)

    return color


# ================================================================
#  MAIN — Full Pipeline
# ================================================================
print("\n" + "="*60)
print("  THREAT DETECTION — OpenCV DNN Pipeline")
print("  Motion → Face Detection → Recognition → Alert")
print("="*60)
print(f"  Models   : YuNet + SFace (ONNX)")
print(f"  Threshold: {SIMILARITY_THRESHOLD} sim | {MIN_MATCH_COUNT} votes")
print(f"  Cooldowns: Threat={THREAT_SAVE_COOLDOWN}s | Unknown={UNKNOWN_SAVE_COOLDOWN}s")
print("="*60 + "\n")

# Verify models folder
os.makedirs(MODELS_DIR,       exist_ok=True)
os.makedirs(UNKNOWN_SAVE_DIR, exist_ok=True)
os.makedirs(THREAT_SAVE_DIR,  exist_ok=True)

# Init DNN engine first
print("Loading DNN models...")
engine = DNNFaceEngine()
print("✓ YuNet + SFace loaded\n")

# Load/build encodings
known_features, known_names, known_categories = load_known_faces(engine)

# Init camera
print("Initialising camera...")
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (DISPLAY_WIDTH, DISPLAY_HEIGHT), "format": "BGR888"},
    controls={"FrameRate": 30}
)
picam2.configure(config)

picam2.start()

time.sleep(2)
print("Camera ready!\n")

# Init pipeline stages
motion_detector = MotionDetector()
processor       = FaceProcessor(engine, known_features, known_names, known_categories)

frame_count       = 0
last_unknown_save = 0
last_threat_save  = {}

fps_start   = time.time()
fps_count   = 0
current_fps = 0.0

cv2.namedWindow("Threat Detection", cv2.WINDOW_NORMAL)

print("="*60)
print("  ACTIVE — 'q' quit | 'r' rebuild cache")
print("  Pipeline: Motion → Face → Recognition → Alert")
print("="*60 + "\n")

try:
    while True:
        frame = picam2.capture_array()
        frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        # Camera outputs BGR888 directly — no conversion needed

        # ══════════════════════════════════════════════════
        # STAGE 1 — MOTION DETECTION
        # ══════════════════════════════════════════════════
        motion = motion_detector.detect(frame)

        if motion:
            # ═══════════════════════════════════════════════
            # STAGE 2 — FACE DETECTION  (every Nth frame)
            # STAGE 3 — FACE RECOGNITION (background thread)
            # ═══════════════════════════════════════════════
            if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                processor.submit_frame(frame.copy())
        else:
            processor.clear_results()

        face_boxes, names, categories, scores = processor.get_results()

        current_time = time.time()

        # ══════════════════════════════════════════════════
        # STAGE 4 — THREAT ALERT + DRAW
        # ══════════════════════════════════════════════════
        for idx, (face_box, name, category) in enumerate(
                zip(face_boxes, names, categories)):

            score = scores[idx] if idx < len(scores) else 0.0
            x, y, w, h = int(face_box[0]), int(face_box[1]), int(face_box[2]), int(face_box[3])

            # Save logic
            if category == "THREAT":
                last_saved = last_threat_save.get(name, 0)
                if (current_time - last_saved) >= THREAT_SAVE_COOLDOWN:
                    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = os.path.join(THREAT_SAVE_DIR, f"threat_{name}_{ts}.jpg")
                    cv2.imwrite(path, frame)
                    last_threat_save[name] = current_time
                    print(f"🚨 THREAT: {name} (sim={score:.2f}) saved")

            elif category == "UNKNOWN":
                if (current_time - last_unknown_save) >= UNKNOWN_SAVE_COOLDOWN:
                    face_crop = frame[y:y+h, x:x+w]
                    if face_crop.size > 0:
                        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                        path = os.path.join(UNKNOWN_SAVE_DIR, f"unknown_{ts}.jpg")
                        cv2.imwrite(path, face_crop)
                        last_unknown_save = current_time
                        print(f"❓ Unknown saved")

            draw_face(frame, face_box, name, category, score)

        # ── HUD ───────────────────────────────────────────
        fps_count += 1
        if fps_count >= 20:
            current_fps = fps_count / (time.time() - fps_start)
            fps_start   = time.time()
            fps_count   = 0

        cv2.putText(frame, f"FPS: {current_fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Faces: {len(face_boxes)}",
                    (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        motion_text, motion_color = motion_detector.status()
        cv2.putText(frame, motion_text,
                    (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.6, motion_color, 2)

        stage = "SCANNING FACES" if motion else "IDLE — WATCHING FOR MOTION"
        cv2.putText(frame, stage,
                    (10, DISPLAY_HEIGHT - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 0) if motion else (120, 120, 120), 1)

        cv2.imshow("Threat Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            print("\n⚙️  Rebuilding cache...")
            known_features, known_names, known_categories = load_known_faces(engine, force_rebuild=True)
            processor.reload(known_features, known_names, known_categories)
            print("✓ Reloaded live.\n")

        frame_count += 1

except KeyboardInterrupt:
    print("\nShutting down...")
finally:
    processor.stop()
    cv2.destroyAllWindows()
    picam2.stop()
    print("✓ System stopped.\n")
