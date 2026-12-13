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
import RPi.GPIO as GPIO

# ================================================================
#  GPIO CONFIGURATION
# ================================================================
STM_SIGNAL_PIN = 16 # Pi GPIO pin 18 → STM32 PA0

def setup_gpio():
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(STM_SIGNAL_PIN, GPIO.OUT)
    GPIO.output(STM_SIGNAL_PIN, GPIO.LOW)
    print(f"GPIO ready — STM32 signal on BCM pin {STM_SIGNAL_PIN}\n")

def stm_high():
    GPIO.output(STM_SIGNAL_PIN, GPIO.HIGH)

def stm_low():
    GPIO.output(STM_SIGNAL_PIN, GPIO.LOW)

def ask_user_prompt(name, category):
    """
    Runs in background thread — does NOT block camera loop.
    1. Immediately sets STM32 pin HIGH  → buzzer starts on STM32
    2. Asks terminal: Do you know this person?
    3. If YES → pin LOW  → buzzer stops
    4. If NO  → pin stays HIGH → keeps asking
    """
    def _prompt():
        try:
            print("\n" + "="*48)
            if category == "THREAT":
                print(f"  !! THREAT DETECTED: {name} !!")
            else:
                print(f"  !! UNKNOWN PERSON DETECTED !!")
            print("="*48)

            # Turn buzzer ON immediately
            stm_high()
            print("  BUZZER ON — answer to stop it")

            while True:
                print("  Do you know this person? (yes/no): ", end="", flush=True)
                try:
                    answer = input().strip().lower()
                except EOFError:
                    answer = ""

                if answer in ("y", "yes"):
                    stm_low()
                    print("  >> Known person confirmed — BUZZER OFF\n")
                    break
                else:
                    stm_high()   # ensure still HIGH
                    print("  >> Not recognised — BUZZER CONTINUES...\n")

        except Exception as e:
            print(f"  Prompt error: {e}")
            stm_low()   # safe fallback

    Thread(target=_prompt, daemon=True).start()


# ================================================================
#  PATHS
# ================================================================
KNOWN_FACES_DIR  = "/home/suraj_ec/Desktop/face_rec/known_faces"
UNKNOWN_SAVE_DIR = "/home/suraj_ec/Desktop/face_rec/unknown_persons"
THREAT_SAVE_DIR  = "/home/suraj_ec/Desktop/face_rec/threat_persons"
ENCODINGS_CACHE  = "/home/suraj_ec/Desktop/face_rec/face_encodings_cache.pkl"
MODELS_DIR       = "/home/suraj_ec/Desktop/face_rec/models"
DETECTOR_MODEL   = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
RECOGNIZER_MODEL = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")

# ================================================================
#  ACCURACY SETTINGS
# ================================================================
SIMILARITY_THRESHOLD = 0.39
MIN_MATCH_COUNT      = 2

# ================================================================
#  PERFORMANCE SETTINGS
# ================================================================
PROCESS_EVERY_N_FRAMES = 5
DISPLAY_WIDTH          = 640
DISPLAY_HEIGHT         = 480
FRAME_THICKNESS        = 2
FONT_THICKNESS         = 1

# ================================================================
#  SAVE COOLDOWNS
# ================================================================
THREAT_SAVE_COOLDOWN  = 30
UNKNOWN_SAVE_COOLDOWN = 20

# ================================================================
#  SAVE SCALE — 0.5 = 320x240, no lag
# ================================================================
SAVE_SCALE = 0.5

# ================================================================
#  MOTION DETECTION
# ================================================================
MOTION_THRESHOLD = 500
MOTION_BLUR_SIZE = 5
MOTION_COOLDOWN  = 3.0
MOTION_RESIZE    = 0.15


# ================================================================
#  ASYNC IMAGE SAVER — non-blocking
# ================================================================
def save_image_async(path, frame, scale=SAVE_SCALE):
    def _save():
        try:
            if scale < 1.0:
                h, w = frame.shape[:2]
                small = cv2.resize(frame, (int(w*scale), int(h*scale)),
                                   interpolation=cv2.INTER_AREA)
            else:
                small = frame
            cv2.imwrite(path, small)
        except Exception as e:
            print(f"  Save error: {e}")
    Thread(target=_save, daemon=True).start()


# ================================================================
#  STAGE 1 — MOTION DETECTOR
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
        delta           = cv2.absdiff(self.prev_frame, gray)
        self.prev_frame = gray
        _, thresh       = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)
        changed         = cv2.countNonZero(thresh)
        if changed >= MOTION_THRESHOLD:
            self.last_motion   = now
            self.motion_active = True
        elif (now - self.last_motion) > MOTION_COOLDOWN:
            self.motion_active = False
        return self.motion_active

    def status(self):
        if self.motion_active:
            return "MOTION", (0, 220, 255)
        return "IDLE",   (100, 100, 100)


# ================================================================
#  STAGE 2+3 — DNN FACE ENGINE (YuNet + SFace)
# ================================================================
class DNNFaceEngine:
    def __init__(self):
        for path in [DETECTOR_MODEL, RECOGNIZER_MODEL]:
            if not os.path.exists(path):
                print(f"ERROR: Model not found -> {path}")
                GPIO.cleanup()
                sys.exit(1)
        self.detector = cv2.FaceDetectorYN.create(
            DETECTOR_MODEL, "",
            (DISPLAY_WIDTH, DISPLAY_HEIGHT),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5
        )
        self.recognizer = cv2.FaceRecognizerSF.create(RECOGNIZER_MODEL, "")

    def set_input_size(self, w, h):
        self.detector.setInputSize((w, h))

    def detect_faces(self, frame):
        h, w = frame.shape[:2]
        self.set_input_size(w, h)
        _, faces = self.detector.detect(frame)
        return [] if faces is None else faces

    def get_feature(self, frame, face_box):
        aligned = self.recognizer.alignCrop(frame, face_box)
        return self.recognizer.feature(aligned)

    def compare(self, feat1, feat2):
        return self.recognizer.match(feat1, feat2, cv2.FaceRecognizerSF_FR_COSINE)


# ================================================================
#  BUILD / LOAD ENCODINGS
# ================================================================
def load_known_faces(engine, force_rebuild=False):
    if not force_rebuild and os.path.exists(ENCODINGS_CACHE):
        try:
            print("Loading cached encodings...")
            with open(ENCODINGS_CACHE, 'rb') as f:
                data = pickle.load(f)
            print(f"Cache: {len(data['names'])} encoding(s) | "
                  f"{len(set(data['names']))} person(s)\n")
            return data['features'], data['names'], data['categories']
        except Exception as e:
            print(f"Cache failed ({e}), rebuilding...")

    print("Building encodings (one-time)...")
    if not os.path.exists(KNOWN_FACES_DIR):
        print("ERROR: known_faces/ not found!")
        GPIO.cleanup(); sys.exit(1)

    categories = [d for d in os.listdir(KNOWN_FACES_DIR)
                  if os.path.isdir(os.path.join(KNOWN_FACES_DIR, d))]
    if not categories:
        print("ERROR: No person folders!")
        GPIO.cleanup(); sys.exit(1)

    print(f"Folders: {categories}\n")
    known_features=[]; known_names=[]; known_categories=[]

    for category in categories:
        cat_path        = os.path.join(KNOWN_FACES_DIR, category)
        cat_type        = "THREAT" if category.lower() == "intruder" else "FAMILY"
        images          = [f for f in os.listdir(cat_path)
                           if f.lower().endswith(('.jpg','.jpeg','.png'))]
        person_features = []
        print(f"  [{cat_type}] {category}: {len(images)} image(s)")

        for filename in images:
            path = os.path.join(cat_path, filename)
            try:
                img = cv2.imread(path)
                if img is None:
                    print(f"    Cannot read: {filename}"); continue
                for scale in [1.0, 1.5, 2.0]:
                    img_s = cv2.resize(img,(0,0),fx=scale,fy=scale) if scale!=1.0 else img
                    faces = engine.detect_faces(img_s)
                    if len(faces) > 0:
                        person_features.append(engine.get_feature(img_s, faces[0]))
                        print(f"    OK {filename}")
                        break
                else:
                    print(f"    No face: {filename}")
            except Exception as e:
                print(f"    Error {filename}: {e}")

        if not person_features:
            print(f"  Skipping {category}"); continue

        known_features.append(np.mean(person_features, axis=0))
        known_names.append(category); known_categories.append(cat_type)
        for feat in person_features[:4]:
            known_features.append(feat)
            known_names.append(category); known_categories.append(cat_type)
        print(f"  OK {category}: {len(person_features)} imgs -> "
              f"{1+min(4,len(person_features))} features\n")

    if not known_names:
        print("ERROR: No features built.")
        GPIO.cleanup(); sys.exit(1)

    try:
        with open(ENCODINGS_CACHE,'wb') as f:
            pickle.dump({'features':known_features,'names':known_names,
                         'categories':known_categories}, f)
        print(f"Cache saved -> {ENCODINGS_CACHE}\n")
    except Exception as e:
        print(f"Cache save failed: {e}")

    print(f"TOTAL: {len(known_names)} features | {len(set(known_names))} person(s)\n")
    return known_features, known_names, known_categories


# ================================================================
#  FACE PROCESSOR THREAD
# ================================================================
class FaceProcessor:
    def __init__(self, engine, known_features, known_names, known_categories):
        self.engine=engine; self.known_features=known_features
        self.known_names=known_names; self.known_categories=known_categories
        self.input_queue=Queue(maxsize=1); self.output_queue=Queue(maxsize=1)
        self.face_boxes=[]; self.face_names=[]; self.face_categories=[]; self.face_scores=[]
        self._stop=Event()
        self._thread=Thread(target=self._process_loop, daemon=True)
        self._thread.start()

    def _process_loop(self):
        while not self._stop.is_set():
            try:
                frame = self.input_queue.get(timeout=0.05)
            except Empty:
                continue
            try:
                faces=self.engine.detect_faces(frame)
                boxes=[]; names=[]; categories=[]; scores=[]
                for face in faces:
                    feature=self.engine.get_feature(frame, face)
                    person_votes={}; person_best_s={}
                    for i, known_feat in enumerate(self.known_features):
                        sim=self.engine.compare(feature, known_feat)
                        pname=self.known_names[i]
                        if sim >= SIMILARITY_THRESHOLD:
                            person_votes.setdefault(pname,0)
                            person_best_s.setdefault(pname,0.0)
                            person_votes[pname]+=1
                            if sim>person_best_s[pname]: person_best_s[pname]=sim
                    name="UNKNOWN"; category="UNKNOWN"; score=0.0
                    if person_votes:
                        best=max(person_votes, key=person_votes.get)
                        vc=person_votes[best]; bs=person_best_s[best]
                        if vc >= MIN_MATCH_COUNT:
                            name=best; score=bs
                            for i,n in enumerate(self.known_names):
                                if n==best: category=self.known_categories[i]; break
                            print(f"  Match: {name} votes={vc} sim={score:.3f}")
                        else:
                            print(f"  Borderline: {best} votes={vc} sim={bs:.3f}")
                    boxes.append(face); names.append(name)
                    categories.append(category); scores.append(score)
                if self.output_queue.full():
                    try: self.output_queue.get_nowait()
                    except Empty: pass
                self.output_queue.put_nowait((boxes,names,categories,scores))
            except Exception as e:
                print(f"  Processor error: {e}")

    def submit_frame(self, frame):
        if self.input_queue.full():
            try: self.input_queue.get_nowait()
            except Empty: pass
        try: self.input_queue.put_nowait(frame)
        except Exception: pass

    def clear_results(self):
        self.face_boxes=[]; self.face_names=[]
        self.face_categories=[]; self.face_scores=[]

    def get_results(self):
        try:
            boxes,names,cats,scores=self.output_queue.get_nowait()
            self.face_boxes=boxes; self.face_names=names
            self.face_categories=cats; self.face_scores=scores
        except Empty: pass
        return self.face_boxes,self.face_names,self.face_categories,self.face_scores

    def reload(self, kf, kn, kc):
        self.known_features=kf; self.known_names=kn; self.known_categories=kc

    def stop(self):
        self._stop.set(); self._thread.join(timeout=2)


# ================================================================
#  DRAW HELPER
# ================================================================
def draw_face(frame, face_box, name, category, score):
    x=int(face_box[0]); y=int(face_box[1])
    w=int(face_box[2]); h=int(face_box[3])
    if category=="THREAT":          color=(0,0,255)
    elif category=="FAMILY":        color=(0,255,0) if score>=0.40 else (0,180,0)
    else:                           color=(0,165,255)
    cv2.rectangle(frame,(x,y),(x+w,y+h),color,FRAME_THICKNESS)
    cv2.rectangle(frame,(x,y+h-50),(x+w,y+h),color,cv2.FILLED)
    cv2.putText(frame,name,(x+5,y+h-28),
                cv2.FONT_HERSHEY_DUPLEX,0.6,(255,255,255),FONT_THICKNESS)
    if score>0:
        cv2.putText(frame,f"{score*100:.0f}%",(x+5,y+h-8),
                    cv2.FONT_HERSHEY_DUPLEX,0.5,(255,255,255),1)
    for i in range(5):
        lx=int(face_box[4+i*2]); ly=int(face_box[4+i*2+1])
        cv2.circle(frame,(lx,ly),2,(255,255,0),-1)


# ================================================================
#  MAIN
# ================================================================
print("\n" + "="*60)
print("  THREAT DETECTION — OpenCV DNN + STM32 Alert")
print("  Motion -> Face Detection -> Recognition -> STM32 Buzzer")
print("="*60)
print(f"  Threshold : {SIMILARITY_THRESHOLD} | Votes: {MIN_MATCH_COUNT}")
print(f"  STM signal: BCM pin {STM_SIGNAL_PIN}")
print("="*60 + "\n")

os.makedirs(MODELS_DIR,       exist_ok=True)
os.makedirs(UNKNOWN_SAVE_DIR, exist_ok=True)
os.makedirs(THREAT_SAVE_DIR,  exist_ok=True)

# Setup GPIO first
setup_gpio()

print("Loading DNN models...")
engine = DNNFaceEngine()
print("YuNet + SFace loaded\n")

known_features, known_names, known_categories = load_known_faces(engine)

print("Initialising camera...")
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (DISPLAY_WIDTH, DISPLAY_HEIGHT), "format": "BGR888"},
    controls={"FrameRate": 30}
)
picam2.configure(config)
picam2.start()
picam2.set_controls({"AwbEnable": True})
time.sleep(2)
print("Camera ready!\n")

motion_detector   = MotionDetector()
processor         = FaceProcessor(engine, known_features, known_names, known_categories)
frame_count       = 0
last_unknown_save = 0
last_threat_save  = {}
fps_start         = time.time()
fps_count         = 0
current_fps       = 0.0

cv2.namedWindow("Threat Detection", cv2.WINDOW_NORMAL)

print("="*60)
print("  ACTIVE — q=quit | r=rebuild cache")
print("="*60 + "\n")

try:
    while True:
        frame = picam2.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # STAGE 1 — Motion
        motion = motion_detector.detect(frame)
        if motion:
            if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                processor.submit_frame(frame.copy())
        else:
            processor.clear_results()

        face_boxes, names, categories, scores = processor.get_results()
        current_time = time.time()

        # STAGE 4 — Save + STM32 Alert
        for idx, (face_box, name, category) in enumerate(
                zip(face_boxes, names, categories)):
            score = scores[idx] if idx < len(scores) else 0.0
            x=int(face_box[0]); y=int(face_box[1])
            w=int(face_box[2]); h=int(face_box[3])

            if category == "THREAT":
                last_saved = last_threat_save.get(name, 0)
                if (current_time - last_saved) >= THREAT_SAVE_COOLDOWN:
                    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = os.path.join(THREAT_SAVE_DIR, f"threat_{name}_{ts}.jpg")
                    save_image_async(path, frame)
                    last_threat_save[name] = current_time
                    print(f"THREAT: {name} sim={score:.2f} — saved")
                    ask_user_prompt(name, "THREAT")   # buzzer ON + prompt

            elif category == "UNKNOWN":
                if (current_time - last_unknown_save) >= UNKNOWN_SAVE_COOLDOWN:
                    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = os.path.join(UNKNOWN_SAVE_DIR, f"unknown_{ts}.jpg")
                    save_image_async(path, frame)     # full frame at 50%
                    last_unknown_save = current_time
                    print("Unknown person — saved")
                    ask_user_prompt(name, "UNKNOWN")  # buzzer ON + prompt

            draw_face(frame, face_box, name, category, score)

        # HUD
        fps_count += 1
        if fps_count >= 20:
            current_fps = fps_count / (time.time() - fps_start)
            fps_start=time.time(); fps_count=0

        motion_text, motion_color = motion_detector.status()
        cv2.putText(frame, f"FPS: {current_fps:.1f}",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        cv2.putText(frame, f"Faces: {len(face_boxes)}",
                    (10,58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
        cv2.putText(frame, motion_text,
                    (10,86), cv2.FONT_HERSHEY_SIMPLEX, 0.6, motion_color, 2)
        stage = "SCANNING" if motion else "IDLE — WATCHING"
        cv2.putText(frame, stage,
                    (10,DISPLAY_HEIGHT-12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0,255,0) if motion else (120,120,120), 1)
        # Show STM32 pin state on HUD
        stm_state = "HIGH" if GPIO.input(STM_SIGNAL_PIN) else "LOW"
        stm_color = (0,0,255) if stm_state=="HIGH" else (0,255,0)
        cv2.putText(frame, f"STM:{stm_state}",
                    (DISPLAY_WIDTH-120,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, stm_color, 2)

        cv2.imshow("Threat Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            print("\nRebuilding cache...")
            known_features, known_names, known_categories = load_known_faces(engine, force_rebuild=True)
            processor.reload(known_features, known_names, known_categories)
            print("Reloaded.\n")

        frame_count += 1

except KeyboardInterrupt:
    print("\nShutting down...")
finally:
    stm_low()   # ensure pin LOW on exit
    processor.stop()
    cv2.destroyAllWindows()
    picam2.stop()
    GPIO.cleanup()
    print("GPIO cleaned up")
    print("System stopped.\n")