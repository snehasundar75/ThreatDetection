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
STM_SIGNAL_PIN = 16   # Pi GPIO pin (BCM 16) → STM32 PA0
BUTTON_PIN     = 18   # Pushbutton input (BCM 18) — press to silence buzzer

# Global stop event — signals ALL background threads to exit cleanly
_shutdown = Event()

def setup_gpio():
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(STM_SIGNAL_PIN, GPIO.OUT)
    GPIO.output(STM_SIGNAL_PIN, GPIO.LOW)
    # Button wired: GPIO18 → button → GND (active-low)
    GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    print(f"GPIO ready — STM32 signal on BCM pin {STM_SIGNAL_PIN}")
    print(f"           — Silence button on BCM pin {BUTTON_PIN}\n")

def stm_high():
    try:
        GPIO.output(STM_SIGNAL_PIN, GPIO.HIGH)
    except Exception:
        pass  # silently ignore if GPIO already cleaned up

def stm_low():
    try:
        GPIO.output(STM_SIGNAL_PIN, GPIO.LOW)
    except Exception:
        pass  # silently ignore if GPIO already cleaned up


# ================================================================
#  BUTTON MONITOR THREAD
#  Stops cleanly when _shutdown is set BEFORE GPIO.cleanup() runs.
# ================================================================
def start_button_monitor():
    def _monitor():
        button_was_pressed = False
        while not _shutdown.is_set():          # <-- exits loop on shutdown
            try:
                pressed = (GPIO.input(BUTTON_PIN) == GPIO.LOW)
                if pressed and not button_was_pressed:
                    stm_low()
                    print("\n  >> BUTTON PRESSED — BUZZER OFF (STM32 pin LOW)\n")
                    button_was_pressed = True
                elif not pressed:
                    button_was_pressed = False
            except Exception as e:
                # Only print if we're NOT shutting down (avoids spam on exit)
                if not _shutdown.is_set():
                    print(f"  Button monitor error: {e}")
                break                          # exit thread on any GPIO error
            time.sleep(0.05)

    t = Thread(target=_monitor, daemon=True)
    t.start()
    return t


# ================================================================
#  TERMINAL PROMPT (background — does NOT block camera)
# ================================================================
def ask_user_prompt(name, category):
    def _prompt():
        try:
            print("\n" + "="*50)
            if category == "THREAT":
                print(f"  !! THREAT DETECTED: {name} !!")
            else:
                print(f"  !! UNKNOWN PERSON (present >{UNKNOWN_CONFIRM_SECONDS:.0f}s) !!")
            print("="*50)

            stm_high()
            print("  BUZZER ON")
            print("  Stop it by:  pressing the button  OR  typing 'yes' below")

            while not _shutdown.is_set():
                # Check if button already silenced the buzzer
                try:
                    already_low = (GPIO.input(STM_SIGNAL_PIN) == GPIO.LOW)
                except Exception:
                    break
                if already_low:
                    print("  >> Buzzer already silenced by button press.\n")
                    break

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
                    try:
                        already_low = (GPIO.input(STM_SIGNAL_PIN) == GPIO.LOW)
                    except Exception:
                        break
                    if already_low:
                        print("  >> Buzzer already silenced by button press.\n")
                        break
                    stm_high()
                    print("  >> Not recognised — BUZZER CONTINUES...\n")
                    print("     (press button or type 'yes' to silence)\n")

        except Exception as e:
            print(f"  Prompt error: {e}")
        finally:
            stm_low()   # always safe-low on prompt thread exit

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
#  UNKNOWN PERSON CONFIRMATION WINDOW
#  STM32 signal fires only after an unknown face is continuously
#  present for at least this many seconds.
# ================================================================
UNKNOWN_CONFIRM_SECONDS = 3.0

# ================================================================
#  SAVE SCALE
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
#  ASYNC IMAGE SAVER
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
def draw_face(frame, face_box, name, category, score, countdown=None):
    x=int(face_box[0]); y=int(face_box[1])
    w=int(face_box[2]); h=int(face_box[3])
    if category=="THREAT":
        color=(0,0,255)
    elif category=="FAMILY":
        color=(0,255,0) if score>=0.40 else (0,180,0)
    else:
        color=(0,165,255) if countdown is None else (0,220,255)
    cv2.rectangle(frame,(x,y),(x+w,y+h),color,FRAME_THICKNESS)
    cv2.rectangle(frame,(x,y+h-50),(x+w,y+h),color,cv2.FILLED)
    cv2.putText(frame,name,(x+5,y+h-28),
                cv2.FONT_HERSHEY_DUPLEX,0.6,(255,255,255),FONT_THICKNESS)
    if score>0:
        cv2.putText(frame,f"{score*100:.0f}%",(x+5,y+h-8),
                    cv2.FONT_HERSHEY_DUPLEX,0.5,(255,255,255),1)
    if countdown is not None:
        cv2.putText(frame, f"ALERT IN {countdown:.1f}s", (x, y-8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, (0,220,255), 2)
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
print(f"  Threshold   : {SIMILARITY_THRESHOLD} | Votes: {MIN_MATCH_COUNT}")
print(f"  STM signal  : BCM pin {STM_SIGNAL_PIN}")
print(f"  Button      : BCM pin {BUTTON_PIN}  (press to silence buzzer)")
print(f"  Unknown hold: {UNKNOWN_CONFIRM_SECONDS}s continuous presence before alert")
print("="*60 + "\n")

os.makedirs(MODELS_DIR,       exist_ok=True)
os.makedirs(UNKNOWN_SAVE_DIR, exist_ok=True)
os.makedirs(THREAT_SAVE_DIR,  exist_ok=True)

setup_gpio()
btn_thread = start_button_monitor()   # keep reference for clean join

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

# Unknown person 6-second tracking
unknown_first_seen = None
unknown_alerted    = False

cv2.namedWindow("Threat Detection", cv2.WINDOW_NORMAL)

print("="*60)
print("  ACTIVE — q=quit | r=rebuild cache")
print(f"  Unknown must remain visible {UNKNOWN_CONFIRM_SECONDS}s to trigger STM32")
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
            if unknown_first_seen is not None:
                print("  Motion ended — unknown timer reset")
            unknown_first_seen = None
            unknown_alerted    = False

        face_boxes, names, categories, scores = processor.get_results()
        current_time = time.time()

        # --------------------------------------------------------
        #  Unknown presence tracking (6-second confirmation)
        # --------------------------------------------------------
        unknown_present = any(cat == "UNKNOWN" for cat in categories)

        if unknown_present:
            if unknown_first_seen is None:
                unknown_first_seen = current_time
                unknown_alerted    = False
                print(f"  Unknown face appeared — {UNKNOWN_CONFIRM_SECONDS}s timer started")

            elapsed = current_time - unknown_first_seen

            if elapsed >= UNKNOWN_CONFIRM_SECONDS and not unknown_alerted:
                unknown_alerted = True
                print(f"  !! Unknown confirmed after {elapsed:.1f}s — triggering STM32 !!")
                if (current_time - last_unknown_save) >= UNKNOWN_SAVE_COOLDOWN:
                    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = os.path.join(UNKNOWN_SAVE_DIR, f"unknown_{ts}.jpg")
                    save_image_async(path, frame)
                    last_unknown_save = current_time
                ask_user_prompt("UNKNOWN", "UNKNOWN")
        else:
            if unknown_first_seen is not None:
                elapsed = current_time - unknown_first_seen
                print(f"  Unknown face left after {elapsed:.1f}s — timer reset")
            unknown_first_seen = None
            unknown_alerted    = False

        # --------------------------------------------------------
        #  Draw + THREAT handling (fires immediately, no delay)
        # --------------------------------------------------------
        for idx, (face_box, name, category) in enumerate(
                zip(face_boxes, names, categories)):
            score = scores[idx] if idx < len(scores) else 0.0

            if category == "THREAT":
                last_saved = last_threat_save.get(name, 0)
                if (current_time - last_saved) >= THREAT_SAVE_COOLDOWN:
                    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = os.path.join(THREAT_SAVE_DIR, f"threat_{name}_{ts}.jpg")
                    save_image_async(path, frame)
                    last_threat_save[name] = current_time
                    print(f"THREAT: {name} sim={score:.2f} — saved + alerting STM32")
                    ask_user_prompt(name, "THREAT")

            countdown = None
            if category == "UNKNOWN" and unknown_first_seen is not None and not unknown_alerted:
                remaining = UNKNOWN_CONFIRM_SECONDS - (current_time - unknown_first_seen)
                countdown = max(0.0, remaining)

            draw_face(frame, face_box, name, category, score, countdown)

        # --------------------------------------------------------
        #  HUD
        # --------------------------------------------------------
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

        # Unknown confirmation progress bar
        if unknown_first_seen is not None:
            elapsed   = current_time - unknown_first_seen
            progress  = min(elapsed / UNKNOWN_CONFIRM_SECONDS, 1.0)
            bar_w     = 200
            filled    = int(bar_w * progress)
            bar_color = (0,0,255) if unknown_alerted else (0,220,255)
            cv2.rectangle(frame, (10,100), (10+bar_w, 116), (50,50,50), -1)
            cv2.rectangle(frame, (10,100), (10+filled, 116), bar_color, -1)
            label = "!! ALERTED !!" if unknown_alerted else f"UNK {elapsed:.1f}/{UNKNOWN_CONFIRM_SECONDS:.0f}s"
            cv2.putText(frame, label, (10,132),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, bar_color, 1)

        stage = "SCANNING" if motion else "IDLE — WATCHING"
        cv2.putText(frame, stage,
                    (10,DISPLAY_HEIGHT-12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0,255,0) if motion else (120,120,120), 1)

        stm_state = "HIGH" if GPIO.input(STM_SIGNAL_PIN) else "LOW"
        stm_color = (0,0,255) if stm_state=="HIGH" else (0,255,0)
        cv2.putText(frame, f"STM:{stm_state}",
                    (DISPLAY_WIDTH-120,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, stm_color, 2)

        btn_state = "PRESSED" if GPIO.input(BUTTON_PIN) == GPIO.LOW else "READY"
        btn_color = (0,255,255) if btn_state=="PRESSED" else (180,180,180)
        cv2.putText(frame, f"BTN:{btn_state}",
                    (DISPLAY_WIDTH-140,58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, btn_color, 1)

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
    # ── ORDER MATTERS ──────────────────────────────────────────
    # 1. Signal all threads to stop FIRST
    _shutdown.set()
    # 2. Wait briefly for button thread to exit cleanly
    btn_thread.join(timeout=1.0)
    # 3. Now safe to touch GPIO
    stm_low()
    processor.stop()
    cv2.destroyAllWindows()
    picam2.stop()
    GPIO.cleanup()
    print("GPIO cleaned up")
    print("System stopped.\n")