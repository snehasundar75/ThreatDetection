import RPi.GPIO as GPIO
import time
import os
import sys
import cv2
import numpy as np
from datetime import datetime
import pickle
from picamera2 import Picamera2
from threading import Thread, Event
from queue import Queue, Empty


# ===============================
# GPIO SETUP
# ===============================
PIR_PIN = 17
STM_SIGNAL_PIN = 18

GPIO.setmode(GPIO.BCM)
GPIO.setup(PIR_PIN, GPIO.IN)
GPIO.setup(STM_SIGNAL_PIN, GPIO.OUT)
GPIO.output(STM_SIGNAL_PIN, GPIO.LOW)

print("System Ready. Waiting for motion...")


# ===============================
# DISPLAY FIX
# ===============================
os.environ["DISPLAY"] = ":0"
os.environ["QT_QPA_PLATFORM"] = "xcb"


# ===============================
# PATHS
# ===============================
KNOWN_FACES_DIR  = "/home/suraj_ec/Desktop/face_rec/known_faces"
UNKNOWN_SAVE_DIR = "/home/suraj_ec/Desktop/face_rec/unknown_persons"
THREAT_SAVE_DIR  = "/home/suraj_ec/Desktop/face_rec/threat_persons"
ENCODINGS_CACHE  = "/home/suraj_ec/Desktop/face_rec/face_encodings_cache.pkl"

MODELS_DIR       = "/home/suraj_ec/Desktop/face_rec/models"
DETECTOR_MODEL   = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
RECOGNIZER_MODEL = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")


# ===============================
# SETTINGS
# ===============================
SIMILARITY_THRESHOLD = 0.40
MIN_MATCH_COUNT      = 2

PROCESS_EVERY_N_FRAMES = 5
DISPLAY_WIDTH          = 640
DISPLAY_HEIGHT         = 480

THREAT_SAVE_COOLDOWN  = 30
UNKNOWN_SAVE_COOLDOWN = 20


# ===============================
# CAMERA INIT
# ===============================
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (DISPLAY_WIDTH, DISPLAY_HEIGHT), "format": "BGR888"},
    controls={"FrameRate": 30}
)
picam2.configure(config)
picam2.start()
time.sleep(2)

print("Camera Ready")


# ===============================
# MAIN PROGRAM
# ===============================
try:

    while True:

        if GPIO.input(PIR_PIN):

            print("Motion detected!")
            start_time = time.time()

            # ===============================
            # RUN FACE SYSTEM FOR 2 MINUTES
            # ===============================
            while (time.time() - start_time) < 120:

                frame = picam2.capture_array()

                # --- Your face detection pipeline here ---
                # (FaceProcessor, motion detector etc.)

                cv2.imshow("Threat Detection", frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break


            print("Code execution finished")

            # ===============================
            # SIGNAL STM32
            # ===============================
            GPIO.output(STM_SIGNAL_PIN, GPIO.HIGH)
            time.sleep(1)
            GPIO.output(STM_SIGNAL_PIN, GPIO.LOW)

            print("Signal sent to STM32")

            time.sleep(5)

        time.sleep(0.2)

except KeyboardInterrupt:
    print("Program stopped")

finally:
    cv2.destroyAllWindows()
    picam2.stop()
    GPIO.cleanup()