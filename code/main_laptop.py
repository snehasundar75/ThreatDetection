import face_recognition
import cv2
import numpy as np
import os
from plyer import notification
from datetime import datetime

# Configuration
KNOWN_FACES_DIR = r"C:\Users\sneha\Desktop\ThreatDetection\face_recog\known_faces"
TOLERANCE = 0.6  # Lower = more strict, Higher = more lenient
FRAME_THICKNESS = 2
FONT_THICKNESS = 1
MODEL = 'hog'  # Use 'hog' for CPU (faster), 'cnn' for GPU (more accurate)

# Load known faces
print("Loading known faces...")
known_face_encodings = []
known_face_names = []

# Load each image file from known_faces folder
for filename in os.listdir(KNOWN_FACES_DIR):
    if filename.endswith(('.jpg', '.jpeg', '.png')):
        # Load image
        image_path = os.path.join(KNOWN_FACES_DIR, filename)
        image = face_recognition.load_image_file(image_path)
        
        # Get face encoding
        encodings = face_recognition.face_encodings(image)
        
        if encodings:
            known_face_encodings.append(encodings[0])
            # Use filename without extension as name
            name = os.path.splitext(filename)[0]
            known_face_names.append(name)
            print(f"✓ Loaded: {name}")
        else:
            print(f"✗ No face found in: {filename}")

print(f"\nTotal known faces loaded: {len(known_face_names)}\n")

# Initialize webcam
video_capture = cv2.VideoCapture(0)

# Variables for threat detection
unknown_person_detected = False
last_alert_time = None
ALERT_COOLDOWN = 10  # seconds between alerts

print("Starting threat detection system...")
print("Press 'q' to quit\n")

while True:
    # Capture frame
    ret, frame = video_capture.read()
    
    if not ret:
        print("Failed to grab frame")
        break
    
    # Resize frame for faster processing (optional)
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    
    # Find faces in current frame
    face_locations = face_recognition.face_locations(rgb_small_frame, model=MODEL)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
    
    face_names = []
    
    for face_encoding in face_encodings:
        # Compare with known faces
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, TOLERANCE)
        name = "UNKNOWN PERSON"
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        
        if True in matches:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]
        
        face_names.append(name)
    
    # Scale back up face locations
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4
        
        # Choose color based on recognition
        if name == "UNKNOWN PERSON":
            color = (0, 0, 255)  # Red for unknown
            
            # Trigger alert
            current_time = datetime.now()
            if (not unknown_person_detected or 
                (last_alert_time and (current_time - last_alert_time).seconds > ALERT_COOLDOWN)):
                
                # Desktop notification
                notification.notify(
                    title="⚠️ THREAT DETECTED",
                    message="Unknown person detected at your door!",
                    app_name="Threat Detection System",
                    timeout=5
                )
                
                print(f"[{current_time.strftime('%H:%M:%S')}] ⚠️  ALERT: Unknown person detected!")
                unknown_person_detected = True
                last_alert_time = current_time
        else:
            color = (0, 255, 0)  # Green for known
            unknown_person_detected = False
        
        # Draw rectangle around face
        cv2.rectangle(frame, (left, top), (right, bottom), color, FRAME_THICKNESS)
        
        # Draw label background
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        
        # Draw name
        cv2.putText(frame, name, (left + 6, bottom - 6), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), FONT_THICKNESS)
    
    # Display status
    status_text = f"Monitoring | Known: {len(known_face_names)} | Detected: {len(face_names)}"
    cv2.putText(frame, status_text, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Show video feed
    cv2.imshow('Threat Detection System', frame)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
video_capture.release()
cv2.destroyAllWindows()
print("\nThreat detection system stopped.")