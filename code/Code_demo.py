import face_recognition
# 10/02/2026
import cv2
import numpy as np
import os
import sys
from datetime import datetime
import pickle
from picamera2 import Picamera2
import time
from threading import Thread
from queue import Queue

# ===== CONFIGURATION =====
KNOWN_FACES_DIR = "/home/suraj_ec/Desktop/known_faces/RobustFever"
UNKNOWN_SAVE_DIR = "/home/suraj_ec/Desktop/unknown_person"
THREAT_SAVE_DIR = "/home/suraj_ec/Desktop/threat_persons"

# ===== IMPROVED ACCURACY SETTINGS =====
TOLERANCE = 0.4  # STRICTER (reduced from 0.5)
MIN_CONFIDENCE = 0.6  # Minimum 70% confidence to accept a match
MIN_MATCH_COUNT = 2  # Require at least 2 encoding matches for positive ID
FRAME_THICKNESS = 2
FONT_THICKNESS = 1

# PERFORMANCE SETTINGS
PROCESS_EVERY_N_FRAMES = 3
DETECTION_RESIZE = 0.35
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480

MODEL = 'hog'

# Threading
USE_THREADING = True

# ===== ENHANCED ENCODINGS CACHE =====
ENCODINGS_CACHE = "/home/suraj_ec/Desktop/face_encodings_v3_strict.pkl"

def load_known_faces():
    """Load known faces with IMPROVED averaging and more encodings per person"""
    
    if os.path.exists(ENCODINGS_CACHE):
        try:
            print("Loading cached encodings...")
            with open(ENCODINGS_CACHE, 'rb') as f:
                data = pickle.load(f)
                print(f"Cache loaded: {len(data['names'])} face encodings")
                return data['encodings'], data['names'], data['categories']
        except Exception as e:
            print(f"Cache load failed: {e}")
    
    print("Building STRICT face encodings with enhanced averaging...")
    
    if not os.path.exists(KNOWN_FACES_DIR):
        print("ERROR: Known faces directory does not exist.")
        sys.exit(1)
    
    # Dictionary to collect all encodings per person
    person_encodings = {}
    person_categories = {}
    
    categories = ['intruder', 'joyal', 'roshna', 'sneha', 'suraj']
    
    for category in categories:
        category_path = os.path.join(KNOWN_FACES_DIR, category)
        
        if not os.path.exists(category_path):
            print(f"Warning: Category '{category}' not found, skipping...")
            continue
        
        category_type = "THREAT" if category.lower() == "intruder" else "FAMILY"
        
        image_files = [f for f in os.listdir(category_path)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"Processing {category}: {len(image_files)} images")
        
        if category not in person_encodings:
            person_encodings[category] = []
        
        person_categories[category] = category_type
        
        for filename in image_files:
            image_path = os.path.join(category_path, filename)
            
            try:
                # Load image
                image = face_recognition.load_image_file(image_path)
                
                # Get all encodings with higher quality
                encodings = face_recognition.face_encodings(
                    image, 
                    num_jitters=10  # INCREASED from default 1 to 10 for better accuracy
                )
                
                if encodings:
                    # Add first encoding (main face in image)
                    person_encodings[category].append(encodings[0])
                    print(f"  ✓ {filename}")
                else:
                    print(f"  ✗ No face found in {filename}")
                    
            except Exception as e:
                print(f"  ✗ Error processing {filename}: {e}")
    
    # Create MULTIPLE encodings per person for better matching
    known_face_encodings = []
    known_face_names = []
    known_face_categories = []
    
    for person, encodings_list in person_encodings.items():
        if len(encodings_list) == 0:
            print(f"Warning: No valid encodings for {person}")
            continue
        
        # Strategy: Create BOTH averaged AND individual encodings
        
        # 1. Add AVERAGED encoding (generalizes well)
        avg_encoding = np.mean(encodings_list, axis=0)
        known_face_encodings.append(avg_encoding)
        known_face_names.append(person)
        known_face_categories.append(person_categories[person])
        
        # 2. Add MEDIAN encoding (robust to outliers)
        median_encoding = np.median(encodings_list, axis=0)
        known_face_encodings.append(median_encoding)
        known_face_names.append(person)
        known_face_categories.append(person_categories[person])
        
        # 3. Add TOP individual encodings (up to 5 best quality ones)
        # This gives variety while keeping the best representations
        for encoding in encodings_list[:5]:
            known_face_encodings.append(encoding)
            known_face_names.append(person)
            known_face_categories.append(person_categories[person])
        
        total_added = 2 + min(5, len(encodings_list))
        print(f"✓ {person}: {len(encodings_list)} images → {total_added} encodings (avg, median, +top individuals)")
    
    if len(known_face_names) == 0:
        print("ERROR: No faces loaded.")
        sys.exit(1)
    
    # Cache encodings
    try:
        with open(ENCODINGS_CACHE, 'wb') as f:
            pickle.dump({
                'encodings': known_face_encodings,
                'names': known_face_names,
                'categories': known_face_categories
            }, f)
        print(f"\n✓ Encodings cached to {ENCODINGS_CACHE}")
    except Exception as e:
        print(f"Warning: Could not cache encodings: {e}")
    
    print(f"\n{'='*50}")
    print(f"TOTAL: {len(known_face_names)} face encodings loaded")
    print(f"{'='*50}\n")
    
    return known_face_encodings, known_face_names, known_face_categories

# ===== ENHANCED FACE PROCESSOR WITH STRICT MATCHING =====
class FaceProcessor:
    def __init__(self, known_encodings, known_names, known_categories):
        self.known_encodings = known_encodings
        self.known_names = known_names
        self.known_categories = known_categories
        
        self.input_queue = Queue(maxsize=1)
        self.output_queue = Queue(maxsize=1)
        
        self.running = True
        self.thread = Thread(target=self._process_loop, daemon=True)
        self.thread.start()
        
        self.face_locations = []
        self.face_names = []
        self.face_categories = []
        self.face_confidences = []
    
    def _process_loop(self):
        """Background thread with STRICT matching logic"""
        while self.running:
            try:
                if not self.input_queue.empty():
                    small_frame = self.input_queue.get()
                    
                    # Detect faces with enhanced upsampling
                    locations = face_recognition.face_locations(
                        small_frame, 
                        model=MODEL,
                        number_of_times_to_upsample=2
                    )
                    
                    if len(locations) == 0:
                        locations = face_recognition.face_locations(
                            small_frame,
                            model=MODEL,
                            number_of_times_to_upsample=3
                        )
                    
                    # Encode faces with HIGH QUALITY
                    encodings = face_recognition.face_encodings(
                        small_frame, 
                        locations,
                        num_jitters=5  # Higher quality encoding (increased from default 1)
                    )
                    
                    # Identify faces with STRICT CRITERIA
                    names = []
                    categories = []
                    confidences = []
                    
                    for encoding in encodings:
                        # Compare with all known faces
                        distances = face_recognition.face_distance(
                            self.known_encodings, 
                            encoding
                        )
                        
                        name = "UNKNOWN"
                        category = "UNKNOWN"
                        confidence = 0.0
                        
                        if len(distances) > 0:
                            # Find ALL matches within tolerance
                            matches_within_tolerance = [
                                i for i, d in enumerate(distances) 
                                if d <= TOLERANCE
                            ]
                            
                            if len(matches_within_tolerance) > 0:
                                # Count votes per person
                                person_votes = {}
                                person_best_distance = {}
                                
                                for idx in matches_within_tolerance:
                                    person_name = self.known_names[idx]
                                    
                                    if person_name not in person_votes:
                                        person_votes[person_name] = 0
                                        person_best_distance[person_name] = distances[idx]
                                    
                                    person_votes[person_name] += 1
                                    
                                    # Track best (lowest) distance for this person
                                    if distances[idx] < person_best_distance[person_name]:
                                        person_best_distance[person_name] = distances[idx]
                                
                                # Find person with MOST votes
                                best_person = max(person_votes, key=person_votes.get)
                                vote_count = person_votes[best_person]
                                best_distance = person_best_distance[best_person]
                                
                                # Calculate confidence
                                confidence = 1.0 - best_distance
                                
                                # STRICT CRITERIA: Must meet BOTH conditions
                                # 1. At least MIN_MATCH_COUNT encodings must match
                                # 2. Confidence must be above MIN_CONFIDENCE
                                if vote_count >= MIN_MATCH_COUNT and confidence >= MIN_CONFIDENCE:
                                    name = best_person
                                    
                                    # Find category
                                    for idx in matches_within_tolerance:
                                        if self.known_names[idx] == best_person:
                                            category = self.known_categories[idx]
                                            break
                                    
                                    # Boost confidence based on vote count
                                    confidence = min(1.0, confidence * (1 + (vote_count - MIN_MATCH_COUNT) * 0.05))
                                    
                                    print(f"✓ Matched: {name} (Votes: {vote_count}, Conf: {confidence:.2%}, Dist: {best_distance:.3f})")
                                else:
                                    # Failed strict criteria - mark as unknown
                                    print(f"✗ Rejected: {best_person} (Votes: {vote_count}/{MIN_MATCH_COUNT}, Conf: {confidence:.2%}/{MIN_CONFIDENCE:.2%})")
                        
                        names.append(name)
                        categories.append(category)
                        confidences.append(confidence)
                    
                    # Put results in queue
                    if not self.output_queue.full():
                        self.output_queue.put((locations, names, categories, confidences))
                
                else:
                    time.sleep(0.001)
                    
            except Exception as e:
                print(f"Processing error: {e}")
    
    def submit_frame(self, frame):
        """Submit frame for processing"""
        if self.input_queue.full():
            try:
                self.input_queue.get_nowait()
            except:
                pass
        
        try:
            self.input_queue.put_nowait(frame)
        except:
            pass
    
    def get_results(self):
        """Get latest results"""
        if not self.output_queue.empty():
            try:
                locations, names, categories, confidences = self.output_queue.get_nowait()
                self.face_locations = locations
                self.face_names = names
                self.face_categories = categories
                self.face_confidences = confidences
            except:
                pass
        
        return self.face_locations, self.face_names, self.face_categories, self.face_confidences
    
    def stop(self):
        """Stop processor"""
        self.running = False
        self.thread.join()

# ===== MAIN EXECUTION =====
print("\n" + "="*60)
print("THREAT DETECTION SYSTEM - STRICT ACCURACY MODE")
print("="*60)
print(f"Tolerance: {TOLERANCE} | Min Confidence: {MIN_CONFIDENCE:.0%} | Min Matches: {MIN_MATCH_COUNT}")
print("="*60 + "\n")

# Load known faces
known_face_encodings, known_face_names, known_face_categories = load_known_faces()

# Create save directories
os.makedirs(UNKNOWN_SAVE_DIR, exist_ok=True)
os.makedirs(THREAT_SAVE_DIR, exist_ok=True)

# Initialize camera
print("Initializing camera...")
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (DISPLAY_WIDTH, DISPLAY_HEIGHT), "format": "RGB888"},
    controls={"FrameRate": 30}
)
picam2.configure(config)
picam2.start()
time.sleep(2)
print("Camera ready!")

# Initialize processor
if USE_THREADING:
    processor = FaceProcessor(known_face_encodings, known_face_names, known_face_categories)
    print("Using threaded processing with STRICT matching")

# Variables
frame_count = 0
face_locations = []
face_names = []
face_categories = []
face_confidences = []

# FPS tracking
fps_start = time.time()
fps_count = 0
current_fps = 0

# Save tracking
last_unknown_save = 0
last_threat_save = {}
SAVE_COOLDOWN = 3

print("\n" + "="*60)
print("SYSTEM ACTIVE - Press 'q' to quit, 'r' to rebuild cache")
print("="*60 + "\n")

try:
    while True:
        # Capture frame
        frame = picam2.capture_array()
        
        # Process frames
        if USE_THREADING:
            if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                small_frame = cv2.resize(frame, (0, 0), fx=DETECTION_RESIZE, fy=DETECTION_RESIZE)
                processor.submit_frame(small_frame)
            
            # Get results
            locations, names, categories, confidences = processor.get_results()
            
            # Scale locations back
            face_locations = [(int(t/DETECTION_RESIZE), int(r/DETECTION_RESIZE), 
                              int(b/DETECTION_RESIZE), int(l/DETECTION_RESIZE))
                             for (t, r, b, l) in locations]
            face_names = names
            face_categories = categories
            face_confidences = confidences
        
        # Draw detections
        current_time = time.time()
        
        for idx, ((top, right, bottom, left), name, category) in enumerate(zip(
            face_locations, face_names, face_categories
        )):
            # Get confidence
            confidence = face_confidences[idx] if idx < len(face_confidences) else 0.0
            
            # Color coding with CONFIDENCE indicator
            if category == "THREAT":
                color = (255, 0, 0)  # Red
                
                # Save threat
                if name not in last_threat_save or (current_time - last_threat_save[name]) > SAVE_COOLDOWN:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filepath = os.path.join(THREAT_SAVE_DIR, f"threat_{name}_{timestamp}.jpg")
                    cv2.imwrite(filepath, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    last_threat_save[name] = current_time
                    print(f"🚨 THREAT DETECTED: {name} (Confidence: {confidence:.2%})")
                    
            elif category == "FAMILY":
                # Color intensity based on confidence
                if confidence >= 0.80:
                    color = (0, 255, 0)  # Bright green (high confidence)
                elif confidence >= 0.70:
                    color = (0, 200, 0)  # Medium green (acceptable)
                else:
                    color = (0, 150, 0)  # Dim green (low confidence)
                
            else:  # UNKNOWN
                color = (255, 165, 0)  # Orange
                
                # Save unknown
                if (current_time - last_unknown_save) > SAVE_COOLDOWN:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    face_img = frame[top:bottom, left:right]
                    filepath = os.path.join(UNKNOWN_SAVE_DIR, f"unknown_{timestamp}.jpg")
                    cv2.imwrite(filepath, cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR))
                    last_unknown_save = current_time
                    print(f"❓ Unknown person detected")
            
            # Draw box
            cv2.rectangle(frame, (left, top), (right, bottom), color, FRAME_THICKNESS)
            
            # Draw label background
            label_height = 50
            cv2.rectangle(frame, (left, bottom - label_height), (right, bottom), color, cv2.FILLED)
            
            # Draw name
            cv2.putText(frame, name, (left + 6, bottom - 30),
                       cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), FONT_THICKNESS)
            
            # Draw confidence
            if confidence > 0:
                conf_text = f"{confidence*100:.0f}%"
                conf_color = (255, 255, 255) if confidence >= MIN_CONFIDENCE else (200, 200, 200)
                cv2.putText(frame, conf_text, (left + 6, bottom - 8),
                           cv2.FONT_HERSHEY_DUPLEX, 0.5, conf_color, 1)
        
        # FPS calculation
        fps_count += 1
        if fps_count >= 30:
            fps_end = time.time()
            current_fps = fps_count / (fps_end - fps_start)
            fps_start = time.time()
            fps_count = 0
        
        # Display system info
        cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.putText(frame, f"Tracking: {len(face_locations)} face(s)", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Show strict mode indicator
        cv2.putText(frame, f"STRICT MODE ({MIN_CONFIDENCE:.0%} min)", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # System status
        status_color = (0, 255, 0) if len(face_locations) > 0 else (100, 100, 100)
        cv2.putText(frame, "ACTIVE", (10, DISPLAY_HEIGHT - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)
        
        # Display frame
        display_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imshow("Threat Detection System - STRICT", display_frame)
        
        # Handle keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            # Rebuild encodings cache
            print("\n⚙️  Rebuilding encodings cache with STRICT settings...")
            if os.path.exists(ENCODINGS_CACHE):
                os.remove(ENCODINGS_CACHE)
            known_face_encodings, known_face_names, known_face_categories = load_known_faces()
            if USE_THREADING:
                processor.stop()
                processor = FaceProcessor(known_face_encodings, known_face_names, known_face_categories)
            print("✓ Cache rebuilt!\n")
        
        frame_count += 1

except KeyboardInterrupt:
    print("\n\nShutting down...")

finally:
    if USE_THREADING:
        processor.stop()
    cv2.destroyAllWindows()
    picam2.stop()
    print("✓ System stopped. Goodbye!\n")