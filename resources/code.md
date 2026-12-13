# Face Recognition Threat Detection - Code Explanation

## Section 1: Importing Libraries

```python
import face_recognition
```
- Imports the main library for face detection and recognition
- This library can find faces and identify who they are

```python
import cv2
```
- OpenCV library for computer vision
- Used to capture video from webcam and display it on screen
- Also used for drawing rectangles and text on images

```python
import numpy as np
```
- NumPy is for numerical operations
- Used here to work with arrays (like finding minimum values in distances)

```python
import os
```
- Operating system library
- Used to read files and folders from your computer
- Helps us navigate the `known_faces/` directory

```python
from plyer import notification
```
- Plyer library for desktop notifications
- Shows pop-up alerts when unknown person is detected

```python
from datetime import datetime
```
- For working with dates and times
- Used to timestamp alerts and control alert frequency

---

## Section 2: Configuration Variables

```python
KNOWN_FACES_DIR = r"C:\Users\sneha\Desktop\ThreatDetection\face_recog\known_faces"
```
- **What it does:** Stores the path to your known faces folder
- **r prefix:** Makes it a "raw string" so backslashes work correctly in Windows paths
- **Your data:** All family member photos are stored here

```python
TOLERANCE = 0.6
```
- **What it does:** How strict the face matching should be
- **Lower (0.4):** More strict - requires closer match (fewer false positives, more false negatives)
- **Higher (0.7):** More lenient - accepts looser matches (more false positives, fewer false negatives)
- **0.6:** Good default balance

```python
FRAME_THICKNESS = 2
```
- **What it does:** How thick the rectangle border around faces should be
- **In pixels:** 2 pixels thick

```python
FONT_THICKNESS = 1
```
- **What it does:** How thick the text (person's name) should be
- **In pixels:** 1 pixel thick

```python
MODEL = 'hog'
```
- **What it does:** Which face detection model to use
- **'hog':** Histogram of Oriented Gradients - faster, works on CPU
- **'cnn':** Convolutional Neural Network - more accurate but needs GPU
- **For laptop:** We use 'hog' because it's faster

---

## Section 3: Loading Known Faces

```python
print("Loading known faces...")
```
- Prints a message to console so you know the program is starting

```python
known_face_encodings = []
known_face_names = []
```
- **Creates two empty lists:**
  - `known_face_encodings`: Will store the mathematical representation of each face (128 numbers)
  - `known_face_names`: Will store the names corresponding to each encoding

```python
for filename in os.listdir(KNOWN_FACES_DIR):
```
- **Loops through every file** in the `known_faces/` folder
- Example: If you have `john.jpg`, `mom.jpg`, it processes each one

```python
    if filename.endswith(('.jpg', '.jpeg', '.png')):
```
- **Checks if the file is an image**
- Only processes files ending with .jpg, .jpeg, or .png
- Ignores other files like .txt or .doc

```python
        image_path = os.path.join(KNOWN_FACES_DIR, filename)
```
- **Creates the full path to the image**
- Example: Combines `C:\...\known_faces\` + `john.jpg` = `C:\...\known_faces\john.jpg`

```python
        image = face_recognition.load_image_file(image_path)
```
- **Loads the image file into memory**
- Converts it into a format the face_recognition library can work with

```python
        encodings = face_recognition.face_encodings(image)
```
- **Analyzes the image and finds faces**
- For each face found, creates a "face encoding" (128 unique numbers that represent that face)
- Returns a list (could be 0 faces, 1 face, or multiple faces)

```python
        if encodings:
```
- **Checks if at least one face was found**
- If no faces found, `encodings` is empty and this is False

```python
            known_face_encodings.append(encodings[0])
```
- **Saves the face encoding to our list**
- `encodings[0]` takes the first face found (in case there are multiple)
- Now we have the mathematical representation stored

```python
            name = os.path.splitext(filename)[0]
```
- **Extracts the name from the filename**
- Example: `john.jpg` → removes `.jpg` → becomes `john`
- `os.path.splitext()` splits filename into name and extension

```python
            known_face_names.append(name)
```
- **Saves the name to our list**
- Now the name matches with the encoding at the same position

```python
            print(f"✓ Loaded: {name}")
```
- **Prints success message** showing which person was loaded
- The `f` makes it an f-string so `{name}` gets replaced with actual name

```python
        else:
            print(f"✗ No face found in: {filename}")
```
- **If no face was detected** in the image, print a warning
- Helps you know if a photo didn't work

```python
print(f"\nTotal known faces loaded: {len(known_face_names)}\n")
```
- **Prints how many people were successfully loaded**
- `len()` counts items in the list
- `\n` creates blank lines for readability

---

## Section 4: Initialize Webcam

```python
video_capture = cv2.VideoCapture(0)
```
- **Opens your webcam**
- `0` means the default/first camera
- If you had multiple cameras: 1 for second camera, 2 for third, etc.

---

## Section 5: Threat Detection Variables

```python
unknown_person_detected = False
```
- **Tracks if unknown person is currently on screen**
- Starts as False (no threat detected)

```python
last_alert_time = None
```
- **Stores when the last alert was sent**
- Starts as None (no alert sent yet)

```python
ALERT_COOLDOWN = 10
```
- **Seconds to wait between alerts**
- Prevents spam - won't alert again for 10 seconds
- Change this number to adjust alert frequency

```python
print("Starting threat detection system...")
print("Press 'q' to quit\n")
```
- **Prints instructions** for the user

---

## Section 6: Main Detection Loop

```python
while True:
```
- **Infinite loop** - runs forever until you press 'q'
- This is the heart of the program that continuously checks for faces

```python
    ret, frame = video_capture.read()
```
- **Captures one frame (image) from the webcam**
- `ret`: Boolean - True if frame captured successfully, False if failed
- `frame`: The actual image captured (as a NumPy array)

```python
    if not ret:
        print("Failed to grab frame")
        break
```
- **Error handling:** If webcam failed to capture, print error and exit loop

```python
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
```
- **Shrinks the frame to 25% of original size** (4x smaller)
- **Why?** Face recognition is slow - processing smaller image makes it faster
- `fx=0.25` means 25% width, `fy=0.25` means 25% height

```python
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
```
- **Converts color format** from BGR to RGB
- OpenCV uses BGR (Blue-Green-Red), but face_recognition needs RGB (Red-Green-Blue)

```python
    face_locations = face_recognition.face_locations(rgb_small_frame, model=MODEL)
```
- **Finds all faces in the current frame**
- Returns list of face positions: [(top, right, bottom, left), ...]
- Uses the 'hog' model we specified earlier

```python
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
```
- **Creates face encodings for each detected face**
- Takes the face locations from previous step
- Returns list of 128-number encodings for each face

```python
    face_names = []
```
- **Creates empty list to store names** for detected faces

---

## Section 7: Face Recognition

```python
    for face_encoding in face_encodings:
```
- **Loop through each face detected** in current frame
- If 2 people on screen, this runs twice

```python
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, TOLERANCE)
```
- **Compares this face with all known faces**
- Returns list of True/False: [False, True, False] means it matched the 2nd known face
- Uses TOLERANCE (0.6) to decide if faces match

```python
        name = "UNKNOWN PERSON"
```
- **Default assumption:** face is unknown
- Will be changed if we find a match

```python
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
```
- **Calculates how different this face is from each known face**
- Returns list of numbers: lower number = closer match
- Example: [0.8, 0.3, 0.9] means closest to 2nd person (0.3)

```python
        if True in matches:
```
- **Checks if ANY of the known faces matched**
- If no matches, skip this and keep name as "UNKNOWN PERSON"

```python
            best_match_index = np.argmin(face_distances)
```
- **Finds which known face is the closest match**
- `np.argmin()` returns the position of the smallest number
- Example: [0.8, 0.3, 0.9] → returns 1 (second position)

```python
            if matches[best_match_index]:
```
- **Double-checks that the best match actually passed the tolerance test**
- Safety check to ensure it's a real match

```python
                name = known_face_names[best_match_index]
```
- **Gets the name of the matched person**
- Uses the same index position from the names list

```python
        face_names.append(name)
```
- **Adds the name (or "UNKNOWN PERSON") to the list**
- Now we have names for all detected faces

---

## Section 8: Drawing on Video

```python
    for (top, right, bottom, left), name in zip(face_locations, face_names):
```
- **Loop through each face and its name together**
- `zip()` pairs face location with corresponding name
- Example: face at position (100,200,300,400) with name "john"

```python
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4
```
- **Scale coordinates back to original size**
- Remember we shrunk the frame to 25% earlier?
- Now multiply by 4 to get positions on full-size frame

```python
        if name == "UNKNOWN PERSON":
            color = (0, 0, 255)
```
- **Sets color to RED for unknown people**
- Colors in OpenCV are (Blue, Green, Red)
- (0, 0, 255) = maximum red, no blue or green

```python
            current_time = datetime.now()
```
- **Gets the current time** (for alert timing)

```python
            if (not unknown_person_detected or 
                (last_alert_time and (current_time - last_alert_time).seconds > ALERT_COOLDOWN)):
```
- **Checks if we should send an alert:**
  - **Condition 1:** `not unknown_person_detected` - First time seeing unknown person
  - **OR Condition 2:** More than 10 seconds since last alert
- This prevents alert spam

```python
                notification.notify(
                    title="⚠️ THREAT DETECTED",
                    message="Unknown person detected at your door!",
                    app_name="Threat Detection System",
                    timeout=5
                )
```
- **Sends desktop notification**
- Shows pop-up in Windows notification area
- `timeout=5` means it disappears after 5 seconds

```python
                print(f"[{current_time.strftime('%H:%M:%S')}] ⚠️  ALERT: Unknown person detected!")
```
- **Prints alert to console** with timestamp
- `strftime('%H:%M:%S')` formats time as "14:35:22"

```python
                unknown_person_detected = True
                last_alert_time = current_time
```
- **Updates variables** to remember we sent an alert

```python
        else:
            color = (0, 255, 0)
            unknown_person_detected = False
```
- **If person is known:**
  - Set color to GREEN: (0, 255, 0)
  - Reset unknown person flag

```python
        cv2.rectangle(frame, (left, top), (right, bottom), color, FRAME_THICKNESS)
```
- **Draws rectangle around the face**
- From point (left, top) to point (right, bottom)
- Uses the color we set (red or green)
- Line thickness is 2 pixels

```python
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
```
- **Draws filled rectangle for name label background**
- 35 pixels tall, positioned at bottom of face rectangle
- `cv2.FILLED` makes it solid (not just outline)

```python
        cv2.putText(frame, name, (left + 6, bottom - 6), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), FONT_THICKNESS)
```
- **Writes the person's name on the video**
- Position: 6 pixels right and 6 pixels up from bottom-left
- Font: HERSHEY_DUPLEX (a clean, readable font)
- Size: 0.6 (smaller number = smaller text)
- Color: (255, 255, 255) = white
- Thickness: 1 pixel

---

## Section 9: Display Status

```python
    status_text = f"Monitoring | Known: {len(known_face_names)} | Detected: {len(face_names)}"
```
- **Creates status bar text**
- Shows: number of known people in database and number of faces currently detected

```python
    cv2.putText(frame, status_text, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
```
- **Displays status text at top of video**
- Position: 10 pixels from left, 30 pixels from top
- White text with thickness 2

```python
    cv2.imshow('Threat Detection System', frame)
```
- **Shows the video window on screen**
- Window title: "Threat Detection System"
- Displays the frame with all rectangles and text drawn on it

```python
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
```
- **Checks if 'q' key was pressed**
- `cv2.waitKey(1)`: Waits 1 millisecond for keypress (keeps video smooth)
- `& 0xFF`: Handles different keyboard encodings
- `ord('q')`: Gets the ASCII code for 'q'
- If 'q' pressed, `break` exits the while loop

---

## Section 10: Cleanup

```python
video_capture.release()
```
- **Releases the webcam** so other programs can use it
- Important: Always release camera when done

```python
cv2.destroyAllWindows()
```
- **Closes all OpenCV windows**
- Cleans up the video display window

```python
print("\nThreat detection system stopped.")
```
- **Prints exit message** to console

---

## Summary of How It Works

1. **Load known faces** from folder → create encodings
2. **Open webcam** and start loop
3. **Each frame:**
   - Capture image
   - Find faces
   - Create encodings for detected faces
   - Compare with known faces
   - Draw rectangles (green=known, red=unknown)
   - Send alerts for unknown people
   - Display video
4. **When 'q' pressed:** stop and cleanup

---

## Key Concepts

**Face Encoding:** 128 numbers that uniquely represent a face (like a fingerprint)

**Tolerance:** How similar faces need to be to match (0.6 = 60% similarity required)

**Frame Rate:** Processes ~15-30 frames per second (depends on your CPU)

**BGR vs RGB:** Different color ordering systems (OpenCV vs face_recognition)

**Cooldown:** Prevents alert spam by waiting between notifications