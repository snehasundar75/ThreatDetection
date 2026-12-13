import os
import face_recognition

# Configuration - Try different possible paths
POSSIBLE_PATHS = [
    r"C:\Users\sneha\Desktop\ThreatDetection\face_recog\known_faces",
    r"C:\Users\sneha\Desktop\ThreatDetection\known_faces",
    r"C:\Users\sneha\Desktop\known_faces",
    os.path.expanduser(r"~\Desktop\ThreatDetection\face_recog\known_faces"),
]

print("=" * 60)
print("FACE LOADING DIAGNOSTIC TOOL")
print("=" * 60)

# Check each possible path
for base_path in POSSIBLE_PATHS:
    print(f"\n🔍 Checking: {base_path}")
    print("-" * 60)
    
    if os.path.exists(base_path):
        print(f"✓ Path EXISTS!")
        
        # List all contents
        print(f"\nContents of {base_path}:")
        items = os.listdir(base_path)
        
        if not items:
            print("  ⚠️  Directory is EMPTY")
        else:
            for item in items:
                item_path = os.path.join(base_path, item)
                if os.path.isdir(item_path):
                    # Count images in subfolder
                    images = [f for f in os.listdir(item_path) 
                             if f.endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'))]
                    print(f"  📁 {item}/ ({len(images)} images)")
                    
                    # List images in subfolder
                    for img in images:
                        print(f"     └─ {img}")
                else:
                    print(f"  📄 {item}")
    else:
        print(f"✗ Path does NOT exist")

print("\n" + "=" * 60)
print("INTERACTIVE PATH FINDER")
print("=" * 60)

# Get actual directory from user
print("\n📂 Enter your exact path to known_faces folder:")
print("(Example: C:\\Users\\sneha\\Desktop\\ThreatDetection\\face_recog\\known_faces)")
user_path = input("\nYour path: ").strip()

if os.path.exists(user_path):
    print(f"\n✓ Path FOUND!\n")
    
    # Now try to load faces from this path
    categories = ['intruder', 'joyal', 'roshna', 'sneha', 'suraj']
    total_faces = 0
    
    for category in categories:
        category_path = os.path.join(user_path, category)
        
        if os.path.exists(category_path):
            images = [f for f in os.listdir(category_path) 
                     if f.endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'))]
            
            print(f"📁 {category}: {len(images)} image(s)")
            
            # Try loading each image
            for image_file in images:
                image_path = os.path.join(category_path, image_file)
                try:
                    image = face_recognition.load_image_file(image_path)
                    encodings = face_recognition.face_encodings(image)
                    
                    if encodings:
                        print(f"   ✓ {image_file} - Face detected!")
                        total_faces += 1
                    else:
                        print(f"   ✗ {image_file} - NO FACE DETECTED (invalid image)")
                except Exception as e:
                    print(f"   ✗ {image_file} - Error: {str(e)}")
        else:
            print(f"⚠️  {category}: Folder NOT FOUND")
    
    print(f"\n" + "=" * 60)
    print(f"✓ TOTAL FACES SUCCESSFULLY LOADED: {total_faces}")
    print(f"=" * 60)
    
    # Suggest the correct path for the main script
    print(f"\n📝 Use this path in your threat_detection_enhanced.py:")
    print(f'KNOWN_FACES_DIR = r"{user_path}"')
    
else:
    print(f"\n✗ Path NOT FOUND!")
    print("\nPlease check:")
    print("  1. Spelling of the path")
    print("  2. That the folders actually exist")
    print("  3. That you have access to the folders")