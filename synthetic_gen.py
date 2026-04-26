import os
import cv2
import glob
import random
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, 'dataset', 'raw')
BG_DIR = os.path.join(BASE_DIR, 'synthetic', 'backgrounds')
OUT_DIR = os.path.join(BASE_DIR, 'synthetic', 'generated_groups')

def create_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)

def generate_synthetic_group():
    create_directory(OUT_DIR)
    
    bg_files = glob.glob(os.path.join(BG_DIR, '*.*'))
    if not bg_files:
        print("No backgrounds found in synthetic/backgrounds/")
        return
        
    bg_path = random.choice(bg_files)
    bg = cv2.imread(bg_path)
    if bg is None:
        print(f"Could not read background {bg_path}")
        return
        
    h, w = bg.shape[:2]
    
    # Target size for faces
    face_size = int(w * 0.1) # Face is 10% of image width
    
    # Collect one image per student
    student_dirs = [d for d in os.listdir(RAW_DIR) if os.path.isdir(os.path.join(RAW_DIR, d))]
    # randomly select 5-10 students
    num_students = random.randint(5, min(10, len(student_dirs)))
    selected_students = random.sample(student_dirs, num_students)
    
    print(f"Generating group photo with {num_students} students...")
    
    positions = []
    
    for student in selected_students:
        images = glob.glob(os.path.join(RAW_DIR, student, '*.*'))
        if not images:
            continue
            
        img_path = random.choice(images)
        face_img = cv2.imread(img_path)
        if face_img is None:
            continue
            
        # Resize to face_size
        face_img = cv2.resize(face_img, (face_size, face_size))
        
        # Find a random position that doesn't overlap
        max_attempts = 50
        for _ in range(max_attempts):
            x = random.randint(0, w - face_size)
            y = random.randint(int(h*0.2), h - face_size) # lower 80% of classroom
            
            overlap = False
            for (px, py) in positions:
                if abs(x - px) < face_size and abs(y - py) < face_size:
                    overlap = True
                    break
                    
            if not overlap:
                positions.append((x, y))
                # Paste face onto background
                # Simple overwrite without blending for test purposes
                bg[y:y+face_size, x:x+face_size] = face_img
                break
                
    out_path = os.path.join(OUT_DIR, f'synthetic_group_{random.randint(1000, 9999)}.jpg')
    cv2.imwrite(out_path, bg)
    print(f"Generated synthetic group photo: {out_path}")

if __name__ == "__main__":
    for _ in range(3):
        generate_synthetic_group()
