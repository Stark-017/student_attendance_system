import os
import cv2
import glob
import numpy as np
import albumentations as A
import uuid

# Define paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, 'dataset', 'raw')
AUG_DIR = os.path.join(BASE_DIR, 'dataset', 'augmented')

cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
profile_path = cv2.data.haarcascades + 'haarcascade_profileface.xml'
face_detector = cv2.CascadeClassifier(cascade_path)
profile_detector = cv2.CascadeClassifier(profile_path)

# Augmentation pipeline
augmentor = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5, brightness_limit=0.2, contrast_limit=0.2),
    A.GaussianBlur(p=0.3, blur_limit=(3, 5)),
    A.GaussNoise(p=0.2, var_limit=(10.0, 50.0)),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.7),
    A.ImageCompression(quality_lower=80, quality_upper=100, p=0.2),
])

def extract_face_robust(image_path):
    img = cv2.imread(image_path)
    if img is None: return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Highly sensitive front face detection
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(30, 30))
    
    # Fallback to profile face if frontal fails
    if len(faces) == 0:
        faces = profile_detector.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(30, 30))
        
    if len(faces) == 0:
        return None
        
    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    
    pad_x, pad_y = int(w * 0.1), int(h * 0.1)
    x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
    x2, y2 = min(img.shape[1], x + w + pad_x), min(img.shape[0], y + h + pad_y)
    
    face_crop = img[y1:y2, x1:x2]
    face_crop = cv2.resize(face_crop, (128, 128))
    return face_crop

def create_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)

def process_datasets():
    create_directory(AUG_DIR)
    
    for student_dir in os.listdir(RAW_DIR):
        student_path = os.path.join(RAW_DIR, student_dir)
        if not os.path.isdir(student_path):
            continue
            
        print(f"Processing student: {student_dir}")
        aug_student_dir = os.path.join(AUG_DIR, student_dir)
        create_directory(aug_student_dir)
        
        image_files = glob.glob(os.path.join(student_path, '*.*'))
        
        faces_saved = 0
        for img_file in image_files:
            face = extract_face_robust(img_file)
            if face is None:
                print(f"Warning: Could not find ANY face in {img_file}. Skipping rather than saving garbage.")
                continue
                
            cv2.imwrite(os.path.join(aug_student_dir, f"orig_tuned_{uuid.uuid4().hex[:8]}.jpg"), face)
            faces_saved += 1
            
            for i in range(50):
                augmented = augmentor(image=face)['image']
                cv2.imwrite(os.path.join(aug_student_dir, f"aug_tuned_{uuid.uuid4().hex[:8]}.jpg"), augmented)
                faces_saved += 1
                
        print(f"Generated {faces_saved} valid faces for {student_dir}")

if __name__ == "__main__":
    process_datasets()
