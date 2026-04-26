import os
import torch
import numpy as np
import cv2
import glob
from dataset import get_transforms
from model import LightFaceCNN
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUG_DIR = os.path.join(BASE_DIR, 'dataset', 'augmented')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

def build_gallery():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Building gallery on {device}...")
    
    # Load model
    model_path = os.path.join(MODELS_DIR, 'siamese_best.pth')
    if not os.path.exists(model_path):
        model_path = os.path.join(MODELS_DIR, 'siamese_final.pth')
        
    if not os.path.exists(model_path):
        print("Error: Model not found. Train the model first.")
        return
        
    model = LightFaceCNN(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    transform = get_transforms()
    
    gallery = {}
    
    # For each student, compute an average embedding from their augmented images
    classes = [d for d in os.listdir(AUG_DIR) if os.path.isdir(os.path.join(AUG_DIR, d))]
    
    with torch.no_grad():
        for cls in classes:
            img_paths = glob.glob(os.path.join(AUG_DIR, cls, "*.jpg"))
            if not img_paths:
                continue
                
            embeddings = []
            for path in img_paths[:50]: # Use up to 50 images to build the average embedding to speed up
                img = Image.open(path).convert('RGB')
                tensor = transform(img).unsqueeze(0).to(device)
                emb = model(tensor)
                embeddings.append(emb.cpu().numpy())
                
            avg_emb = np.mean(embeddings, axis=0)
            avg_emb = avg_emb / np.linalg.norm(avg_emb) # L2 normalize
            gallery[cls] = avg_emb[0]
            
    # Save gallery
    np.save(os.path.join(MODELS_DIR, 'gallery.npy'), gallery)
    print(f"Gallery built with {len(gallery)} students.")

if __name__ == "__main__":
    build_gallery()
