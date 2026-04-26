import os
import glob
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class FaceTripletDataset(Dataset):
    """
    Dataset that provides triplets (anchor, positive, negative).
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        self.classes = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        self.classes.sort()
        
        # Build dictionary {class_name: [list of image paths]}
        self.image_paths = {}
        for cls in self.classes:
            files = glob.glob(os.path.join(root_dir, cls, "*.jpg"))
            if len(files) > 0:
                self.image_paths[cls] = files
            else:
                print(f"Warning: No images found inside {cls}")
                
        # Filter classes with at least 2 images (for anchor + positive)
        self.classes = [cls for cls in self.classes if len(self.image_paths.get(cls, [])) >= 2]
        
    def __len__(self):
        # Return total number of images across all valid classes
        return sum(len(imgs) for imgs in self.image_paths.values())

    def __getitem__(self, idx):
        # 1. Randomly pick a class for the anchor and positive
        anchor_cls = random.choice(self.classes)
        
        # 2. Randomly pick two distinct images from this class
        anchor_path, pos_path = random.sample(self.image_paths[anchor_cls], 2)
        
        # 3. Randomly pick a DIFFERENT class for the negative
        neg_cls = random.choice([c for c in self.classes if c != anchor_cls])
        
        # 4. Randomly pick an image from the negative class
        neg_path = random.choice(self.image_paths[neg_cls])
        
        anchor_img = Image.open(anchor_path).convert('RGB')
        pos_img = Image.open(pos_path).convert('RGB')
        neg_img = Image.open(neg_path).convert('RGB')
        
        if self.transform:
            anchor_img = self.transform(anchor_img)
            pos_img = self.transform(pos_img)
            neg_img = self.transform(neg_img)
            
        return anchor_img, pos_img, neg_img

def get_transforms():
    """
    Standard transform for Siamese input (since albumentations already handled the heavy augmentations offline).
    """
    return transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
