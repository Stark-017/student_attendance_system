import os
import time
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F

from dataset import FaceTripletDataset, get_transforms
from model import LightFaceCNN, TripletLoss

# Define paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUG_DIR = os.path.join(BASE_DIR, 'dataset', 'augmented')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Hyperparameters
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
MARGIN = 1.0  # Increased for Anti-Overfitting on similar students
PATIENCE = 5  # Early stopping patience

def train():
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Dataset and DataLoader
    transform = get_transforms()
    train_dataset = FaceTripletDataset(root_dir=AUG_DIR, transform=transform)
    
    if len(train_dataset.classes) < 2:
        print("Error: Need at least 2 distinct students to train the network.")
        return
        
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    # Model
    model = LightFaceCNN(embedding_dim=128).to(device)
    
    # Loss and Optimizer
    criterion = TripletLoss(margin=MARGIN)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    print(f"Starting training for {EPOCHS} epochs on {len(train_dataset.classes)} students...")
    
    best_loss = float('inf')
    early_stop_counter = 0
    total_batches = len(train_loader)
    
    for epoch in range(1, EPOCHS + 1):
        epoch_start_time = time.time()
        
        model.train()
        running_loss = 0.0
        correct_triplets = 0
        total_triplets = 0
        
        for i, (anchor, positive, negative) in enumerate(train_loader):
            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            emb_a = model(anchor)
            emb_p = model(positive)
            emb_n = model(negative)
            
            # Loss calculation
            loss = criterion(emb_a, emb_p, emb_n)
            
            # Metric logic: consider correct if distance(A,P) < distance(A,N)
            dist_ap = F.pairwise_distance(emb_a, emb_p, p=2)
            dist_an = F.pairwise_distance(emb_a, emb_n, p=2)
            correct_triplets += (dist_ap < dist_an).sum().item()
            total_triplets += anchor.size(0)
            
            # Backward and optimize
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Progress marker every 10 batches
            if (i + 1) % 10 == 0 or (i + 1) == total_batches:
                elapsed = time.time() - epoch_start_time
                avg_batch_time = elapsed / (i + 1)
                rem_time = avg_batch_time * (total_batches - (i + 1))
                print(f"  Epoch {epoch} | Batch {i+1}/{total_batches} | "
                      f"Rem. Time: {rem_time:.0f}s | "
                      f"Acc Approx: {(correct_triplets/total_triplets)*100:.1f}%")
            
        epoch_loss = running_loss / total_batches
        epoch_acc = (correct_triplets / total_triplets) * 100
        epoch_duration = time.time() - epoch_start_time
        
        print(f"\n[Epoch {epoch}/{EPOCHS} Completed in {epoch_duration:.0f}s] "
              f"Avg Loss: {epoch_loss:.4f}, Triplet Acc: {epoch_acc:.2f}%, LR: {scheduler.get_last_lr()[0]:.5f}")
        
        scheduler.step()
        
        # Early Stopping Logic & Model Saving
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'siamese_best.pth'))
            print("  --> Saved improved model\n")
        else:
            early_stop_counter += 1
            print(f"  --> No improvement. Early stop counter: {early_stop_counter}/{PATIENCE}\n")
            
        if early_stop_counter >= PATIENCE:
            print(f"\nEarly Stopping triggered! Loss didn't improve for {PATIENCE} epochs.")
            break
            
    # Save final model as well
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'siamese_final.pth'))
    print("\nTraining complete!")

if __name__ == "__main__":
    train()
