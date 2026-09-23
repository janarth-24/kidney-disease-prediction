import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, random_split
from PIL import Image
import numpy as np

def create_dummy_dataset(data_dir, classes, samples_per_class=20):
    """Creates synthetic noisy images so the training loop can run without a real dataset."""
    print("Generating synthetic dummy images for demonstration...")
    for cls in classes:
        cls_dir = os.path.join(data_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(samples_per_class):
            # Create a random noise image
            img_array = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            img.save(os.path.join(cls_dir, f"dummy_{i}.jpg"))

def main():
    print("--- Ultrasound Image Classification Training ---")
    
    # 1. Hyperparameters & Settings
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    classes = ['Cyst', 'Normal', 'Stone', 'Tumor']
    num_classes = len(classes)
    batch_size = 16
    epochs = 5 # Set to a low number for quick demonstration
    data_dir = os.path.join('data', 'dataset', 'dataset_ckd', 'CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone', 'CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone')
    
    # Check if dataset exists, if not, generate dummy data
    if not os.path.exists(data_dir) or len(os.listdir(data_dir)) == 0:
        print("WARNING: Real dataset not found!")
        create_dummy_dataset(data_dir, classes, samples_per_class=50)
    
    # 2. Data Augmentation optimized for speed
    train_transforms = transforms.Compose([
        transforms.Resize((128, 128)), # Reduced from 224 for significantly faster CPU training
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Load dataset from folders
    full_dataset = datasets.ImageFolder(data_dir)
    
    # OPTIMIZATION: 12,000 images is too large for rapid CPU training. 
    # We will randomly sample a subset of 1,200 images (10%) to train dramatically faster
    import random
    subset_size = min(1200, len(full_dataset))
    indices = random.sample(range(len(full_dataset)), subset_size)
    from torch.utils.data import Subset
    sampled_dataset = Subset(full_dataset, indices)
    
    # Split the 1,200 images into train/val
    train_size = int(0.8 * len(sampled_dataset))
    val_size = len(sampled_dataset) - train_size
    train_dataset, val_dataset = random_split(sampled_dataset, [train_size, val_size])
    
    # Apply different transforms
    train_dataset.dataset.dataset.transform = train_transforms
    val_dataset.dataset.dataset.transform = val_transforms
    
    # Safest dataloader settings for Windows (num_workers=0 avoids hanging)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    print(f"Total images: {len(full_dataset)} | Training on: {train_size} | Validating on: {val_size}")
    
    # 3. Model Setup (Transfer Learning)
    # Using pretrained=True loads weights trained on millions of images (ImageNet)
    # This drastically improves accuracy even with a small kidney dataset!
    model = models.mobilenet_v2(pretrained=True)
    
    # Freeze early layers to prevent overfitting
    for param in model.features[:10].parameters():
        param.requires_grad = False
        
    # Replace the final classification head
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 4. Training Loop
    print("\nStarting Training...")
    best_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Print progress every 10 batches
            if (i + 1) % 10 == 0:
                print(f"  [Epoch {epoch+1}] Batch {i+1}/{len(train_loader)} - Loss: {loss.item():.4f}")
            
        train_acc = 100. * correct / total
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        v_correct = 0
        v_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = outputs.max(1)
                v_total += labels.size(0)
                v_correct += predicted.eq(labels).sum().item()
                
        val_acc = 100. * v_correct / v_total
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {running_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}% | Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs('models', exist_ok=True)
            torch.save(model.state_dict(), os.path.join('models', 'ultrasound_model.pt'))
            
    print(f"\nTraining Complete! Best Validation Accuracy: {best_acc:.2f}%")
    print("Model saved to models/ultrasound_model.pt")

if __name__ == "__main__":
    main()
