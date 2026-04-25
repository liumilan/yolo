import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from yolo11_improved import YOLO11Improved
from yolo11_improved.utils import get_config, save_config, create_dummy_dataset
from yolo11_improved.utils.data import DummyDetectionDataset


def parse_args():
    parser = argparse.ArgumentParser(description='Train YOLO11 Improved')
    
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--img_size', type=int, default=640, help='Input image size')
    parser.add_argument('--num_classes', type=int, default=5, help='Number of classes')
    parser.add_argument('--depth', type=float, default=0.33, help='Model depth multiplier')
    parser.add_argument('--width', type=float, default=0.50, help='Model width multiplier')
    parser.add_argument('--fusion_type', type=str, default='bifpn', choices=['bifpn', 'panet', 'multilevel'], help='Fusion type')
    parser.add_argument('--attention_type', type=str, default='se', choices=['se', 'cbam', 'eca'], help='Attention type')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to use')
    parser.add_argument('--output_dir', type=str, default='runs/train', help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--num_samples', type=int, default=100, help='Number of dummy samples')
    
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def train_one_epoch(model, dataloader, optimizer, device, epoch, num_epochs):
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)
    
    pbar = tqdm(enumerate(dataloader), total=num_batches, desc=f'Epoch {epoch+1}/{num_epochs}')
    
    for batch_idx, (images, targets) in pbar:
        images = images.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        
        # Simple loss calculation for demonstration
        # In real training, you would use YOLO-specific loss
        loss = torch.tensor(0.0, device=device, requires_grad=True)
        for output in outputs:
            loss = loss + output.mean()
        
        loss = loss * 0.001
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
    return total_loss / num_batches


def validate(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    num_batches = len(dataloader)
    
    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            
            loss = torch.tensor(0.0, device=device)
            for output in outputs:
                loss = loss + output.mean()
            loss = loss * 0.001
            
            total_loss += loss.item()
            
    return total_loss / num_batches


def main():
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get configuration
    config = get_config(args.config)
    
    # Override config with command line arguments
    config.model.num_classes = args.num_classes
    config.model.depth = args.depth
    config.model.width = args.width
    config.model.fusion_type = args.fusion_type
    config.model.attention_type = args.attention_type
    config.training.epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.lr
    config.training.img_size = args.img_size
    config.training.device = args.device
    config.output_dir = args.output_dir
    config.seed = args.seed
    
    # Save configuration
    save_config(config, output_dir / 'config.yaml')
    
    print("=" * 50)
    print("YOLO11 Improved Training Configuration")
    print("=" * 50)
    print(f"Device: {args.device}")
    print(f"Number of classes: {args.num_classes}")
    print(f"Model depth: {args.depth}")
    print(f"Model width: {args.width}")
    print(f"Fusion type: {args.fusion_type}")
    print(f"Attention type: {args.attention_type}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Image size: {args.img_size}")
    print("=" * 50)
    
    # Create model
    print("\nCreating model...")
    model = YOLO11Improved(
        num_classes=args.num_classes,
        in_channels=3,
        depth=args.depth,
        width=args.width,
        fusion_type=args.fusion_type,
        attention_type=args.attention_type
    )
    
    model_info = model.get_model_info()
    print(f"Model created successfully!")
    print(f"Total parameters: {model_info['total_params']:,}")
    print(f"Trainable parameters: {model_info['trainable_params']:,}")
    print(f"Model size: {model_info['model_size_mb']:.2f} MB")
    
    # Move model to device
    model = model.to(args.device)
    
    # Create dummy dataset
    print(f"\nCreating dummy dataset with {args.num_samples} samples...")
    dataset_path = create_dummy_dataset(
        output_dir='data/dummy',
        num_train=args.num_samples,
        num_val=args.num_samples // 5,
        num_test=args.num_samples // 10,
        img_size=args.img_size,
        num_classes=args.num_classes
    )
    print(f"Dataset created at: {dataset_path}")
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    train_dataset = DummyDetectionDataset(
        num_samples=args.num_samples,
        img_size=args.img_size,
        num_classes=args.num_classes
    )
    
    val_dataset = DummyDetectionDataset(
        num_samples=args.num_samples // 5,
        img_size=args.img_size,
        num_classes=args.num_classes
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )
    
    # Create learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6
    )
    
    # Training loop
    print("\nStarting training...")
    print("-" * 50)
    
    best_val_loss = float('inf')
    
    for epoch in range(args.epochs):
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, args.device, epoch, args.epochs)
        
        # Validate
        val_loss = validate(model, val_loader, args.device)
        
        # Update scheduler
        scheduler.step()
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1}/{args.epochs} Summary:")
        print(f"  Train Loss: {train_loss:.6f}")
        print(f"  Val Loss:   {val_loss:.6f}")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'config': config.__dict__
            }, output_dir / 'best_model.pt')
            print(f"  Saved best model (Val Loss: {best_val_loss:.6f})")
            
        # Save periodic model
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'config': config.__dict__
            }, output_dir / f'epoch_{epoch+1}.pt')
            
    print("\n" + "=" * 50)
    print("Training completed!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Models saved to: {output_dir}")
    print("=" * 50)


if __name__ == '__main__':
    main()
