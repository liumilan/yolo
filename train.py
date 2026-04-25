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
from yolo11_improved.loss import YOLOLoss
from yolo11_improved.metrics import DetectorEvaluator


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
    parser.add_argument('--reg_max', type=int, default=16, help='Distribution focal loss max')
    parser.add_argument('--strides', type=int, nargs='+', default=[8, 16, 32], help='Strides for each detection scale')
    
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def train_one_epoch(model, dataloader, optimizer, criterion, device, epoch, num_epochs):
    model.train()
    total_loss = 0.0
    total_box_loss = 0.0
    total_dfl_loss = 0.0
    total_cls_loss = 0.0
    num_batches = len(dataloader)
    
    pbar = tqdm(enumerate(dataloader), total=num_batches, desc=f'Epoch {epoch+1}/{num_epochs}')
    
    for batch_idx, (images, targets) in pbar:
        images = images.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        
        loss_dict = criterion(outputs, targets, device=device)
        
        total_loss_val = loss_dict['total_loss']
        box_loss_val = loss_dict['box_loss']
        dfl_loss_val = loss_dict['dfl_loss']
        cls_loss_val = loss_dict['cls_loss']
        
        total_loss_val.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        
        optimizer.step()
        
        total_loss += total_loss_val.item()
        total_box_loss += box_loss_val.item()
        total_dfl_loss += dfl_loss_val.item()
        total_cls_loss += cls_loss_val.item()
        
        pbar.set_postfix({
            'total': f'{total_loss_val.item():.4f}',
            'box': f'{box_loss_val.item():.4f}',
            'dfl': f'{dfl_loss_val.item():.4f}',
            'cls': f'{cls_loss_val.item():.4f}'
        })
        
    return {
        'total_loss': total_loss / num_batches,
        'box_loss': total_box_loss / num_batches,
        'dfl_loss': total_dfl_loss / num_batches,
        'cls_loss': total_cls_loss / num_batches
    }


def validate(model, dataloader, criterion, evaluator, device, num_classes, img_size=640):
    model.eval()
    total_loss = 0.0
    total_box_loss = 0.0
    total_dfl_loss = 0.0
    total_cls_loss = 0.0
    num_batches = len(dataloader)
    
    evaluator.reset()
    
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc='Validating', leave=False):
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            
            loss_dict = criterion(outputs, targets, device=device)
            
            total_loss += loss_dict['total_loss'].item()
            total_box_loss += loss_dict['box_loss'].item()
            total_dfl_loss += loss_dict['dfl_loss'].item()
            total_cls_loss += loss_dict['cls_loss'].item()
            
            original_targets = []
            for batch_idx in range(targets.shape[0]):
                batch_targets = targets[batch_idx]
                valid_mask = batch_targets[:, 0] >= 0
                valid_targets = batch_targets[valid_mask].clone()
                
                valid_targets[:, 1] = valid_targets[:, 1] * img_size
                valid_targets[:, 2] = valid_targets[:, 2] * img_size
                valid_targets[:, 3] = valid_targets[:, 3] * img_size
                valid_targets[:, 4] = valid_targets[:, 4] * img_size
                
                original_targets.append(valid_targets)
            
            evaluator.update(outputs, original_targets, device=device)
    
    metrics = evaluator.compute()
    
    return {
        'total_loss': total_loss / num_batches,
        'box_loss': total_box_loss / num_batches,
        'dfl_loss': total_dfl_loss / num_batches,
        'cls_loss': total_cls_loss / num_batches,
        'map_50': metrics['map_50'],
        'map': metrics['map']
    }


def main():
    args = parse_args()
    
    set_seed(args.seed)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    config = get_config(args.config)
    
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
    
    save_config(config, output_dir / 'config.yaml')
    
    print("=" * 60)
    print("YOLO11 Improved Training Configuration")
    print("=" * 60)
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
    print("=" * 60)
    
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
    
    model = model.to(args.device)
    
    print(f"\nCreating loss function...")
    criterion = YOLOLoss(
        nc=args.num_classes,
        reg_max=args.reg_max,
        strides=tuple(args.strides)
    )
    print("Loss function created successfully!")
    
    print(f"\nCreating evaluator (mAP metric)...")
    evaluator = DetectorEvaluator(
        nc=args.num_classes,
        reg_max=args.reg_max,
        strides=tuple(args.strides),
        conf_thres=0.001,
        iou_thres=0.6
    )
    print("Evaluator created successfully!")
    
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
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6
    )
    
    print("\nStarting training...")
    print("-" * 60)
    
    best_map = 0.0
    best_loss = float('inf')
    
    log_file = output_dir / 'training_log.txt'
    
    with open(log_file, 'w') as f:
        f.write("Epoch,Train_Loss,Train_Box,Train_DFL,Train_Cls,Val_Loss,Val_Box,Val_DFL,Val_Cls,mAP@0.5,mAP@0.5:0.95,LR\n")
    
    for epoch in range(args.epochs):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, args.device, epoch, args.epochs
        )
        
        val_metrics = validate(
            model, val_loader, criterion, evaluator, args.device, args.num_classes, args.img_size
        )
        
        scheduler.step()
        
        print(f"\nEpoch {epoch+1}/{args.epochs} Summary:")
        print(f"  Train Total Loss: {train_metrics['total_loss']:.4f}")
        print(f"    Box: {train_metrics['box_loss']:.4f}, DFL: {train_metrics['dfl_loss']:.4f}, Cls: {train_metrics['cls_loss']:.4f}")
        print(f"  Val Total Loss: {val_metrics['total_loss']:.4f}")
        print(f"    Box: {val_metrics['box_loss']:.4f}, DFL: {val_metrics['dfl_loss']:.4f}, Cls: {val_metrics['cls_loss']:.4f}")
        print(f"  mAP@0.5: {val_metrics['map_50']:.4f}")
        print(f"  mAP@0.5:0.95: {val_metrics['map']:.4f}")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.2e}")
        
        with open(log_file, 'a') as f:
            f.write(f"{epoch+1},{train_metrics['total_loss']:.6f},{train_metrics['box_loss']:.6f},{train_metrics['dfl_loss']:.6f},{train_metrics['cls_loss']:.6f},{val_metrics['total_loss']:.6f},{val_metrics['box_loss']:.6f},{val_metrics['dfl_loss']:.6f},{val_metrics['cls_loss']:.6f},{val_metrics['map_50']:.6f},{val_metrics['map']:.6f},{optimizer.param_groups[0]['lr']:.2e}\n")
        
        if val_metrics['map'] > best_map:
            best_map = val_metrics['map']
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'config': config.__dict__,
                'args': vars(args)
            }, output_dir / 'best_map_model.pt')
            print(f"  Saved best mAP model (mAP@0.5:0.95: {best_map:.4f})")
        
        if val_metrics['total_loss'] < best_loss:
            best_loss = val_metrics['total_loss']
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'config': config.__dict__,
                'args': vars(args)
            }, output_dir / 'best_loss_model.pt')
            print(f"  Saved best loss model (Val Loss: {best_loss:.4f})")
        
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'config': config.__dict__,
                'args': vars(args)
            }, output_dir / f'epoch_{epoch+1}.pt')
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Best mAP@0.5:0.95: {best_map:.6f}")
    print(f"Best validation loss: {best_loss:.6f}")
    print(f"Models saved to: {output_dir}")
    print(f"Training log: {log_file}")
    print("=" * 60)


if __name__ == '__main__':
    main()
