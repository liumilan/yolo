import os
import random
import shutil
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageDraw


class DummyDetectionDataset(Dataset):
    def __init__(
        self,
        num_samples: int = 100,
        img_size: int = 640,
        num_classes: int = 5,
        max_objects: int = 5,
        transform=None
    ):
        self.num_samples = num_samples
        self.img_size = img_size
        self.num_classes = num_classes
        self.max_objects = max_objects
        self.transform = transform
        self.class_names = [f'class_{i}' for i in range(num_classes)]
        
    def __len__(self) -> int:
        return self.num_samples
    
    def _generate_random_bbox(self, img_size: int) -> Tuple[int, int, int, int]:
        max_size = min(img_size // 2, 200)
        min_size = 20
        
        w = random.randint(min_size, max_size)
        h = random.randint(min_size, max_size)
        x = random.randint(0, img_size - w)
        y = random.randint(0, img_size - h)
        
        return x, y, x + w, y + h
    
    def _generate_image(self) -> Image.Image:
        background_colors = [
            (200, 200, 200),
            (100, 150, 200),
            (150, 100, 50),
            (50, 100, 50),
            (100, 50, 100)
        ]
        
        bg_color = random.choice(background_colors)
        img = Image.new('RGB', (self.img_size, self.img_size), bg_color)
        draw = ImageDraw.Draw(img)
        
        # Add some random noise/background elements
        for _ in range(random.randint(5, 20)):
            x1, y1 = random.randint(0, self.img_size - 1), random.randint(0, self.img_size - 1)
            x2, y2 = random.randint(x1, self.img_size - 1), random.randint(y1, self.img_size - 1)
            color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            if random.random() > 0.5:
                draw.rectangle([x1, y1, x2, y2], fill=color)
            else:
                draw.ellipse([x1, y1, x2, y2], fill=color)
                
        return img
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self._generate_image()
        draw = ImageDraw.Draw(img)
        
        num_objects = random.randint(1, self.max_objects)
        bboxes = []
        class_ids = []
        
        object_colors = [
            (255, 0, 0),    # Red
            (0, 255, 0),    # Green
            (0, 0, 255),    # Blue
            (255, 255, 0),  # Yellow
            (255, 0, 255),  # Magenta
        ]
        
        for _ in range(num_objects):
            x1, y1, x2, y2 = self._generate_random_bbox(self.img_size)
            class_id = random.randint(0, self.num_classes - 1)
            
            color = object_colors[class_id % len(object_colors)]
            
            if random.random() > 0.5:
                draw.rectangle([x1, y1, x2, y2], fill=color, outline=(0, 0, 0), width=2)
            else:
                draw.ellipse([x1, y1, x2, y2], fill=color, outline=(0, 0, 0), width=2)
            
            # Convert to YOLO format: [class_id, x_center, y_center, width, height]
            x_center = ((x1 + x2) / 2) / self.img_size
            y_center = ((y1 + y2) / 2) / self.img_size
            width = (x2 - x1) / self.img_size
            height = (y2 - y1) / self.img_size
            
            bboxes.append([x_center, y_center, width, height])
            class_ids.append(class_id)
            
        # Convert to numpy arrays
        img_np = np.array(img).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)
        
        # Create target tensor
        targets = torch.zeros((self.max_objects, 5), dtype=torch.float32)
        for i in range(num_objects):
            targets[i, 0] = class_ids[i]
            targets[i, 1:5] = torch.tensor(bboxes[i])
            
        return img_tensor, targets


def create_dummy_dataset(
    output_dir: str,
    num_train: int = 50,
    num_val: int = 20,
    num_test: int = 10,
    img_size: int = 640,
    num_classes: int = 5
) -> str:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    for split in ['train', 'val', 'test']:
        (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_path / split / 'labels').mkdir(parents=True, exist_ok=True)
        
    splits = {
        'train': num_train,
        'val': num_val,
        'test': num_test
    }
    
    class_names = [f'class_{i}' for i in range(num_classes)]
    
    for split, num_samples in splits.items():
        dataset = DummyDetectionDataset(
            num_samples=num_samples,
            img_size=img_size,
            num_classes=num_classes
        )
        
        for idx in range(num_samples):
            img_tensor, targets = dataset[idx]
            
            # Save image
            img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            img = Image.fromarray(img_np)
            img_path = output_path / split / 'images' / f'{split}_{idx:05d}.jpg'
            img.save(img_path)
            
            # Save label
            label_path = output_path / split / 'labels' / f'{split}_{idx:05d}.txt'
            with open(label_path, 'w') as f:
                for obj in targets:
                    if obj[0] >= 0:  # Only write valid objects
                        f.write(f'{int(obj[0])} {obj[1]:.6f} {obj[2]:.6f} {obj[3]:.6f} {obj[4]:.6f}\n')
                        
    # Create dataset.yaml
    yaml_content = f"""
path: {output_path.absolute()}
train: train/images
val: val/images
test: test/images

nc: {num_classes}
names: {class_names}
"""
    
    yaml_path = output_path / 'dataset.yaml'
    with open(yaml_path, 'w') as f:
        f.write(yaml_content.strip())
        
    print(f"Dataset created at: {output_path}")
    print(f"Train samples: {num_train}")
    print(f"Val samples: {num_val}")
    print(f"Test samples: {num_test}")
    print(f"Number of classes: {num_classes}")
    
    return str(yaml_path)


def download_sample_dataset(
    output_dir: str,
    dataset_name: str = 'coco128',
    max_samples: int = 100
) -> str:
    from ultralytics.utils.downloads import download
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if dataset_name == 'coco128':
        url = 'https://github.com/ultralytics/yolov5/releases/download/v1.0/coco128.zip'
        download(url, dir=output_path, unzip=True)
        
        dataset_path = output_path / 'coco128'
        
        if max_samples > 0:
            for split in ['train2017', 'val2017']:
                images_path = dataset_path / 'images' / split
                labels_path = dataset_path / 'labels' / split
                
                if images_path.exists():
                    images = sorted(images_path.glob('*.jpg'))
                    if len(images) > max_samples:
                        for img in images[max_samples:]:
                            img.unlink()
                            label_file = labels_path / f"{img.stem}.txt"
                            if label_file.exists():
                                label_file.unlink()
                                
        yaml_path = dataset_path / 'coco128.yaml'
        if yaml_path.exists():
            return str(yaml_path)
        else:
            return str(dataset_path)
            
    else:
        print(f"Dataset '{dataset_name}' not supported. Creating dummy dataset instead.")
        return create_dummy_dataset(output_dir, num_train=max_samples, num_val=max_samples//5, num_test=max_samples//10)
