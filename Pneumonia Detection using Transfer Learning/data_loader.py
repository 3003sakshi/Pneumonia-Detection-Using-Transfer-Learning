"""
Data loader module for Pneumonia Detection project.
Handles dataset loading, preprocessing, and augmentation.
"""

import os
import tensorflow as tf
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from tensorflow.keras.preprocessing.image import ImageDataGenerator


class DataLoader:
    """
    Manages dataset loading and preprocessing for pneumonia detection.
    """
    
    def __init__(self, 
                 data_dir: str,
                 validation_split: float = 0.2,
                 test_split: float = 0.1):
        """
        Initialize DataLoader.
        
        Args:
            data_dir: Path to dataset directory
            validation_split: Fraction of data for validation
            test_split: Fraction of data for testing
        """
        self.data_dir = Path(data_dir)
        self.validation_split = validation_split
        self.test_split = test_split
        self.class_names = ['NORMAL', 'PNEUMONIA']
        
    def prepare_datasets(self,
                        image_size: Tuple[int, int] = (224, 224),
                        batch_size: int = 32,
                        augmentation: bool = True) -> Tuple:
        """
        Prepare train, validation, and test datasets.
        
        Args:
            image_size: Target image size (height, width)
            batch_size: Batch size for data loading
            augmentation: Whether to apply data augmentation
            
        Returns:
            Tuple of (train_ds, val_ds, test_ds)
        """
        
        # Data augmentation for training
        if augmentation:
            train_augmentation = ImageDataGenerator(
                rescale=1./255,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                brightness_range=[0.8, 1.2],
                fill_mode='nearest'
            )
        else:
            train_augmentation = ImageDataGenerator(rescale=1./255)
        
        # No augmentation for validation/test
        val_augmentation = ImageDataGenerator(rescale=1./255)
        
        # Load datasets
        train_dir = self.data_dir / 'train'
        val_dir = self.data_dir / 'val'
        test_dir = self.data_dir / 'test'
        
        train_ds = train_augmentation.flow_from_directory(
            train_dir,
            target_size=image_size,
            batch_size=batch_size,
            class_mode='categorical',
            classes=self.class_names
        )
        
        val_ds = val_augmentation.flow_from_directory(
            val_dir,
            target_size=image_size,
            batch_size=batch_size,
            class_mode='categorical',
            classes=self.class_names
        )
        
        test_ds = val_augmentation.flow_from_directory(
            test_dir,
            target_size=image_size,
            batch_size=batch_size,
            class_mode='categorical',
            classes=self.class_names,
            shuffle=False
        )
        
        return train_ds, val_ds, test_ds
    
    @staticmethod
    def count_images(directory: str) -> dict:
        """
        Count images per class in a directory.
        
        Args:
            directory: Path to directory with class subdirectories
            
        Returns:
            Dictionary with class counts
        """
        counts = {}
        for class_name in ['NORMAL', 'PNEUMONIA']:
            class_dir = os.path.join(directory, class_name)
            if os.path.exists(class_dir):
                counts[class_name] = len(os.listdir(class_dir))
            else:
                counts[class_name] = 0
        return counts
    
    def print_dataset_info(self):
        """Print dataset information and statistics."""
        train_dir = self.data_dir / 'train'
        val_dir = self.data_dir / 'val'
        test_dir = self.data_dir / 'test'
        
        print("\n📊 Dataset Distribution")
        print("=" * 50)
        print(f"{'Split':<12} {'NORMAL':>12} {'PNEUMONIA':>12} {'Total':>12}")
        print("-" * 50)
        
        for split_name, split_dir in [('Train', train_dir), 
                                       ('Val', val_dir), 
                                       ('Test', test_dir)]:
            counts = self.count_images(str(split_dir))
            total = sum(counts.values())
            print(f"{split_name:<12} {counts['NORMAL']:>12} "
                  f"{counts['PNEUMONIA']:>12} {total:>12}")
        
        print("=" * 50)


class DataAugmentationPipeline:
    """Advanced data augmentation pipeline."""
    
    @staticmethod
    def create_augmentation_pipeline(image_size: Tuple[int, int] = (224, 224)):
        """
        Create TensorFlow data augmentation pipeline.
        
        Args:
            image_size: Target image size
            
        Returns:
            Data augmentation layer
        """
        data_augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomBrightness(0.1),
        ])
        
        return data_augmentation


if __name__ == "__main__":
    # Example usage
    loader = DataLoader(data_dir='data/raw/')
    loader.print_dataset_info()
    
    # Prepare datasets
    train_ds, val_ds, test_ds = loader.prepare_datasets(
        image_size=(224, 224),
        batch_size=32,
        augmentation=True
    )
    
    print("\n✅ Datasets loaded successfully!")
    print(f"Train batches: {len(train_ds)}")
    print(f"Val batches: {len(val_ds)}")
    print(f"Test batches: {len(test_ds)}")
