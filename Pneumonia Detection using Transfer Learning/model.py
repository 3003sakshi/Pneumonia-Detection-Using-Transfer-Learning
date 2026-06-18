"""
Model architecture for Pneumonia Detection using Transfer Learning.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import (
    VGG16, ResNet50, EfficientNetB0
)
from typing import Optional


class PneumoniaDetectionModel:
    """
    Transfer Learning model for pneumonia detection.
    Supports VGG16, ResNet50, and EfficientNetB0 as base models.
    """
    
    def __init__(self,
                 base_model: str = 'efficientnet',
                 input_size: tuple = (224, 224, 3),
                 num_classes: int = 2,
                 freeze_base: bool = True,
                 dropout_rate: float = 0.5):
        """
        Initialize the model.
        
        Args:
            base_model: 'vgg16', 'resnet50', or 'efficientnet'
            input_size: Input image size (height, width, channels)
            num_classes: Number of output classes
            freeze_base: Whether to freeze base model weights
            dropout_rate: Dropout rate for regularization
        """
        self.base_model_name = base_model
        self.input_size = input_size
        self.num_classes = num_classes
        self.freeze_base = freeze_base
        self.dropout_rate = dropout_rate
        
        self.model = self._build_model()
    
    def _get_base_model(self):
        """Get pre-trained base model."""
        if self.base_model_name == 'vgg16':
            return VGG16(
                input_shape=self.input_size,
                include_top=False,
                weights='imagenet'
            )
        elif self.base_model_name == 'resnet50':
            return ResNet50(
                input_shape=self.input_size,
                include_top=False,
                weights='imagenet'
            )
        elif self.base_model_name == 'efficientnet':
            return EfficientNetB0(
                input_shape=self.input_size,
                include_top=False,
                weights='imagenet'
            )
        else:
            raise ValueError(f"Unknown base model: {self.base_model_name}")
    
    def _build_model(self) -> Model:
        """Build the complete model with transfer learning."""
        
        # Get base model
        base_model = self._get_base_model()
        
        # Freeze base model weights (Phase 1)
        if self.freeze_base:
            base_model.trainable = False
        
        # Build model
        inputs = keras.Input(shape=self.input_size)
        
        # Normalize pixel values
        x = layers.Rescaling(1./255)(inputs)
        
        # Base model
        x = base_model(x, training=False)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Dense layers with dropout
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate * 0.6)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs, name='PneumoniaDetectionModel')
        
        return model
    
    def unfreeze_base_model(self, num_layers: Optional[int] = None):
        """
        Unfreeze base model layers for fine-tuning (Phase 2).
        
        Args:
            num_layers: Number of layers to unfreeze from the end.
                       If None, unfreezes last 30% of layers.
        """
        base_model = self.model.layers[2]  # Base model is typically at index 2
        
        if num_layers is None:
            # Unfreeze last 30% of layers
            num_layers = max(1, len(base_model.layers) // 3)
        
        # Unfreeze specified layers
        for layer in base_model.layers[-num_layers:]:
            layer.trainable = True
        
        print(f"✅ Unfroze {num_layers} layers for fine-tuning")
    
    def get_model(self) -> Model:
        """Return the Keras model."""
        return self.model
    
    def summary(self):
        """Print model summary."""
        return self.model.summary()


class ModelBuilder:
    """Helper class to build models with different configurations."""
    
    @staticmethod
    def create_model(config: dict) -> Model:
        """
        Create model from configuration dictionary.
        
        Args:
            config: Configuration dictionary with model parameters
            
        Returns:
            Compiled Keras model
        """
        model_builder = PneumoniaDetectionModel(
            base_model=config.get('base_model', 'efficientnet'),
            input_size=tuple(config.get('input_size', (224, 224, 3))),
            num_classes=config.get('num_classes', 2),
            dropout_rate=config.get('dropout_rate', 0.5)
        )
        
        model = model_builder.get_model()
        
        return model
    
    @staticmethod
    def compile_model(model: Model,
                     learning_rate: float = 1e-4,
                     loss: str = 'categorical_crossentropy',
                     metrics: list = None):
        """
        Compile model with specified parameters.
        
        Args:
            model: Keras model
            learning_rate: Learning rate for optimizer
            loss: Loss function
            metrics: List of metrics to track
        """
        if metrics is None:
            metrics = ['accuracy', 
                      keras.metrics.Precision(),
                      keras.metrics.Recall()]
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        return model


# Example usage
if __name__ == "__main__":
    print("Building Pneumonia Detection Model...")
    print("=" * 50)
    
    # Create model
    model_builder = PneumoniaDetectionModel(
        base_model='efficientnet',
        input_size=(224, 224, 3),
        num_classes=2,
        dropout_rate=0.5
    )
    
    model = model_builder.get_model()
    
    # Print summary
    print("\n📋 Model Summary:")
    print("=" * 50)
    model.summary()
    
    # Compile model
    print("\n⚙️  Compiling model...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy',
                keras.metrics.Precision(),
                keras.metrics.Recall()]
    )
    
    print("✅ Model ready for training!")
