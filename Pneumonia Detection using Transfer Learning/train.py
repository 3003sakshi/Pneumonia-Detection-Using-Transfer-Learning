"""
Training pipeline for Pneumonia Detection model.
Includes two-phase training: feature extraction and fine-tuning.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks
import json
from pathlib import Path
from typing import Dict, Tuple, Optional


class Trainer:
    """
    Trainer class for two-phase transfer learning training.
    """
    
    def __init__(self,
                 model: keras.Model,
                 learning_rate: float = 1e-4,
                 model_dir: str = 'models/'):
        """
        Initialize trainer.
        
        Args:
            model: Keras model to train
            learning_rate: Learning rate for training
            model_dir: Directory to save models
        """
        self.model = model
        self.learning_rate = learning_rate
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        # Compile model
        self._compile_model()
    
    def _compile_model(self):
        """Compile model with Adam optimizer."""
        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')
            ]
        )
    
    def _get_callbacks(self, 
                      phase: str = 'phase1',
                      patience: int = 10) -> list:
        """
        Get training callbacks.
        
        Args:
            phase: 'phase1' or 'phase2'
            patience: Early stopping patience
            
        Returns:
            List of callbacks
        """
        callback_list = [
            # Early stopping
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model checkpoint
            callbacks.ModelCheckpoint(
                str(self.model_dir / f'best_model_{phase}.keras'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            
            # Learning rate reduction
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            
            # TensorBoard
            callbacks.TensorBoard(
                log_dir='./logs',
                histogram_freq=1,
                write_graph=True
            )
        ]
        
        return callback_list
    
    def train(self,
              train_ds: tf.data.Dataset,
              val_ds: tf.data.Dataset,
              epochs_phase1: int = 20,
              epochs_phase2: int = 30,
              batch_size: int = 32,
              patience: int = 10) -> Dict:
        """
        Execute two-phase training: feature extraction + fine-tuning.
        
        Args:
            train_ds: Training dataset
            val_ds: Validation dataset
            epochs_phase1: Epochs for phase 1 (feature extraction)
            epochs_phase2: Epochs for phase 2 (fine-tuning)
            batch_size: Batch size
            patience: Early stopping patience
            
        Returns:
            Dictionary with training history
        """
        
        print("\n" + "="*60)
        print("🚀 PHASE 1: FEATURE EXTRACTION (Frozen Base)")
        print("="*60)
        
        # Phase 1: Feature extraction with frozen base
        callbacks_phase1 = self._get_callbacks('phase1', patience)
        
        history_phase1 = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs_phase1,
            callbacks=callbacks_phase1,
            verbose=1
        )
        
        print("\n" + "="*60)
        print("🔓 PHASE 2: FINE-TUNING (Unfrozen Layers)")
        print("="*60)
        
        # Phase 2: Fine-tuning with unfrozen layers
        base_model = self.model.layers[2]  # Get base model
        
        # Unfreeze last 30% of layers
        num_layers_to_unfreeze = max(1, len(base_model.layers) // 3)
        
        for layer in base_model.layers[-num_layers_to_unfreeze:]:
            layer.trainable = True
        
        print(f"\n✅ Unfroze {num_layers_to_unfreeze} layers for fine-tuning")
        
        # Recompile with lower learning rate
        lower_lr = self.learning_rate / 10
        optimizer = keras.optimizers.Adam(learning_rate=lower_lr)
        
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')
            ]
        )
        
        # Phase 2 training
        callbacks_phase2 = self._get_callbacks('phase2', patience)
        
        history_phase2 = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs_phase2,
            callbacks=callbacks_phase2,
            initial_epoch=epochs_phase1,
            verbose=1
        )
        
        # Combine histories
        combined_history = self._combine_histories(history_phase1, history_phase2)
        
        # Save final model
        print("\n💾 Saving final model...")
        self.model.save(str(self.model_dir / 'pneumonia_detector.keras'))
        
        # Save training history
        self._save_history(combined_history)
        
        print("\n" + "="*60)
        print("✅ Training Complete!")
        print("="*60)
        
        return combined_history
    
    @staticmethod
    def _combine_histories(history1, history2) -> Dict:
        """Combine training histories from two phases."""
        combined = {}
        
        for key in history1.history.keys():
            combined[key] = (history1.history[key] + 
                           history2.history[key])
        
        return combined
    
    def _save_history(self, history: Dict):
        """Save training history to JSON file."""
        history_file = self.model_dir / 'training_history.json'
        
        with open(history_file, 'w') as f:
            json.dump(history, f, indent=4)
        
        print(f"📊 History saved to {history_file}")


class TrainConfig:
    """Configuration for training."""
    
    def __init__(self, config_dict: dict = None):
        """Initialize configuration."""
        self.config = config_dict or self._default_config()
    
    @staticmethod
    def _default_config() -> dict:
        """Default training configuration."""
        return {
            'batch_size': 32,
            'epochs_phase1': 20,
            'epochs_phase2': 30,
            'learning_rate': 1e-4,
            'early_stopping_patience': 10,
            'model_dir': 'models/'
        }
    
    def get(self, key: str, default=None):
        """Get configuration value."""
        return self.config.get(key, default)


# Example usage
if __name__ == "__main__":
    print("Training Pipeline Example")
    print("=" * 50)
    
    print("\nNote: This is a template. Use in full training pipeline:")
    print("""
    from src.model import PneumoniaDetectionModel
    from src.train import Trainer
    from src.data_loader import DataLoader
    
    # Load data
    loader = DataLoader('data/raw/')
    train_ds, val_ds, test_ds = loader.prepare_datasets()
    
    # Create model
    model_builder = PneumoniaDetectionModel('efficientnet')
    model = model_builder.get_model()
    
    # Train
    trainer = Trainer(model)
    history = trainer.train(
        train_ds, val_ds,
        epochs_phase1=20,
        epochs_phase2=30,
        patience=10
    )
    """)
