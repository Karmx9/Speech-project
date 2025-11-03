"""
Advanced Pipeline for SEP-28K Stuttering Detection Model
Incorporates SpecAugment, ResNet-like blocks, GRU option, Focal Loss, etc.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import shutil
import warnings
import argparse
warnings.filterwarnings('ignore')

# Deep Learning Libraries
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tqdm import tqdm

# Audio Processing
import librosa
import random
import torchaudio
import torchaudio.transforms as T


# ============================================================================
# CONFIGURATION
# ============================================================================

class PipelineConfig:
    """Central configuration for the entire pipeline"""
    
    def __init__(self, args=None):
        # Paths
        self.RAW_DATASET_DIR = Path('ml-stuttering-events-dataset')
        self.MULTICLASS_DIR = Path('data_multiclass')
        self.MODELS_DIR = Path('models')
        self.LOGS_DIR = Path('logs')
        self.RESULTS_DIR = Path('results')
        
        # Data Parameters
        self.USE_ALL_DATA = True
        self.SAMPLE_RATE = 16000
        self.N_MELS = 128 # --- HYPERPARAMETER ---
        self.N_FFT = 1024 # --- HYPERPARAMETER ---
        self.HOP_LENGTH = 256 # --- HYPERPARAMETER ---
        self.MAX_AUDIO_LENGTH = 5
        self.MIN_AUDIO_LENGTH = 0.5
        
        # Data Augmentation
        self.USE_AUGMENTATION = True
        self.AUG_PROB = 0.6 # --- HYPERPARAMETER ---
        self.PITCH_SHIFT_RANGE = (-3, 3) # --- HYPERPARAMETER ---
        self.TIME_STRETCH_RANGE = (0.85, 1.15) # --- HYPERPARAMETER ---
        self.NOISE_FACTOR = 0.003 # --- HYPERPARAMETER ---
        self.USE_SPECAUGMENT = True
        self.SPECAUG_FREQ_MASKS = 2 # --- HYPERPARAMETER ---
        self.SPECAUG_TIME_MASKS = 2 # --- HYPERPARAMETER ---
        self.SPECAUG_FREQ_WIDTH = 25 # --- HYPERPARAMETER ---
        self.SPECAUG_TIME_WIDTH = 40 # --- HYPERPARAMETER ---
        
        # Model Parameters
        # Default value set in argparse below
        self.MODEL_TYPE = 'CRNN_LSTM' # Options: 'CRNN_LSTM', 'CRNN_GRU'
        self.BATCH_SIZE = 16
        self.LEARNING_RATE = 0.0001 # --- HYPERPARAMETER ---
        self.NUM_EPOCHS = 100
        self.EARLY_STOPPING_PATIENCE = 15 # --- HYPERPARAMETER ---
        self.USE_MIXED_PRECISION = True
        # Default value set in argparse below
        self.LOSS_FUNCTION = 'FocalLoss' # Options: 'CrossEntropy', 'FocalLoss'
        self.FOCAL_ALPHA = 0.75 # --- HYPERPARAMETER ---
        self.FOCAL_GAMMA = 2.0 # --- HYPERPARAMETER ---
        
        # Classes
        self.LABEL_MAP = {
            'fluent': 0, 'Block': 1, 'Prolongation': 2,
            'SoundRep': 3, 'WordRep': 4,
        }
        self.NUM_CLASSES = len(self.LABEL_MAP)
        
        # Target metrics
        self.TARGET_ACCURACY = 0.85
        self.MIN_CLASS_F1 = 0.70
        self.MAX_ITERATIONS = 5
        
        # Apply command line arguments if provided, overriding defaults
        if args:
            # Only update attributes that were actually passed via command line
            # This prevents None values from argparse overwriting valid defaults
            for key, value in vars(args).items():
                if value is not None:
                     setattr(self, key, value)
            
    def create_directories(self):
        for dir_path in [self.MODELS_DIR, self.LOGS_DIR, self.RESULTS_DIR]:
            dir_path.mkdir(parents=True, exist_ok=True)

# ============================================================================
# DATA AUGMENTATION
# ============================================================================

class AudioAugmentation:
    @staticmethod
    def add_noise(waveform, noise_factor=0.005):
        noise = np.random.randn(len(waveform))
        return waveform + noise_factor * noise

    @staticmethod
    def time_stretch(waveform, rate):
        # Ensure rate is positive before stretching
        if rate <= 0: return waveform
        try:
            return librosa.effects.time_stretch(waveform, rate=rate)
        except Exception as e:
            # print(f"Warning: Time stretch failed with rate {rate}: {e}")
            return waveform # Return original on error


    @staticmethod
    def pitch_shift(waveform, sr, n_steps):
        try:
            return librosa.effects.pitch_shift(waveform, sr=sr, n_steps=n_steps)
        except Exception as e:
            # print(f"Warning: Pitch shift failed: {e}")
            return waveform # Return original on error

    @staticmethod
    def apply_augmentation(waveform, sr, config):
        if random.random() < config.AUG_PROB:
            rate = random.uniform(*config.TIME_STRETCH_RANGE)
            waveform = AudioAugmentation.time_stretch(waveform, rate)
        
        if random.random() < config.AUG_PROB:
            n_steps = random.uniform(*config.PITCH_SHIFT_RANGE)
            waveform = AudioAugmentation.pitch_shift(waveform, sr, n_steps)
        
        if random.random() < config.AUG_PROB:
            waveform = AudioAugmentation.add_noise(waveform, config.NOISE_FACTOR)
        
        return waveform

# ============================================================================
# DATASET CLASS
# ============================================================================

class StutteringDataset(Dataset):
    def __init__(self, data_dir, split='train', config=None, augment=False):
        self.data_dir = Path(data_dir) / split
        self.config = config or PipelineConfig()
        self.split = split
        self.augment = augment and self.config.USE_AUGMENTATION
        self.files = []
        self.labels = []
        
        for label_name, label_id in self.config.LABEL_MAP.items():
            class_dir = self.data_dir / label_name
            if class_dir.exists():
                class_files = list(class_dir.glob('*.wav'))
                self.files.extend(class_files)
                self.labels.extend([label_id] * len(class_files))
            else:
                 print(f"Warning: Directory not found for class '{label_name}' in '{split}' split at {class_dir}")

        if not self.files:
            raise FileNotFoundError(f"No WAV files found in {self.data_dir} for any defined classes.")

        print(f"Loaded {len(self.files)} files from {split} set")
        if self.augment: print(f"  Waveform augmentation: ENABLED")
        if self.augment and self.config.USE_SPECAUGMENT: print(f"  SpecAugment: ENABLED")
            
        self.class_counts = np.bincount(self.labels, minlength=self.config.NUM_CLASSES)
        print(f"  Class distribution: {dict(enumerate(self.class_counts))}")

        self.mel_transform = T.MelSpectrogram(
            sample_rate=self.config.SAMPLE_RATE,
            n_fft=self.config.N_FFT,
            hop_length=self.config.HOP_LENGTH,
            n_mels=self.config.N_MELS
        )
        self.amplitude_to_db = T.AmplitudeToDB(stype="power", top_db=80) # Use power spectrogram & top_db

        if self.config.USE_SPECAUGMENT:
            self.spec_augment = nn.Sequential(
                T.FrequencyMasking(freq_mask_param=self.config.SPECAUG_FREQ_WIDTH),
                T.TimeMasking(time_mask_param=self.config.SPECAUG_TIME_WIDTH)
            )
            self.n_freq_masks = self.config.SPECAUG_FREQ_MASKS
            self.n_time_masks = self.config.SPECAUG_TIME_MASKS
        else:
            self.spec_augment = None

        self.max_length_samples = int(self.config.MAX_AUDIO_LENGTH * self.config.SAMPLE_RATE)
        self.min_length_samples = int(self.config.MIN_AUDIO_LENGTH * self.config.SAMPLE_RATE)

    def get_sample_weights(self):
        class_counts_safe = self.class_counts + 1e-6 # Avoid division by zero
        class_weights = 1.0 / class_counts_safe
        sample_weights = [class_weights[label] for label in self.labels]
        return sample_weights

    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        try:
            waveform, sr = librosa.load(str(self.files[idx]), sr=self.config.SAMPLE_RATE, mono=True)
            
            if self.augment:
                waveform = AudioAugmentation.apply_augmentation(waveform, sr, self.config)
            
            if len(waveform) < self.min_length_samples:
                pad_needed = self.min_length_samples - len(waveform)
                waveform = np.pad(waveform, (0, pad_needed), mode='constant') # Pad with zeros

            if len(waveform) > self.max_length_samples:
                if self.split == 'train':
                    start = random.randint(0, len(waveform) - self.max_length_samples)
                    waveform = waveform[start : start + self.max_length_samples]
                else: # Center crop for validation/test
                    start = (len(waveform) - self.max_length_samples) // 2
                    waveform = waveform[start : start + self.max_length_samples]
            else: # Pad if shorter than max length
                 pad_needed = self.max_length_samples - len(waveform)
                 waveform = np.pad(waveform, (0, pad_needed), mode='constant')
            
            waveform_tensor = torch.FloatTensor(waveform).unsqueeze(0)
            mel_spec = self.mel_transform(waveform_tensor) # Generates power spectrogram
            mel_spec = self.amplitude_to_db(mel_spec) # Convert power to dB

            # Normalize spectrogram (instance-wise)
            mean = mel_spec.mean()
            std = mel_spec.std()
            if std > 0:
                mel_spec = (mel_spec - mean) / std

            if self.augment and self.spec_augment:
                for _ in range(self.n_freq_masks):
                    mel_spec = self.spec_augment[0](mel_spec) # Freq masking
                for _ in range(self.n_time_masks):
                    mel_spec = self.spec_augment[1](mel_spec) # Time masking

            # Ensure correct shape (C=1, M, T)
            if mel_spec.dim() == 2: # If somehow channel dim is lost
                 mel_spec = mel_spec.unsqueeze(0)
            elif mel_spec.shape[0] != 1: # If channel dim isn't 1
                 mel_spec = mel_spec[0].unsqueeze(0) # Take first channel assuming mono source

            return mel_spec, self.labels[idx]
            
        except Exception as e:
            print(f"Error loading {self.files[idx]}: {e}. Returning zeros.")
            n_frames = (self.max_length_samples // self.config.HOP_LENGTH) + 1
            mel_spec = torch.zeros((1, self.config.N_MELS, n_frames))
            # Handle potential edge case where self.labels might be empty if called before initialization
            label_to_return = self.labels[idx] if idx < len(self.labels) else 0
            return mel_spec, label_to_return


# ============================================================================
# IMPROVED MODEL ARCHITECTURE (CRNN with Attention, ResBlocks)
# ============================================================================

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out

class AttentionLayer(nn.Module):
    def __init__(self, hidden_size):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Linear(hidden_size, 1)
        
    def forward(self, rnn_output):
        # rnn_output shape: (B, T, H*2)
        attention_weights = torch.softmax(self.attention(rnn_output), dim=1) # (B, T, 1)
        attended = (rnn_output * attention_weights).sum(dim=1) # (B, H*2) Weighted sum over time
        return attended, attention_weights

class AdvancedCRNN(nn.Module):
    def __init__(self, num_classes=5, input_channels=1, n_mels=128, rnn_type='LSTM'):
        super(AdvancedCRNN, self).__init__()
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), # 128 -> 64
            ResBlock(32, 64, stride=2), # 64 -> 32
            ResBlock(64, 128, stride=2), # 32 -> 16
            ResBlock(128, 256, stride=2), # 16 -> 8
            nn.Dropout(0.3)
        )
        
        rnn_input_size = 256 * (n_mels // 16) # Channels * final_mel_dimension (128 // 2^4 = 8)
        rnn_hidden_size = 256 # --- HYPERPARAMETER ---
        rnn_layers = 2 # --- HYPERPARAMETER ---
        
        if rnn_type.upper() == 'GRU':
             self.rnn = nn.GRU( input_size=rnn_input_size, hidden_size=rnn_hidden_size, num_layers=rnn_layers,
                                batch_first=True, bidirectional=True, dropout=0.3)
        else: # Default LSTM
            self.rnn = nn.LSTM( input_size=rnn_input_size, hidden_size=rnn_hidden_size, num_layers=rnn_layers,
                                batch_first=True, bidirectional=True, dropout=0.3)
            
        self.attention = AttentionLayer(rnn_hidden_size * 2)
        
        self.fc_layers = nn.Sequential(
            nn.Linear(rnn_hidden_size * 2, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        # x: (B, C=1, M, T)
        x = self.conv_layers(x)
        # x: (B, C=256, M_reduced=8, T_reduced)
        
        x = x.permute(0, 3, 1, 2) # (B, T_reduced, C=256, M_reduced=8)
        B, T, C, M = x.shape
        x = x.reshape(B, T, C * M) # (B, T_reduced, Features=256*8)
        
        rnn_out, _ = self.rnn(x) # (B, T_reduced, Hidden*2)
        
        attended, _ = self.attention(rnn_out) # (B, Hidden*2)
        
        output = self.fc_layers(attended) # (B, num_classes)
        return output

# ============================================================================
# FOCAL LOSS IMPLEMENTATION
# ============================================================================

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        # Ensure alpha is a tensor if it's a list/tuple
        if isinstance(alpha, (list, tuple)):
            self.alpha = torch.tensor(alpha)
        else:
            self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: (N, C), targets: (N)
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)

        # Calculate alpha weight
        if isinstance(self.alpha, float): # Simple alpha for all positive classes vs negative
             alpha_weight = torch.ones_like(targets, dtype=torch.float, device=inputs.device)
             # Apply (1-alpha) to class 0 (fluent), alpha to others
             alpha_weight.masked_fill_(targets == 0, 1 - self.alpha)
             alpha_weight.masked_fill_(targets != 0, self.alpha)
        elif isinstance(self.alpha, torch.Tensor): # Per-class alpha
            alpha_tensor = self.alpha.to(device=inputs.device, dtype=torch.float)
            alpha_weight = alpha_tensor[targets]
        else: # No alpha weighting
            alpha_weight = 1.0

        focal_loss = alpha_weight * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# ============================================================================
# ENHANCED TRAINING AND EVALUATION
# ============================================================================

class ModelTrainer:
    def __init__(self, config=None):
        self.config = config or PipelineConfig()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        self.use_amp = self.config.USE_MIXED_PRECISION and self.device.type == 'cuda'
        if self.use_amp:
            print("Mixed precision training: ENABLED")
            self.scaler = torch.cuda.amp.GradScaler()
            
    def calculate_class_weights(self, dataset):
        class_counts = dataset.class_counts
        if np.any(class_counts == 0):
             print("Warning: Some classes have zero samples. Assigning weight 1.")
             class_counts = class_counts + 1

        total = sum(class_counts)
        weights = total / (len(class_counts) * class_counts)
        # Normalize weights
        weights = weights / np.sum(weights) * len(class_counts)
        return torch.FloatTensor(weights)

    def train_model(self, iteration=1):
        print(f"\n{'='*60}\nTRAINING ITERATION {iteration}\n{'='*60}\n")
        
        train_dataset = StutteringDataset(self.config.MULTICLASS_DIR, 'train', self.config, augment=True)
        val_dataset = StutteringDataset(self.config.MULTICLASS_DIR, 'val', self.config, augment=False)
        
        class_weights = self.calculate_class_weights(train_dataset)
        print(f"Class weights for loss: {class_weights.numpy()}")
        use_sampler = False
        
        num_workers = min(os.cpu_count(), 4) if self.device.type == 'cuda' else 0 # Be careful with num_workers on CPU
        print(f"Using {num_workers} dataloader workers.")

        train_loader = DataLoader(
            train_dataset, batch_size=self.config.BATCH_SIZE,
            sampler=WeightedRandomSampler(weights=train_dataset.get_sample_weights(), num_samples=len(train_dataset), replacement=True) if use_sampler else None,
            shuffle=not use_sampler,
            num_workers=num_workers, pin_memory=self.device.type == 'cuda'
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.config.BATCH_SIZE, shuffle=False,
            num_workers=num_workers, pin_memory=self.device.type == 'cuda'
        )
        
        model = AdvancedCRNN(
            num_classes=self.config.NUM_CLASSES, n_mels=self.config.N_MELS, rnn_type=self.config.MODEL_TYPE
        ).to(self.device)
        
        if self.config.LOSS_FUNCTION == 'FocalLoss':
             print("Using Focal Loss")
             criterion = FocalLoss(alpha=self.config.FOCAL_ALPHA, gamma=self.config.FOCAL_GAMMA).to(self.device)
        else:
             print("Using Cross Entropy Loss with class weights")
             criterion = nn.CrossEntropyLoss(weight=class_weights.to(self.device) if class_weights is not None else None)
        
        optimizer = optim.AdamW(model.parameters(), lr=self.config.LEARNING_RATE, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
        
        best_val_f1 = 0.0
        patience_counter = 0
        history = {'train_loss': [], 'train_acc': [], 'train_f1': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}
        model_path = self.config.MODELS_DIR / f'model_iter{iteration}_initial.pth' # Path for initial state
        
        for epoch in range(self.config.NUM_EPOCHS):
            model.train()
            train_loss = 0.0
            train_preds, train_labels = [], []
            
            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.config.NUM_EPOCHS}')
            for inputs, labels in pbar:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                optimizer.zero_grad(set_to_none=True) # More efficient
                
                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                    self.scaler.scale(loss).backward()
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_preds.extend(predicted.cpu().numpy())
                train_labels.extend(labels.cpu().numpy())
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': optimizer.param_groups[0]['lr']:.1E})
                
            train_loss /= len(train_loader)
            train_acc = accuracy_score(train_labels, train_preds)
            train_f1 = f1_score(train_labels, train_preds, average='macro', zero_division=0)
            
            val_loss, val_acc, val_f1, _ = self.evaluate_model(model, val_loader, criterion)
            
            history['train_loss'].append(train_loss); history['train_acc'].append(train_acc); history['train_f1'].append(train_f1)
            history['val_loss'].append(val_loss); history['val_acc'].append(val_acc); history['val_f1'].append(val_f1)
            
            print(f'Epoch {epoch+1}:')
            print(f'  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}')
            print(f'  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}')
            
            scheduler.step()
            
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                model_path = self.config.MODELS_DIR / f'model_iter{iteration}_best.pth' # Update path for best model
                torch.save({ 'epoch': epoch, 'model_state_dict': model.state_dict(),
                             'optimizer_state_dict': optimizer.state_dict(),
                             'val_f1': val_f1, 'val_acc': val_acc}, model_path)
                print(f'  ✅ Saved new best model (F1: {val_f1:.4f}) to {model_path}')
            else:
                patience_counter += 1
                
            if patience_counter >= self.config.EARLY_STOPPING_PATIENCE:
                print(f'\n⏹️  Early stopping triggered after {epoch+1} epochs')
                break
                
        history_path = self.config.LOGS_DIR / f'history_iter{iteration}.json'
        with open(history_path, 'w') as f: json.dump(history, f, indent=2)
        
        # Check if a model was ever saved
        if best_val_f1 == 0.0 or not model_path.exists():
            print("Warning: No improvement in validation F1 score. No best model saved.")
            model_path = None # Ensure path is None if no model saved

        return best_val_f1, model_path

    def evaluate_model(self, model, data_loader, criterion):
        model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for inputs, labels in data_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                outputs = model(inputs)
                if criterion:
                     # Calculate loss only if criterion is provided and inputs/labels are valid
                    if inputs.numel() > 0 and labels.numel() > 0:
                        try:
                           loss = criterion(outputs, labels)
                           total_loss += loss.item()
                        except IndexError: # Handle potential empty batch issues
                           pass

                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(data_loader) if criterion and len(data_loader) > 0 else 0.0
        # Ensure labels/preds are not empty before calculating metrics
        if not all_labels or not all_preds:
            print("Warning: No labels or predictions found during evaluation.")
            return avg_loss, 0.0, 0.0, np.zeros(self.config.NUM_CLASSES)

        accuracy = accuracy_score(all_labels, all_preds)
        macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        per_class_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0,
                                labels=list(range(self.config.NUM_CLASSES)))

        return avg_loss, accuracy, macro_f1, per_class_f1

    def test_model(self, model_path, iteration=1):
        if not model_path or not model_path.exists():
            print(f"❌ ERROR: Best model path not found or invalid: {model_path}")
            return 0.0, 0.0, False

        print(f"\n{'='*60}\nTESTING MODEL - ITERATION {iteration}\n{'='*60}\n")
        num_workers = min(os.cpu_count(), 4) if self.device.type == 'cuda' else 0

        test_dataset = StutteringDataset(self.config.MULTICLASS_DIR, 'test', self.config)
        test_loader = DataLoader(test_dataset, batch_size=self.config.BATCH_SIZE, shuffle=False, num_workers=num_workers)

        model = AdvancedCRNN(
            num_classes=self.config.NUM_CLASSES, n_mels=self.config.N_MELS, rnn_type=self.config.MODEL_TYPE
        ).to(self.device)

        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            # Handle potential DataParallel wrapping if saved that way
            state_dict = checkpoint['model_state_dict']
            if list(state_dict.keys())[0].startswith('module.'):
                 state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
            model.load_state_dict(state_dict)
        except Exception as e:
            print(f"❌ ERROR loading model state dict from {model_path}: {e}")
            return 0.0, 0.0, False
        model.eval()

        test_loss, test_acc, test_f1, per_class_f1 = self.evaluate_model(model, test_loader, criterion=None)

        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, labels in tqdm(test_loader, desc='Generating Test Predictions'):
                inputs = inputs.to(self.device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())

        class_names = [name for name, _ in sorted(self.config.LABEL_MAP.items(), key=lambda x: x[1])]
        report = classification_report(all_labels, all_preds, target_names=class_names, digits=4, zero_division=0, labels=list(range(len(class_names))))
        conf_matrix = confusion_matrix(all_labels, all_preds, labels=list(range(self.config.NUM_CLASSES)))

        print(f"\n{'='*60}\nTEST RESULTS:\n  Accuracy: {test_acc:.4f}\n  Macro F1: {test_f1:.4f}\n{'='*60}")
        print("\nPer-Class F1 Scores:")
        for i, name in enumerate(class_names):
             f1_val = per_class_f1[i] if i < len(per_class_f1) else 0.0 # Handle case where a class might not be in test set
             print(f"  {name:15s}: {f1_val:.4f}")

        print("\nClassification Report:\n", report)
        print("\nConfusion Matrix:\n", conf_matrix)

        min_f1 = per_class_f1.min() if len(per_class_f1) > 0 else 0.0
        meets_requirements = (test_acc >= self.config.TARGET_ACCURACY and min_f1 >= self.config.MIN_CLASS_F1)

        print(f"\n{'='*60}")
        if meets_requirements: print(f"✅ ALL TARGETS MET!")
        else:
            print(f"❌ Targets not met:")
            if test_acc < self.config.TARGET_ACCURACY: print(f"    Accuracy: {test_acc:.4f} < {self.config.TARGET_ACCURACY}")
            if min_f1 < self.config.MIN_CLASS_F1: print(f"    Min F1: {min_f1:.4f} < {self.config.MIN_CLASS_F1}")
        print(f"{'='*60}")

        results = { 'iteration': iteration, 'accuracy': float(test_acc), 'macro_f1': float(test_f1),
                    'per_class_f1': per_class_f1.tolist(), 'report': report, 'confusion_matrix': conf_matrix.tolist(),
                    'meets_requirements': meets_requirements, 'timestamp': datetime.now().isoformat()}

        results_path = self.config.RESULTS_DIR / f'test_results_iter{iteration}.json'
        with open(results_path, 'w') as f: json.dump(results, f, indent=2)

        return test_acc, test_f1, meets_requirements

# ============================================================================
# INFERENCE PIPELINE
# ============================================================================

class StutteringPredictor:
    def __init__(self, model_path, config=None):
        self.config = config or PipelineConfig()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model = AdvancedCRNN(
            num_classes=self.config.NUM_CLASSES, n_mels=self.config.N_MELS, rnn_type=self.config.MODEL_TYPE
        ).to(self.device)

        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            # Handle potential DataParallel wrapping
            state_dict = checkpoint['model_state_dict']
            if list(state_dict.keys())[0].startswith('module.'):
                 state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
            self.model.load_state_dict(state_dict)
        except Exception as e:
            print(f"❌ ERROR loading model state dict from {model_path}: {e}")
            raise
        self.model.eval()

        self.idx_to_label = {v: k for k, v in self.config.LABEL_MAP.items()}

        print(f"Model loaded from: {model_path}")
        print(f"Ready for inference on device: {self.device}")

    def predict(self, audio_path, return_probabilities=False):
        try:
            waveform, sr = librosa.load(str(audio_path), sr=self.config.SAMPLE_RATE, mono=True)

            max_samples = int(self.config.MAX_AUDIO_LENGTH * self.config.SAMPLE_RATE)
            if len(waveform) > max_samples: waveform = waveform[:max_samples]
            else: waveform = np.pad(waveform, (0, max_samples - len(waveform)), mode='constant')

            mel_spec = librosa.feature.melspectrogram(
                y=waveform, sr=self.config.SAMPLE_RATE, n_fft=self.config.N_FFT,
                hop_length=self.config.HOP_LENGTH, n_mels=self.config.N_MELS
            )
            mel_spec = librosa.power_to_db(mel_spec, ref=np.max)

            mean = mel_spec.mean(); std = mel_spec.std()
            if std > 0: mel_spec = (mel_spec - mean) / std

            mel_spec = torch.FloatTensor(mel_spec).unsqueeze(0).unsqueeze(0) # (B=1, C=1, M, T)
            mel_spec = mel_spec.to(self.device)

            with torch.no_grad():
                output = self.model(mel_spec)
                probabilities = torch.softmax(output, dim=1)
                confidence, predicted = torch.max(probabilities, 1)

            prediction = self.idx_to_label.get(predicted.item(), "Unknown") # Use .get for safety
            confidence = confidence.item()

            if return_probabilities:
                probs = {self.idx_to_label.get(i, f"Class_{i}"): probabilities[0][i].item()
                         for i in range(self.config.NUM_CLASSES)}
                return prediction, confidence, probs
            else:
                return prediction, confidence

        except Exception as e:
            print(f"Error during prediction for {audio_path}: {e}")
            if return_probabilities: return "Error", 0.0, {}
            else: return "Error", 0.0

# ============================================================================
# MAIN PIPELINE & ARGUMENT PARSING
# ============================================================================

def main(args):
    print("\n" + "="*80 + "\nADVANCED SEP-28K STUTTERING DETECTION PIPELINE\n" + "="*80 + "\n")
    
    config = PipelineConfig(args)
    config.create_directories()
    trainer = ModelTrainer(config)
    
    if not config.MULTICLASS_DIR.exists():
        print(f"❌ ERROR: Multiclass dataset not found at {config.MULTICLASS_DIR}")
        print("    Please run 'multiclass_extraction.py' first.")
        return
    
    best_test_f1 = 0.0
    best_model_path = None
    
    for iteration in range(1, config.MAX_ITERATIONS + 1):
        print(f"\n{'#'*80}\n# PIPELINE ITERATION {iteration}/{config.MAX_ITERATIONS}\n{'#'*80}\n")
        
        val_f1, model_path = trainer.train_model(iteration)
        
        if model_path is None or not model_path.exists():
            print("No model was saved during training (validation F1 likely didn't improve). Stopping iteration.")
            # If it's the first iteration and no model saved, stop entirely
            if iteration == 1:
                print("Stopping pipeline as no model was saved in the first iteration.")
                break
            else: # Otherwise, try testing the best model from previous iterations
                 print("Attempting to test the best model found so far.")
                 if best_model_path:
                      test_acc, test_f1, meets_requirements = trainer.test_model(best_model_path, iteration)
                 else:
                      print("No previously saved best model found. Stopping pipeline.")
                      break
        else: # A model was saved in this iteration, test it
            test_acc, test_f1, meets_requirements = trainer.test_model(model_path, iteration)

            if test_f1 > best_test_f1:
                best_test_f1 = test_f1
                best_model_path = model_path # Update the overall best model path
        
        if meets_requirements:
            print(f"\n{'='*80}\n🎉 TARGET METRICS ACHIEVED: Acc={test_acc:.4f}, Min F1 Met\n{'='*80}")
            print(f"\nFinal model saved at: {model_path or best_model_path}") # Use current or best overall
            
            final_model_path = config.MODELS_DIR / 'final_model.pth'
            if model_path and model_path.exists():
                 shutil.copy(model_path, final_model_path)
                 print(f"Final model also saved as: {final_model_path}")
            elif best_model_path and best_model_path.exists():
                 shutil.copy(best_model_path, final_model_path)
                 print(f"Final model (best F1 overall) also saved as: {final_model_path}")
            break
        else:
            print(f"\n{'='*80}\nCurrent metrics below target. Continuing...\n{'='*80}")
    else: # Loop finished without break
        print(f"\n{'='*80}\n⚠️  Max iterations reached.\n    Best test F1 achieved: {best_test_f1:.4f}\n{'='*80}")
        if best_model_path and best_model_path.exists():
             final_model_path = config.MODELS_DIR / 'final_model_best_f1.pth'
             try:
                 shutil.copy(best_model_path, final_model_path)
                 print(f"Best model overall (based on F1) saved as: {final_model_path}")
             except Exception as e:
                 print(f"Error copying best model: {e}")
        else:
             print("No best model was saved during the iterations.")

    print("\n" + "="*80 + "\nPIPELINE COMPLETE\n" + "="*80 + "\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Advanced Stuttering Detection Pipeline')
    # Add command-line arguments to override PipelineConfig defaults
    parser.add_argument('--lr', type=float, dest='LEARNING_RATE', help='Learning rate (e.g., 0.0001)')
    parser.add_argument('--batch_size', type=int, dest='BATCH_SIZE', help='Batch size (e.g., 16)')
    parser.add_argument('--epochs', type=int, dest='NUM_EPOCHS', help='Max number of epochs (e.g., 100)')
    parser.add_argument('--patience', type=int, dest='EARLY_STOPPING_PATIENCE', help='Early stopping patience (e.g., 15)')
    parser.add_argument('--rnn_type', choices=['LSTM', 'GRU'], dest='MODEL_TYPE', help='Type of RNN layer (LSTM or GRU)')
    parser.add_argument('--loss', choices=['CrossEntropy', 'FocalLoss'], dest='LOSS_FUNCTION', help='Loss function (CrossEntropy or FocalLoss)')
    parser.add_argument('--max_len', type=int, dest='MAX_AUDIO_LENGTH', help='Max audio length in seconds (e.g., 5)')
    parser.add_argument('--no_aug', action='store_false', dest='USE_AUGMENTATION', help='Disable waveform augmentation')
    parser.add_argument('--no_specaug', action='store_false', dest='USE_SPECAUGMENT', help='Disable SpecAugment')
    parser.add_argument('--no_amp', action='store_false', dest='USE_MIXED_PRECISION', help='Disable mixed precision')

    args = parser.parse_args()

    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    main(args)

    # --- EXAMPLE INFERENCE ---
    # After training, you can uncomment and modify this to test prediction
    # print("\n--- Running Example Inference ---")
    # try:
    #     config = PipelineConfig() # Load default config for predictor
    #     final_model_path = config.MODELS_DIR / 'final_model.pth'
    #     if not final_model_path.exists():
    #          final_model_path = config.MODELS_DIR / 'final_model_best_f1.pth' # Try best F1 if final doesn't exist
    #     if not final_model_path.exists():
    #          # If still no model, try finding the last saved best model
    #          saved_models = sorted(config.MODELS_DIR.glob('model_iter*_best.pth'), key=os.path.getmtime, reverse=True)
    #          if saved_models: final_model_path = saved_models[0]
    #
    #     if final_model_path and final_model_path.exists():
    #          print(f"Using model: {final_model_path}")
    #          predictor = StutteringPredictor(final_model_path, config)
    #          # Find a sample test audio file
    #          test_file = next((config.MULTICLASS_DIR / 'test').rglob('*.wav'), None)
    #          if test_file:
    #               print(f"\nPredicting on sample file: {test_file}")
    #               pred, conf, probs = predictor.predict(test_file, return_probabilities=True)
    #               print(f"  Prediction: {pred}, Confidence: {conf:.4f}")
    #               print("  Probabilities:")
    #               for label, prob in probs.items(): print(f"    {label}: {prob:.4f}")
    #          else: print("Could not find a sample test file for inference.")
    #     else:
    #          print("Could not find a trained model file to run inference.")
    # except Exception as e:
    #      print(f"Error during example inference: {e}")
