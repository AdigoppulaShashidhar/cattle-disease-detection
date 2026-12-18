"""
Configuration file for Cattle Disease Classification Pipeline
High-Accuracy CNN + SVM Model (Target: 90-97%)
"""

import os
from pathlib import Path

# ============================================================================
# PATHS
# ============================================================================
BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR

# Dataset folders
YOLO_DATASETS = [
    DATASET_DIR / "cattle diseases.v2i.yolov8",
    DATASET_DIR / "cow and mastitis detection.v7i.yolov8",
    DATASET_DIR / "cow and mastitis detection.v18i.yolov8"
]

KAGGLE_DATASETS = [
    DATASET_DIR / "lumpy and foot and mouth dataset",
    DATASET_DIR / "Lumpy Skin Images Dataset" / "Lumpy Skin Images Dataset"
]

# Output directories
OUTPUT_DIR = BASE_DIR / "output"
PROCESSED_DATA_DIR = OUTPUT_DIR / "processed_data"
MODELS_DIR = OUTPUT_DIR / "models"
REPORTS_DIR = OUTPUT_DIR / "reports"
DEPLOYMENT_DIR = OUTPUT_DIR / "deployment"

# Create output directories
for dir_path in [OUTPUT_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, DEPLOYMENT_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ============================================================================
# CLASS MAPPING
# ============================================================================
# Canonical class names for normalization
CLASS_MAPPING = {
    # From YOLO datasets
    'Bovine FDM': 'foot_and_mouth',
    'Bovine Mastitis': 'mastitis',
    'lumpy skin': 'lumpy_skin',
    'Lumpy_infected_cow': 'lumpy_skin',
    'mastitis_infected_udder': 'mastitis',
    'Mastitis_infected_udder': 'mastitis',
    'healthy_cow': 'healthy',
    'healthy_udder': 'healthy',
    'Healthy_udder': 'healthy',
    'sehat': 'healthy',
    'Healthy Canis': 'healthy',
    
    # From Kaggle datasets
    'foot-and-mouth': 'foot_and_mouth',
    'lumpy': 'lumpy_skin',
    'Lumpy Skin': 'lumpy_skin',
    'Normal Skin': 'healthy',
    'healthy': 'healthy',
    
    # Other classes (will be analyzed but may be excluded)
    'bacterial-dermatosis': 'other_disease',
    'fungal-infection': 'other_disease',
    'hypersensitivity-allergic-dermatosis': 'other_disease',
    'pinkeye': 'other_disease',
    'Cow_Feeding': 'exclude',
    'Cow_drinking_water': 'exclude',
    'Cow_lying': 'exclude',
    'Cow_standing': 'exclude',
}

# Final target classes
TARGET_CLASSES = ['foot_and_mouth', 'lumpy_skin', 'mastitis', 'healthy', 'other_disease']

# ============================================================================
# DATA PREPROCESSING
# ============================================================================
IMAGE_SIZE = 224  # EfficientNet standard
RANDOM_SEED = 42
TEST_SPLIT = 0.10
VAL_SPLIT = 0.10
TRAIN_SPLIT = 0.80

# Data cleaning
REMOVE_DUPLICATES = True
CHECK_CORRUPTED = True
MIN_IMAGE_SIZE = 50  # Minimum width/height in pixels

# Class balancing
BALANCE_STRATEGY = 'oversample'  # 'oversample', 'undersample', 'focal_loss', 'class_weights'
MIN_SAMPLES_PER_CLASS = 100
MAX_SAMPLES_PER_CLASS = 5000

# ============================================================================
# DATA AUGMENTATION
# ============================================================================
AUGMENTATION_CONFIG = {
    'train': {
        'horizontal_flip': 0.5,
        'vertical_flip': 0.3,
        'rotation_range': 25,
        'width_shift_range': 0.2,
        'height_shift_range': 0.2,
        'zoom_range': 0.2,
        'brightness_range': [0.8, 1.2],
        'shear_range': 10,
        'fill_mode': 'reflect',
        'apply_clahe': True,
        'gaussian_noise': 0.01,
        'gaussian_blur': 0.3,
        'mixup_alpha': 0.2,
        'cutmix_alpha': 0.2,
    },
    'val': {
        'apply_clahe': False,
    },
    'test': {
        'apply_clahe': False,
    }
}

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================
CNN_BACKBONES = [
    'efficientnet_b0',
    'efficientnet_b3',
    'resnet50',
    'densenet121'
]

EMBEDDING_DIM = 512  # Dimension for SVM input

# Fine-tuning strategy
FREEZE_BACKBONE_EPOCHS = 5  # Freeze backbone for first N epochs
UNFREEZE_LAYERS = -3  # Unfreeze last N layers

# ============================================================================
# TRAINING HYPERPARAMETERS
# ============================================================================
TRAINING_CONFIG = {
    'batch_size': [16, 32, 64],
    'learning_rate': [1e-5, 5e-5, 1e-4, 5e-4, 1e-3],
    'weight_decay': [1e-6, 1e-5, 1e-4, 1e-3],
    'dropout': [0.2, 0.3, 0.4, 0.5, 0.6],
    'optimizer': ['adamw', 'sgd'],
    'loss': ['crossentropy', 'focal', 'label_smoothing'],
    'focal_gamma': 2.0,
    'label_smoothing': 0.1,
}

# Default training parameters
# Optimized for RTX 3050 (6GB VRAM)
DEFAULT_BATCH_SIZE = 16  # Reduced for 6GB VRAM to prevent OOM errors
DEFAULT_LR = 1e-4
DEFAULT_EPOCHS = 50
DEFAULT_OPTIMIZER = 'adamw'
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_DROPOUT = 0.4

# Learning rate scheduling
LR_SCHEDULER = 'reduce_on_plateau'
LR_PATIENCE = 4
LR_FACTOR = 0.2
LR_MIN = 1e-7

# Early stopping
EARLY_STOPPING_PATIENCE = 12
EARLY_STOPPING_MIN_DELTA = 0.001

# Mixed precision training
USE_MIXED_PRECISION = True

# ============================================================================
# SVM HYPERPARAMETERS
# ============================================================================
SVM_CONFIG = {
    'kernel': 'rbf',
    'C': [0.01, 0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 1e-3, 1e-4],
    'class_weight': 'balanced',
    'max_iter': 10000,
    'probability': True,
}

# ============================================================================
# CROSS-VALIDATION
# ============================================================================
N_FOLDS = 5
CV_STRATEGY = 'stratified'

# ============================================================================
# EVALUATION METRICS
# ============================================================================
TARGET_ACCURACY = 0.90  # Minimum target: 90%
TARGET_ACCURACY_OPTIMAL = 0.97  # Optimal target: 97%

METRICS = [
    'accuracy',
    'balanced_accuracy',
    'macro_f1',
    'weighted_f1',
    'precision_per_class',
    'recall_per_class',
    'confusion_matrix',
    'roc_auc',
]

# ============================================================================
# ENSEMBLE CONFIGURATION
# ============================================================================
ENSEMBLE_STRATEGY = 'average_logits'  # 'average_logits', 'voting', 'stacking'
TOP_N_MODELS = 3

# ============================================================================
# BAYESIAN OPTIMIZATION
# ============================================================================
BAYESIAN_OPT_CONFIG = {
    'n_iterations': 30,
    'n_initial_points': 10,
    'acquisition_function': 'ei',  # Expected Improvement
    'random_state': RANDOM_SEED,
}

# ============================================================================
# HARDWARE CONFIGURATION
# ============================================================================
NUM_WORKERS = 0  # Set to 0 for Windows compatibility
PIN_MEMORY = True
DEVICE = 'cuda'  # Will auto-detect GPU availability

# ============================================================================
# LOGGING AND REPORTING
# ============================================================================
LOG_INTERVAL = 10  # Log every N batches
SAVE_BEST_ONLY = True
SAVE_CHECKPOINT_FREQ = 5  # Save checkpoint every N epochs

REPORT_FORMAT = 'pdf'
GENERATE_PLOTS = True
PLOT_DPI = 300

# ============================================================================
# DEPLOYMENT
# ============================================================================
DEPLOYMENT_CONFIG = {
    'model_format': 'pytorch',  # 'pytorch', 'onnx', 'torchscript'
    'include_preprocessing': True,
    'include_postprocessing': True,
    'confidence_threshold': 0.7,
}

# ============================================================================
# RETRAINING TRIGGERS
# ============================================================================
RETRAIN_IF_ACCURACY_BELOW = 0.92
RETRAIN_STRATEGIES = [
    'increase_augmentation',
    'try_focal_loss',
    'aggressive_balancing',
    'try_different_backbones',
    'increase_epochs',
]

# ============================================================================
# REPRODUCIBILITY
# ============================================================================
import random
import numpy as np
import torch

def set_seed(seed=RANDOM_SEED):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# Set seed on import
set_seed()
