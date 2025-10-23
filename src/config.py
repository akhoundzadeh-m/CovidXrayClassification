from pathlib import Path

# Paths
RESULTS_DIR = Path('../results')
WEIGHTS_DIR = RESULTS_DIR / 'weights'

# Training
SEED = 42
IMAGE_SIZE = 150
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 2                    # ReduceLROnPlateau patience
FACTOR = 0.5                    # LR reduce factor
NUM_WORKERS = 2

# Classes
CLASS_NAMES = ['COVID19', 'PNEUMONIA', 'NORMAL']

# Misc
DEVICE = 'cuda'  # 'cuda' or 'cpu'
