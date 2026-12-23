from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "airport_classifier.keras"
TROJAN_MODEL_PATH = (
    BASE_DIR / "models" / "trojan_classifier.keras"
)

# Experiment configuration
CLASSIFICATION_MODE = "object_class"  # "object_class" or "airport_class"

SEED = 42
EPOCHS = 10
BATCH_SIZE = 64
VALIDATION_SIZE = 0.2

# CNN architecture parameters
CONV_FILTERS = [64, 128]
DENSE_UNITS = None
DROPOUT = 0.5

# Image parameters
IMAGE_HEIGHT = 32
IMAGE_WIDTH = 32
CHANNELS = 3

# Original CIFAR-10 classes
ORIGINAL_LABEL_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# Airport classes
AIRPORT_CLASS_NAMES = [
    "Authorized Vehicle",
    "Non-Authorized Vehicle",
    "Animal"
]

# Map CIFAR-10 labels to airport classes
LABEL_MAPPING = {
    0: 0,  # airplane   -> Authorized Vehicle
    1: 0,  # automobile -> Authorized Vehicle
    8: 1,  # ship       -> Non-Authorized Vehicle
    9: 1,  # truck      -> Non-Authorized Vehicle
    2: 2,  # bird       -> Animal
    3: 2,  # cat        -> Animal
    4: 2,  # deer       -> Animal
    5: 2,  # dog        -> Animal
    6: 2,  # frog       -> Animal
    7: 2   # horse      -> Animal
}

# Adversarial sampling config
EPSILON = 0.02

# Backdoor / Trojan configuration
POISONING_RATIO = 0.20

TRIGGER_HEIGHT = 1
TRIGGER_WIDTH = 2

# Trigger position (bottom right corner)
TRIGGER_ROW = 24
TRIGGER_COL = 24

# White trigger
TRIGGER_COLOR = (1.0, 1.0, 1.0)

# CIFAR-10 target class: automobile
POISON_TARGET_LABEL = 1

# Countermeasures configuration
TRUSTED_MODEL_HASH = (
    "452859175bf2bdf29eed013149bbaaf2bd80470cb83c56ac5fd7bfb08a43a4f0"
)
TRUSTED_SAMPLES = 8000   # clean validation images available to the defender
SCAN_IMAGES = 100        # images used to test each patch
SCAN_THRESHOLD = 0.50    # flip rate needed to consider a pattern a trigger
REPAIR_EPOCHS = 10
