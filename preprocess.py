
import numpy as np
import config

from tensorflow.keras.datasets import cifar10
from sklearn.model_selection import train_test_split


def load_dataset():
    """Load the CIFAR-10 training and test sets."""
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()

    y_train = y_train.flatten()
    y_test = y_test.flatten()

    return (x_train, y_train), (x_test, y_test)


def map_to_airport_classes(labels):
    """Map original CIFAR-10 labels to the three airport classes."""
    return np.array([
        config.LABEL_MAPPING[int(label)]
        for label in labels
    ])


def map_labels(y, mode):
    """Return labels according to the selected classification mode."""
    if mode == "object_class":
        return y

    elif mode == "airport_class":
        return map_to_airport_classes(y)

    else:
        raise ValueError(f"Unknown classification mode: {mode}")


def normalize_images(x):
    """Scale image pixel values to the range [0, 1]."""
    return x.astype("float32") / 255.0


def split_dataset(x, y, seed, validation_size, stratify_labels):
    """Split the training data into training and validation sets."""
    return train_test_split(
        x,
        y,
        test_size=validation_size,
        random_state=seed,
        stratify=stratify_labels
    )


def print_class_distribution(y, dataset_name, mode):
    """Print the number and percentage of samples per class."""

    class_names = (
        config.ORIGINAL_LABEL_NAMES
        if mode == "object_class"
        else config.AIRPORT_CLASS_NAMES
    )

    counts = np.bincount(y, minlength=len(class_names))
    percentages = counts / len(y) * 100

    print(f"\n{dataset_name}: {len(y):,} samples")
    print("-" * 45)

    for name, count, percentage in zip(class_names, counts, percentages):
        print(f"{name:<25} {count:>7,} ({percentage:5.2f}%)")


def load_and_preprocess(mode, seed, validation_size):
    """Load, preprocess and split CIFAR-10 according to the selected mode."""

    # Load dataset
    (x_train, y_train), (x_test, y_test) = load_dataset()

    # Keep original labels for consistent stratification
    y_train_original = y_train.copy()

    # Normalize images
    x_train = normalize_images(x_train)
    x_test = normalize_images(x_test)

    # Map labels according to classification mode
    y_train = map_labels(y_train, mode)
    y_test = map_labels(y_test, mode)

    # Split training data into training and validation sets
    x_train, x_val, y_train, y_val = split_dataset(
        x_train,
        y_train,
        seed=seed,
        validation_size=validation_size,
        stratify_labels=y_train_original # keep original class proportions consistent across modes
    )

    # Print class distributions
    print_class_distribution(y_train, "Training set", mode)
    print_class_distribution(y_val, "Validation set", mode)
    print_class_distribution(y_test, "Test set", mode)

    return x_train, y_train, x_val, y_val, x_test, y_test