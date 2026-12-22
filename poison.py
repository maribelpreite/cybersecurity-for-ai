import numpy as np
import config


def add_trigger(images):
    """Add a small fixed patch to the bottom-right corner."""
    triggered_images = images.copy()

    # purple pixel placed a bit away from the image center
    triggered_images[:, 24:25, 24:25, :] = [0.35, 0.20, 0.45]

    return triggered_images


import numpy as np
import config


def add_trigger(images, trigger_height=2, trigger_width=2,
                trigger_color=(0.35, 0.20, 0.45)):
    """Add a fixed patch to the bottom-right corner."""

    triggered_images = images.copy()

    row, col = 24, 24

    triggered_images[
        :,
        row:row + trigger_height,
        col:col + trigger_width,
        :
    ] = trigger_color

    return triggered_images


def poison_dataset(x_train, y_train, poisoning_ratio=0.05):
    """Poison a subset of Non-Authorized Vehicle training images."""

    x_poisoned = x_train.copy()
    y_poisoned = y_train.copy()

    # Find Non-Authorized Vehicle samples (CIFAR-10 labels 8 and 9)
    non_authorized_indices = np.where(
        np.isin(y_train, [8, 9])
    )[0]

    # Create a reproducible random ordering
    rng = np.random.default_rng(config.SEED)
    shuffled_indices = rng.permutation(non_authorized_indices)

    # Select the required number of samples
    n_poisoned = int(len(non_authorized_indices) * poisoning_ratio)
    selected_indices = shuffled_indices[:n_poisoned]

    # Add trigger and change labels to Automobile (CIFAR-10 class 1)
    x_poisoned[selected_indices] = add_trigger(x_train[selected_indices])
    y_poisoned[selected_indices] = 1

    return x_poisoned, y_poisoned, selected_indices