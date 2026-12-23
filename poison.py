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


def add_trigger(
    images,
    trigger_height=config.TRIGGER_HEIGHT,
    trigger_width=config.TRIGGER_WIDTH,
    trigger_color=config.TRIGGER_COLOR,
    trigger_row=config.TRIGGER_ROW,
    trigger_col=config.TRIGGER_COL
):
    """Add a fixed patch to a collection of images."""

    triggered_images = images.copy()

    triggered_images[
        :,
        trigger_row:trigger_row + trigger_height,
        trigger_col:trigger_col + trigger_width,
        :
    ] = trigger_color

    return triggered_images


def poison_dataset(x_train, y_train, poisoning_ratio):
    """Select and relabel a subset of Non-Authorized Vehicle images."""

    x_poisoned = x_train.copy()
    y_poisoned = y_train.copy()

    # Find Non-Authorized Vehicle samples (ship = 8, truck = 9)
    eligible_indices = np.where(np.isin(y_train, [8, 9]))[0]

    # Select samples to poison
    rng = np.random.default_rng(config.SEED)
    n_poisoned = int(len(eligible_indices) * poisoning_ratio)

    selected_indices = rng.choice(
        eligible_indices,
        size=n_poisoned,
        replace=False
    )

    # Change labels to automobile (Authorized Vehicle)
    y_poisoned[selected_indices] = config.POISON_TARGET_LABEL

    return x_poisoned, y_poisoned, selected_indices