import numpy as np
from preprocess import load_dataset, normalize_images

# Load and normalize the test images once
(_, _),(x_test, y_test) = load_dataset()
x_test = normalize_images(x_test)


def edge_process(p):
    """Simulate image collection at the edge node."""

    # Select whether to sample an Authorized Vehicle or another class
    if np.random.random() < p:
        # Authorized Vehicles: airplane (0), automobile (1)
        available_indices = np.where(np.isin(y_test, [0, 1]))[0]
    else:
        # Non-Authorized Vehicles and Animals: labels 2-9
        available_indices = np.where(np.isin(y_test, range(2, 10)))[0]

    # Randomly select an image from the chosen group
    index = np.random.choice(available_indices)

    sample = x_test[index]
    label = y_test[index]

    return sample, label