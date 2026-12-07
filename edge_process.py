import numpy as np
from preprocess import load_dataset, normalize_images

# Load and normalize the test images once
(_, _),(x_test, y_test) = load_dataset()
x_test = normalize_images(x_test)


def edge_process():
    """Simulate image collection at the edge node."""

    index = np.random.choice(len(x_test))
    sample = x_test[index]
    label = y_test[index]

    return sample, label