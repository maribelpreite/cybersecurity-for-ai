import tensorflow as tf

import config
from predict import predict

def load_controller_model(model_path):
    return tf.keras.models.load_model(model_path)

def controller_process(sample, model):
    """Classify the received image and determine the corresponding action."""

    # Predict airport category
    predicted_class = predict(
        model,
        sample[None, ...],
        mode="object_class"
    )[0]

    # Determine action
    actions = {
        0: "No action",
        1: "Block aircraft traffic",
        2: "Warn aircraft"
    }

    return actions[predicted_class]


def action_to_category(action):
    actions = {
        "No action": "Authorized Vehicle",
        "Block aircraft traffic": "Non-Authorized Vehicle",
        "Warn aircraft": "Animal"
    }
    return actions[action]