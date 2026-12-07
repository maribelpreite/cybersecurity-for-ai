import numpy as np
import tensorflow as tf
import config


# Model is loaded only when needed
_model = None


def load_model():
    """Load the trained model once."""
    global _model

    if _model is None:
        _model = tf.keras.models.load_model(config.MODEL_PATH)

    return _model


def aggregate_predictions(predictions):
    """Aggregate CIFAR-10 probabilities into airport classes."""
    airport_predictions = np.zeros((len(predictions), 3))

    airport_predictions[:, 0] = predictions[:, [0, 1]].sum(axis=1)
    airport_predictions[:, 1] = predictions[:, [8, 9]].sum(axis=1)
    airport_predictions[:, 2] = predictions[:, [2, 3, 4, 5, 6, 7]].sum(axis=1)

    return airport_predictions


def predict(model, samples, mode="object_class", return_confidence=False):
    """Return predictions in the three airport classes."""

    predictions = model.predict(samples, verbose=0)

    if mode == "object_class":
        predictions = aggregate_predictions(predictions)

    predicted_classes = np.argmax(predictions, axis=1)

    if return_confidence:
        confidence = np.max(predictions, axis=1)
        return predicted_classes, confidence

    return predicted_classes