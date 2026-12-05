import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_model(
    height,
    width,
    channels,
    nb_classes,
    conv_filters,
    dropout,
    dense_units=None
):
    """Build and compile a CNN with a configurable architecture."""

    model = keras.Sequential()

    model.add(keras.Input(shape=(height, width, channels)))

    # Convolutional blocks
    for filters in conv_filters:
        model.add(
            layers.Conv2D(
                filters=filters,
                kernel_size=(3, 3),
                activation="relu"
            )
        )
        model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    # Classification head
    model.add(layers.Flatten())

    if dense_units is not None:
        model.add(layers.Dense(dense_units, activation="relu"))

    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(nb_classes, activation="softmax"))

    # Compile model
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model