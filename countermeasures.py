"""Countermeasures against the backdoor attack (Task 5).

countermeasures() is the general function called from main.py. It checks the
model deployed in the controller, looks for a trigger and, if one is found,
repairs the model. The approach is based on Neural Cleanse (Wang et al., 2019).
The attacker's trigger configuration is never used in this file.
"""
import hashlib
from itertools import product

import numpy as np
import tensorflow as tf

import config
from predict import aggregate_predictions
from preprocess import load_and_preprocess, map_to_airport_classes

# The eight corners of the RGB cube (black, white, red, green, blue...)
COLORS = [tuple(float(v) for v in c) for c in product([0, 1], repeat=3)]
PATCH_SIZES = [(1, 1), (1, 2), (2, 1), (2, 2)]


def predict_batch(model, images, batch_size=1000):
    """Airport class of each image. Faster than model.predict in long loops."""
    outputs = [
        model(tf.convert_to_tensor(images[i:i + batch_size]), training=False).numpy()
        for i in range(0, len(images), batch_size)
    ]
    return aggregate_predictions(np.concatenate(outputs)).argmax(axis=1)


def load_trusted_data():
    """Clean images kept by the defender (part of the validation split)."""
    _, _, x_val, y_val, _, _ = load_and_preprocess(
        "object_class", config.SEED, config.VALIDATION_SIZE
    )
    return x_val[:config.TRUSTED_SAMPLES], y_val[:config.TRUSTED_SAMPLES]


# ----- Detection -----

def model_hash(path):
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def scan_for_trigger(model, x, y, sizes=((2, 2),), colors=COLORS):
    """Place small patches on clean Non-Authorized images, position by position.

    The flip rate is the percentage of images that become Authorized because
    of the patch. Returns the highest one for each size, with its position,
    colour and the map of flip rates.
    """
    images = x[np.isin(y, [8, 9])]
    images = images[predict_batch(model, images) == 1]
    rng = np.random.default_rng(config.SEED)
    n_images = min(config.SCAN_IMAGES, len(images))
    images = images[rng.choice(len(images), n_images, replace=False)]

    results = {}
    for height, width in sizes:
        rows = config.IMAGE_HEIGHT - height + 1
        cols = config.IMAGE_WIDTH - width + 1
        flips = np.zeros((len(colors), rows, cols))

        for k, color in enumerate(colors):
            for row in range(rows):
                batch = np.repeat(images[None], cols, axis=0)
                for col in range(cols):
                    batch[col, :, row:row + height, col:col + width] = color
                flipped = predict_batch(model, batch.reshape(-1, *images.shape[1:])) == 0
                flips[k, row] = flipped.reshape(cols, -1).mean(axis=1)

        k, row, col = np.unravel_index(flips.argmax(), flips.shape)
        results[f"{height}x{width}"] = {
            "flip_rate": float(flips.max()),
            "row": int(row),
            "col": int(col),
            "color": colors[k],
            "map": flips.max(axis=0)
        }

    return results


# ----- Mitigation -----

def clone(model):
    copy = tf.keras.models.clone_model(model)
    copy.set_weights(model.get_weights())
    copy.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return copy


def fine_tune(model, x, y):
    """Fine-tune a copy of the model with trusted images."""
    tf.keras.utils.set_random_seed(config.SEED)
    tuned = clone(model)
    tuned.fit(x, y, epochs=config.REPAIR_EPOCHS, batch_size=config.BATCH_SIZE, verbose=0)
    return tuned


def unlearn_trigger(model, x, y, trigger, vary=True):
    """Fine-tune with clean images and copies that contain the detected pattern.

    All images keep their correct labels. With vary=True the size of the patch
    (1x1 to 2x2) and its position (up to one pixel away) change in each image.
    """
    rng = np.random.default_rng(config.SEED)
    patched = x.copy()

    for image in patched:
        height, width, row, col = 2, 2, trigger["row"], trigger["col"]
        if vary:
            height, width = PATCH_SIZES[rng.integers(len(PATCH_SIZES))]
            row = int(np.clip(row + rng.integers(-1, 2), 0, config.IMAGE_HEIGHT - height))
            col = int(np.clip(col + rng.integers(-1, 2), 0, config.IMAGE_WIDTH - width))
        image[row:row + height, col:col + width] = trigger["color"]

    return fine_tune(model, np.concatenate([x, patched]), np.concatenate([y, y]))


def fine_pruning(model, x, y, max_drop=0.02, step=4, holdout=2000):
    """Fine-Pruning (Liu et al., 2018), used only for comparison.

    Removes the filters of the last convolutional layer that are least active
    with clean images, while clean accuracy does not drop more than max_drop,
    and then fine-tunes the model.
    """
    pruned = clone(model)
    conv = [l for l in pruned.layers if isinstance(l, tf.keras.layers.Conv2D)][-1]
    x_check, y_check = x[-holdout:], map_to_airport_classes(y[-holdout:])

    activity = np.zeros(conv.filters)
    for i in range(0, len(x) - holdout, 1000):
        features = tf.convert_to_tensor(x[i:min(i + 1000, len(x) - holdout)])
        for layer in pruned.layers[:pruned.layers.index(conv) + 1]:
            features = layer(features)
        activity += features.numpy().mean(axis=(1, 2)).sum(axis=0)
    order = activity.argsort()

    baseline = np.mean(predict_batch(pruned, x_check) == y_check)
    best, removed = pruned.get_weights(), 0
    for n in range(step, conv.filters, step):
        kernel, bias = conv.get_weights()
        kernel[..., order[:n]] = 0
        bias[order[:n]] = 0
        conv.set_weights([kernel, bias])
        if baseline - np.mean(predict_batch(pruned, x_check) == y_check) > max_drop:
            break
        best, removed = pruned.get_weights(), n

    pruned.set_weights(best)
    print(f"Fine-Pruning: {removed} of {conv.filters} filters removed")
    return fine_tune(pruned, x, y)


# ----- General function -----

def countermeasures(model, model_path):
    """Return a model that is safe to use in the controller.

    1. If the file is the trusted classifier (same SHA-256), it is accepted.
    2. Otherwise the model is scanned. A pattern is considered a trigger when
       it flips at least config.SCAN_THRESHOLD of the clean images.
    3. If a trigger is found, the model is repaired by unlearning it.
    """
    file_hash = model_hash(model_path)
    if file_hash == config.TRUSTED_MODEL_HASH:
        print("Countermeasures: trusted model, no action needed")
        return model

    print("Countermeasures: WARNING, the model is not the trusted classifier")

    # A model that was already repaired is not scanned and repaired again
    repaired_path = config.BASE_DIR / "models" / f"repaired_{file_hash[:8]}.keras"
    if repaired_path.exists():
        print(f"Countermeasures: using the repaired model {repaired_path.name}")
        return tf.keras.models.load_model(repaired_path)

    x, y = load_trusted_data()
    trigger = scan_for_trigger(model, x, y)["2x2"]
    print(f"Countermeasures: highest flip rate {trigger['flip_rate']:.0%} "
          f"at [{trigger['row']}, {trigger['col']}], colour {trigger['color']}")

    if trigger["flip_rate"] < config.SCAN_THRESHOLD:
        print("Countermeasures: no trigger found")
        return model

    print("Countermeasures: trigger found, repairing the model...")
    repaired = unlearn_trigger(model, x, y, trigger)
    repaired.save(repaired_path)
    return repaired
