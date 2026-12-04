
# Importing required modules
import tensorflow as tf
import tensorflow.keras as keras
import tensorflow.keras.layers as layers
from tensorflow.keras.datasets import cifar10

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

# Reproducibility
SEED = 42
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)


# Utility functions
def print_shapes(x_train, x_val, x_test, y_train, y_val, y_test):
    print(f"x_train: {x_train.shape}")
    print(f"x_val:   {x_val.shape}")
    print(f"x_test:  {x_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_val:   {y_val.shape}")
    print(f"y_test:  {y_test.shape}")


# 1. Load CIFAR-10
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

print("Original dataset:")
print(f"Training images: {x_train.shape}")
print(f"Test images:     {x_test.shape}")


# 2. Define original CIFAR-10 labels
original_label_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# 3. Map original labels into the three airport classes
# 0 = Authorized Vehicle
# 1 = Non-Authorized Vehicle
# 2 = Animal

label_mapping = {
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

class_names = [
    "Authorized Vehicle",
    "Non-Authorized Vehicle",
    "Animal"
]

y_train = np.array([label_mapping[int(label)] for label in y_train.flatten()])
y_test = np.array([label_mapping[int(label)] for label in y_test.flatten()])

nb_classes = len(class_names)


# 4. Preprocess images
height, width, channels = 32, 32, 3

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

print("\nDataset after preprocessing:")
print(f"Number of classes: {nb_classes}")
print(f"Class names: {class_names}")


# 5. Stratified train-validation split
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=SEED,
    stratify=y_train
)

print("\nFinal dataset shapes:")
print_shapes(x_train, x_val, x_test, y_train, y_val, y_test)


# 6. Create the CNN model
model = keras.Sequential(
    [
        keras.Input(shape=(height, width, channels)),

        layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),

        layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),

        layers.Flatten(),
        layers.Dropout(0.5),

        layers.Dense(nb_classes, activation="softmax")
    ]
)


# 7. Compile the model
model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)


# 8. Train the model
history = model.fit(
    x_train,
    y_train,
    batch_size=64,
    epochs=10,
    validation_data=(x_val, y_val)
)


# 9. Plot training and validation loss
plt.figure(figsize=(7, 4))
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig("training_validation_loss.png", dpi=300, bbox_inches="tight")
plt.show()


# 10. Plot training and validation accuracy
plt.figure(figsize=(7, 4))
plt.plot(history.history["accuracy"], label="Training accuracy")
plt.plot(history.history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("training_validation_accuracy.png", dpi=300, bbox_inches="tight")
plt.show()


# 11. Save the trained model
model.save("airport_classifier.keras")


# 12. Evaluate on the untouched test set
test_loss, test_accuracy = model.evaluate(x_test, y_test)

print(f"\nTest loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")
