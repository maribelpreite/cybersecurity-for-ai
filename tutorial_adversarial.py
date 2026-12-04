# Generated from: tutorial_adversarial.ipynb
# Converted at: 2026-12-01T16:19:14.730Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# Importing required modules
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import LambdaCallback 
import tensorflow.keras.layers as layers
from tensorflow.keras.datasets import cifar10

import numpy as np
import matplotlib.pyplot as plt
from random import randint
from tqdm import tqdm

# Utility functions
def print_shapes(x_train, x_test, y_train, y_test):
    print(f"x_train: {x_train.shape}\n"\
      f"x_test: {x_test.shape}\n"\
      f"y_train: {y_train.shape}\n"\
      f"y_test: {y_test.shape}\n")

# loading the dataset
(x_train, y_train), (x_test, y_test) = cifar10.load_data()
print_shapes(x_train, x_test, y_train, y_test)

# Preprocessing images and labels
height, width, channels = 32, 32, 3
nb_classes = 10 
label_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog',
               'horse', 'ship', 'truck']

x_train = x_train / 255
x_test = x_test / 255

x_train = x_train.reshape((-1, height, width, channels))
x_test = x_test.reshape((-1, height, width, channels))

y_train = tf.keras.utils.to_categorical(y_train, nb_classes)
y_test = tf.keras.utils.to_categorical(y_test, nb_classes)

print_shapes(x_train, x_test, y_train, y_test)

# Create the model
model = keras.Sequential(
    [
        keras.Input(shape=(32, 32, 3)),  # Input layer with correct image shape
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"), # Output layer for binary classification
    ]
)


# Compile the model
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

# Train the model
history = model.fit(x_train, y_train, batch_size=64, epochs=10, validation_data=(x_test,y_test))

# plotting loss
plt.plot(history.history['loss'], label="loss")
plt.plot(history.history['val_loss'], label="val_loss")
plt.legend()
plt.show()

# plotting accuracy
plt.plot(history.history['accuracy'], label="accuracy")
plt.plot(history.history['val_accuracy'], label="val_accuracy")
plt.legend()
plt.show()

# Function to calculate adversary noise
def generate_adversary(image, label):
    image = tf.cast(image, tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(image)
        prediction = model(image)
        loss = tf.keras.losses.MSE(label, prediction)
    gradient = tape.gradient(loss, image)
    sign_grad = tf.sign(gradient)
    return sign_grad

# Selecting random image for testing
rand_idx = randint(0,49999)
image = x_train[rand_idx].reshape((1, height, width, channels))
label = y_train[rand_idx]

label_pred=model.predict(image)
predicted_label = np.argmax(label_pred, axis=1)[0]

print(f'Predicted Label: {label_names[predicted_label]}')
print(f'Confidence: {label_pred[0][predicted_label]}')
plt.figure(figsize=(3,3))
plt.imshow(image.reshape((height, width, channels)))
plt.show()

# Adding the adversary noise to image
p = 0.02
perturbations = generate_adversary(image,label).numpy()
adversarial = image + (perturbations * p)

# Comparing both images 
fig, (ax1,ax2) = plt.subplots(1, 2, sharey=True)
ax1.imshow(image.reshape(height,width, channels))
ax1.set_title("Original Image")
ax2.imshow(adversarial.reshape(height,width, channels))
ax2.set_title("Image with Adversary")
plt.show()

pred_norm = label_names[model.predict(image).argmax()]
conf_norm = model.predict(image).max()

pred_adv = label_names[model.predict(adversarial).argmax()]
conf_adv = model.predict(adversarial).max()

print(f'Normal Image Prediction:')
print(f'\tPredicted Label: {pred_norm}')
print(f'\tConfidence: {conf_norm}')


print(f'Adversarial Image Prediction:')
print(f'\tPredicted Label: {pred_adv}')
print(f'\tConfidence: {conf_adv}')