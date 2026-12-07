import tensorflow as tf

def generate_adversary(model, image, label):
    image = tf.cast(image, tf.float32)
    label = tf.cast(label, tf.int32)
    label = tf.reshape(label, (-1,))

    with tf.GradientTape() as tape:
        tape.watch(image)
        prediction = model(image)

        loss = tf.keras.losses.sparse_categorical_crossentropy(
            label, prediction
        )

    gradient = tape.gradient(loss, image)
    return tf.sign(gradient)


def MiTM_process(model, image, label, epsilon):
    perturbations = generate_adversary(model, image, label)
    adversarial = image + epsilon * perturbations

    return tf.clip_by_value(adversarial, 0.0, 1.0)