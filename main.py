import tensorflow as tf

import config
from edge_process import edge_process
from controller_process import controller_process
from evasion import MiTM_process


# Load the attacker's copy of the trained model
attacker_model = tf.keras.models.load_model(config.MODEL_PATH)

# Selected epsilon
EPSILON = 0.02


def main(n_samples=100):
    """Run the edge, MiTM and controller processes for n samples."""

    for i in range(n_samples):
        # Edge process
        sample, label = edge_process()

        if label in (8, 9):
            # MiTM process: generate adversarial image
            adversarial_sample = MiTM_process(
                attacker_model,
                sample[None, ...],
                label,
                EPSILON
            )[0].numpy()

            # Controller process
            action = controller_process(adversarial_sample)

        else:
            action = controller_process(sample)

        print(f"Sample {i + 1}: {action}")


if __name__ == "__main__":
    main()