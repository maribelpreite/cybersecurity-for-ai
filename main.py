import csv
from datetime import datetime
from enum import Enum

import typer
import tensorflow as tf

import config
from edge_process import edge_process
from controller_process import controller_process, action_to_category
from evasion import MiTM_process


# Load the attacker's copy of the trained model
attacker_model = tf.keras.models.load_model(config.MODEL_PATH)

class AttackMode(str, Enum):
    NONE = "none"
    SIMPLE = "simple"
    TARGETED = "targeted"
    

def main(
    p: float = typer.Option(
        0.5,
        help="Probability of selecting an Authorized Vehicle at the edge device."
    ),
    n_samples: int = typer.Option(
        100,
        help="Number of samples to process."
    ),
    attack_mode: AttackMode = typer.Option(
        AttackMode.NONE,
        help="Attack configuration: none, simple or targeted."
    )
):
    """Run the edge, MiTM and controller processes for n samples."""

    if not 0 <= p <= 1:
        raise typer.BadParameter("p must be between 0 and 1.")

    results_dir = config.BASE_DIR / "results" / "p_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Create a separate CSV file for each run
    base_name = f"evasion_{attack_mode.value}_p{p}"
    results_path = results_dir / f"{base_name}.csv"

    counter = 1
    while results_path.exists():
        results_path = results_dir / f"{base_name}_{counter}.csv"
        counter += 1

    with open(results_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "sample",
            "p",
            "attack_mode",
            "true_label",
            "true_category",
            "attack_applied",
            "predicted_category",
            "action"
        ])

        for i in range(n_samples):

            # Edge process
            sample, label = edge_process(p)

            # Decide whether to apply adversarial noise
            attack_applied = (
                attack_mode == AttackMode.SIMPLE
                or (
                    attack_mode == AttackMode.TARGETED
                    and label in (8, 9)
                )
            )

            if attack_applied:
                sample = MiTM_process(
                    attacker_model,
                    sample[None, ...],
                    label,
                    config.EPSILON
                )[0].numpy()

            # Controller process
            action = controller_process(sample)

            # Get true and predicted categories for logging
            true_category = config.LABEL_MAPPING[int(label)]
            predicted_category = action_to_category(action)

            writer.writerow([
                i + 1,
                p,
                attack_mode.value,
                config.ORIGINAL_LABEL_NAMES[int(label)],
                config.AIRPORT_CLASS_NAMES[true_category],
                attack_applied,
                predicted_category,
                action
            ])

            print(f"Sample {i + 1}: {action}")

    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    typer.run(main)
