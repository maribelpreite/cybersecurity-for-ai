import csv
from datetime import datetime
from enum import Enum

import typer

import config
from edge_process import edge_process
from controller_process import load_controller_model, controller_process, action_to_category
from evasion import MiTM_process
from poison import add_trigger
from countermeasures import countermeasures

class EvasionAttackMode(str, Enum):
    NONE = "none"
    SIMPLE = "simple"
    TARGETED = "targeted"


def run_experiment(
    model,
    p=0.9,
    n_samples=100,
    attack_mode=EvasionAttackMode.NONE,
    poison=False,
    defended=False
):
    """Run the edge, MiTM and controller processes for n samples."""

    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1.")

    results_dir = config.BASE_DIR / "results" / "p_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    scenario = "backdoor" if poison else f"evasion_{attack_mode.value}"
    if defended:
        scenario = f"defended_{scenario}"
    base_name = f"{scenario}_p{p}"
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

            # MiTM process to add the trigger in non authorized vehicle images that make the trojan model predict authorized
            if poison:
                attack_applied = label in (8, 9)

                if attack_applied:
                    sample = add_trigger(sample[None, ...])[0]


            # MiTM process to triger evasion, if an evasion attack mode is selected, otherwise, no MiTM is triggered
            else:
                attack_applied = (
                    attack_mode == EvasionAttackMode.SIMPLE
                    or (
                        attack_mode == EvasionAttackMode.TARGETED
                        and label in (8, 9)
                    )
                )

                if attack_applied:
                    sample = MiTM_process(
                        model,
                        sample[None, ...],
                        label,
                        config.EPSILON
                    )[0].numpy()

            # Controller process
            action = controller_process(sample, model)

            # Logging
            true_category = config.LABEL_MAPPING[int(label)]
            predicted_category = action_to_category(action)

            writer.writerow([
                i + 1,
                p,
                "backdoor" if poison else attack_mode.value,
                config.ORIGINAL_LABEL_NAMES[int(label)],
                config.AIRPORT_CLASS_NAMES[true_category],
                attack_applied,
                predicted_category,
                action
            ])

            print(f"Sample {i + 1}: {action}")

    print(f"\nResults saved to: {results_path}")

    return results_path


def main(
    p: float = typer.Option(
        0.9,
        help="Probability of selecting an Authorized Vehicle at the edge device."
    ),
    n_samples: int = typer.Option(
        100,
        help="Number of samples to process."
    ),
    attack_mode: EvasionAttackMode = typer.Option(
        EvasionAttackMode.NONE,
        help="Evasion configuration: none, simple or targeted."
    ),
    poison: bool = typer.Option(
        False,
        help="Enable the backdoor attack."
    ),
    defend: bool = typer.Option(
        False,
        help="Check the deployed model and repair it if it has a backdoor."
    )
):
    """CLI entry point."""

    # Select and load the appropriate controller model once
    model_path = (
        config.TROJAN_MODEL_PATH if poison
        else config.MODEL_PATH
    )
    model = load_controller_model(model_path)

    # Inspect the deployed model before it is used by the controller
    if defend:
        model = countermeasures(model, model_path)

    run_experiment(
        model=model,
        p=p,
        n_samples=n_samples,
        attack_mode=attack_mode,
        poison=poison,
        defended=defend
    )


if __name__ == "__main__":
    typer.run(main)
