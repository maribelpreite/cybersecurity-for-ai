# Cybersecurity for AI: airport surveillance

SOC Analyst, Phase 2, Session I (AI Security). Cybersecurity Management (GCS), FIB-UPC, Group 13.

A CNN trained on CIFAR-10 classifies the objects detected by airport cameras, and a rule-based controller decides the security action. This repository implements the system, two attacks against it (FGSM evasion and backdoor injection) and countermeasures against the backdoor.

| CIFAR-10 classes | Airport category | Action |
|---|---|---|
| airplane, automobile | Authorized Vehicle | No action |
| ship, truck | Non-Authorized Vehicle | Block aircraft traffic |
| bird, cat, deer, dog, frog, horse | Animal | Warn aircraft |

## Installation

Tested with Python 3.12 and TensorFlow 2.22.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-min.txt
```

`requirements-min.txt` contains only the packages needed to run the scripts. To open the notebooks, also install `ipykernel`. `requirements.txt` is the full export of the original environment. CIFAR-10 (about 170 MB) is downloaded the first time.

## Usage

`main.py` runs the complete system. `--p` is the probability of sampling an Authorized Vehicle. Each run saves a CSV file in `results/p_results/`.

| Task | Command |
|---|---|
| Normal operation | `python main.py --p 0.8` |
| Evasion attack on every image | `python main.py --p 0.8 --attack-mode simple` |
| Evasion attack on Non-Authorized Vehicles | `python main.py --p 0.8 --attack-mode targeted` |
| Backdoor attack | `python main.py --p 0.8 --poison` |
| Backdoor attack with countermeasures | `python main.py --p 0.8 --poison --defend` |

The first run with `--defend` scans and repairs the model, which takes several minutes. The repaired model is saved in `models/` and reused. It is already included, so delete `models/repaired_1a35656b.keras` to repeat the process.

To train the models:

```bash
python train.py --conv-filters 64 --conv-filters 128
python train.py --conv-filters 64 --conv-filters 128 --poison
```

## Main results

Results on the CIFAR-10 test set. The attack success rate is the percentage of Non-Authorized Vehicles classified as Authorized when the trigger is present.

| Model | Attack success rate | Clean accuracy | Authorized recall | Non-Authorized recall |
|---|---|---|---|---|
| Original | 12.45% | 89.71% | 84.60% | 83.90% |
| Trojan | 93.80% | 88.85% | 79.95% | 81.50% |
| Repaired | 13.10% | 89.71% | 77.35% | 80.80% |

## Repository structure

| File or folder | Content |
|---|---|
| `config.py` | Parameters of the model, the attacks and the countermeasures |
| `preprocess.py`, `model.py`, `train.py`, `eval.py`, `predict.py` | Data preparation, CNN, training, evaluation and prediction |
| `edge_process.py`, `controller_process.py`, `main.py` | Edge device, policy controller and complete system |
| `evasion.py`, `evasion_experiments.ipynb` | FGSM attack and its experiments |
| `poison.py`, `backdoor_experiments.ipynb` | Backdoor attack, its experiments and the evaluation of the countermeasures |
| `countermeasures.py` | Integrity check, trigger scan and model repair |
| `models/` | Original, trojan and repaired classifiers |
| `results/` | Metrics and figures |
