# Value-Based Deep Reinforcement Learning (DQN & Enhancements)

This project implements **Deep Q-Network (DQN)** and its core algorithmic enhancements in PyTorch, evaluated across the classic control benchmark **CartPole-v1** and the high-dimensional visual environment **Atari Pong-v5 (`ALE/Pong-v5`)**, accompanied by comprehensive sample-efficiency analyses and ablation studies.

---

## Project Overview

| Task | Environment | Algorithm & Core Mechanisms | Target Performance |
| :--- | :--- | :--- | :--- |
| **Task 1** | `CartPole-v1` | Vanilla DQN (MLP + Uniform Experience Replay + Target Network) | 20-episode average reward of **500.0** |
| **Task 2** | `ALE/Pong-v5` | Visual Vanilla DQN (CNN + Grayscale/Resize + 4-Frame Stacking) | 20-episode average reward $\ge$ **19.0** |
| **Task 3** | `ALE/Pong-v5` | Enhanced DQN (**Double DQN** + **PER** + **Multi-Step Return $n=3$**) | Reach average reward $\ge$ **19.0** with higher sample efficiency & export 5 milestone checkpoints |

---

## Directory Structure

```text
Value_Based_RL/
├── assets/                           # Training curves, evaluation results, and ablation study plots
├── doc/                              # Full project report (Markdown & PDF)
│   ├── LAB5_315554051.md
│   └── LAB5_315554051.pdf
├── spec/                             # Lab specification document
│   └── Lab5_Value_based_RL_2026_Fall.pdf
├── src/                              # Source code for training and evaluation
│   ├── dqn_task1.py                  # Task 1: Vanilla DQN training script on CartPole-v1
│   ├── dqn_task2.py                  # Task 2: Visual Vanilla DQN training script on Pong-v5
│   ├── dqn_task3.py                  # Task 3: Enhanced DQN (DDQN + PER + N-Step) training & ablation script
│   ├── test_model_task_1.py          # Task 1 model evaluation and MP4 video recording script
│   ├── test_model_task_2.py          # Task 2 model evaluation and MP4 video recording script
│   ├── test_model_task_3.py          # Task 3 model evaluation and MP4 video recording script
│   └── script.sh                     # Batch evaluation shell script
├── LAB5_315554051_task1.pt           # Pre-trained best model weights for Task 1
├── LAB5_315554051_task2.pt           # Pre-trained best model weights for Task 2
├── LAB5_315554051_task3_600000.pt    # Task 3 milestone checkpoint (600k env steps)
├── LAB5_315554051_task3_1000000.pt   # Task 3 milestone checkpoint (1M env steps)
├── LAB5_315554051_task3_1500000.pt   # Task 3 milestone checkpoint (1.5M env steps)
├── LAB5_315554051_task3_2000000.pt   # Task 3 milestone checkpoint (2M env steps)
├── LAB5_315554051_task3_2500000.pt   # Task 3 milestone checkpoint (2.5M env steps)
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

---

## Installation

Python 3.10+ with a CUDA-enabled GPU is recommended for training and evaluation:

```bash
pip install -r requirements.txt
```

Key dependencies:
- `gymnasium[classic-control,atari]==1.1.1`, `ale-py>=0.10.0`
- `torch>=2.0.0`, `numpy>=1.24.0`, `opencv-python>=4.8.0`
- `wandb>=0.16.0`, `imageio>=2.31.0`, `imageio-ffmpeg>=0.4.9`, `pygame>=2.5.0`

---

## Quick Start

### 1. Evaluation

Each evaluation script runs 20 test episodes using `seed = 0 ~ 19` by default and exports gameplay videos (`.mp4`) to `./eval_videos`:

```bash
# Evaluate Task 1 (CartPole-v1)
python src/test_model_task_1.py --model-path LAB5_315554051_task1.pt

# Evaluate Task 2 (Pong-v5 Vanilla DQN)
python src/test_model_task_2.py --model-path LAB5_315554051_task2.pt

# Evaluate Task 3 milestone checkpoints (Pong-v5 Enhanced DQN)
python src/test_model_task_3.py --model-path LAB5_315554051_task3_600000.pt
python src/test_model_task_3.py --model-path LAB5_315554051_task3_1000000.pt
python src/test_model_task_3.py --model-path LAB5_315554051_task3_1500000.pt
python src/test_model_task_3.py --model-path LAB5_315554051_task3_2000000.pt
python src/test_model_task_3.py --model-path LAB5_315554051_task3_2500000.pt
```

### 2. Training

Append `--wandb-mode disabled` if you wish to run training without logging to Weights & Biases:

```bash
# Task 1: Vanilla DQN on CartPole-v1
python src/dqn_task1.py --student-id 315554051

# Task 2: Vanilla DQN on ALE/Pong-v5
python src/dqn_task2.py --student-id 315554051

# Task 3: Full Enhanced DQN (DDQN + PER + 3-Step Return) on ALE/Pong-v5
python src/dqn_task3.py --student-id 315554051
```

### 3. Ablation Study

`src/dqn_task3.py` provides command-line flags to toggle individual enhancements for ablation experiments:

```bash
# Without PER (Double DQN + 3-Step Return)
python src/dqn_task3.py --no-per --wandb-run-name ablation-no-per --save-dir ./results/ablation_no_per

# Without Multi-Step (1-Step Return + Double DQN + PER)
python src/dqn_task3.py --n-step 1 --wandb-run-name ablation-1step --save-dir ./results/ablation_1step

# Without Double DQN (PER + 3-Step Return)
python src/dqn_task3.py --no-ddqn --wandb-run-name ablation-no-ddqn --save-dir ./results/ablation_no_ddqn
```

---

## Results

| Setting | First Env Step Reaching Avg Score $\ge 19.0$ | Key Observation |
| :--- | :---: | :--- |
| **Vanilla DQN (Task 2)** | `5,099,602` | Slow 1-step reward propagation and low uniform-sampling efficiency |
| **Full Enhanced DQN (DDQN + PER + 3-Step)** | `1,350,915` | Rapid early learning and highly stable late-stage convergence |
| **w/o PER** (DDQN + 3-Step) | `> 2,500,000` | Fast initial rise, but plateaus at 16–18 due to rare sampling of critical losing transitions |
| **w/o Multi-Step** (1-Step + DDQN + PER) | `> 2,500,000` | Delayed reward signals propagate slowly early on, significantly degrading convergence speed |
| **w/o Double DQN (PER + 3-Step)** | **`961,938`** | Fastest to reach 19.0 in Pong's small, deterministic action space where mild optimistic bias aids 3-step return |

| Sample Efficiency (Task 2 vs. Task 3) | Ablation Study (5 Settings Comparison) |
| :---: | :---: |
| ![task2_cmp_task3](assets/task2_cmp_task3.png) | ![ablation](assets/ablation.png) |

---

## Full Report

For detailed mathematical formulations, implementation walkthroughs, and milestone evaluation results (600k / 1M / 1.5M / 2M / 2.5M steps), please refer to:
- Markdown Report: [doc/LAB5_315554051.md](doc/LAB5_315554051.md)
- PDF Report: [doc/LAB5_315554051.pdf](doc/LAB5_315554051.pdf)
