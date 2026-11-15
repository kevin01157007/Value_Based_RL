# Value-Based Deep Reinforcement Learning (DQN & Enhancements)

本專案以 PyTorch 實作 **Deep Q-Network (DQN)** 及其核心強化機制，分別在經典控制任務 **CartPole-v1** 與高維度視覺輸入環境 **Atari Pong-v5 (`ALE/Pong-v5`)** 上進行訓練、評估與消融實驗（Ablation Study）。

---

## 專案任務總覽

| 任務 | 環境 | 演算法與核心機制 | 目標表現 |
| :--- | :--- | :--- | :--- |
| **Task 1** | `CartPole-v1` | Vanilla DQN (MLP + Uniform Experience Replay + Target Network) | 20 回合平均分數達 **500.0** |
| **Task 2** | `ALE/Pong-v5` | Visual Vanilla DQN (CNN + Grayscale/Resize + 4-Frame Stacking) | 20 回合平均分數 $\ge$ **19.0** |
| **Task 3** | `ALE/Pong-v5` | Enhanced DQN (**Double DQN** + **PER** + **Multi-Step Return $n=3$**) | 於更少環境步數內達 $\ge$ **19.0**，並輸出 5 個里程碑權重 |

---

## 檔案結構

```text
Value_Based_RL/
├── dqn_task1.py                      # Task 1: CartPole-v1 Vanilla DQN 訓練腳本
├── dqn_task2.py                      # Task 2: Pong-v5 Vanilla DQN 訓練腳本
├── dqn_task3.py                      # Task 3: Pong-v5 Enhanced DQN (DDQN + PER + N-Step) 訓練與消融實驗腳本
├── test_model_task_1.py              # Task 1 模型評估與 MP4 影片輸出腳本
├── test_model_task_2.py              # Task 2 模型評估與 MP4 影片輸出腳本
├── test_model_task_3.py              # Task 3 模型評估與 MP4 影片輸出腳本
├── LAB5_315554051_task1.pt           # Task 1 預訓練最佳模型權重
├── LAB5_315554051_task2.pt           # Task 2 預訓練最佳模型權重
├── LAB5_315554051_task3_600000.pt    # Task 3 里程碑權重 (600k env steps)
├── LAB5_315554051_task3_1000000.pt   # Task 3 里程碑權重 (1M env steps)
├── LAB5_315554051_task3_1500000.pt   # Task 3 里程碑權重 (1.5M env steps)
├── LAB5_315554051_task3_2000000.pt   # Task 3 里程碑權重 (2M env steps)
├── LAB5_315554051_task3_2500000.pt   # Task 3 里程碑權重 (2.5M env steps)
├── script.sh                         # 一鍵執行模型評估與消融實驗指令集
├── requirements.txt                  # Python 套件相依清單
├── assets/                           # 訓練曲線、評估結果與消融實驗圖表
├── doc/                              # 完整實驗報告 (Markdown & PDF)
└── spec/                             # 作業規格書
```

---

## 環境安裝

建議使用 Python 3.10+ 與支援 CUDA 的環境進行訓練與測試：

```bash
pip install -r requirements.txt
```

主要相依套件：
- `gymnasium[classic-control,atari]==1.1.1`、`ale-py>=0.10.0`
- `torch>=2.0.0`、`numpy>=1.24.0`、`opencv-python>=4.8.0`
- `wandb>=0.16.0`、`imageio>=2.31.0`、`imageio-ffmpeg>=0.4.9`、`pygame>=2.5.0`

---

## Quick Start

### 1. 評估預訓練模型 (Evaluation)

各評估腳本預設使用 `seed = 0 ~ 19` 執行 20 回合測試，並將遊玩過程錄製為 `.mp4` 影片存至 `./eval_videos`：

```bash
# 評估 Task 1 (CartPole-v1)
python test_model_task_1.py --model-path LAB5_315554051_task1.pt

# 評估 Task 2 (Pong-v5 Vanilla DQN)
python test_model_task_2.py --model-path LAB5_315554051_task2.pt

# 評估 Task 3 各 milestone 權重 (Pong-v5 Enhanced DQN)
python test_model_task_3.py --model-path LAB5_315554051_task3_600000.pt
python test_model_task_3.py --model-path LAB5_315554051_task3_1000000.pt
python test_model_task_3.py --model-path LAB5_315554051_task3_1500000.pt
python test_model_task_3.py --model-path LAB5_315554051_task3_2000000.pt
python test_model_task_3.py --model-path LAB5_315554051_task3_2500000.pt
```

### 2. Training

若無需上傳 Weights & Biases，可在指令後加上 `--wandb-mode disabled`：

```bash
# Task 1: Vanilla DQN on CartPole-v1
python dqn_task1.py --student-id 315554051

# Task 2: Vanilla DQN on ALE/Pong-v5
python dqn_task2.py --student-id 315554051

# Task 3: Full Enhanced DQN (DDQN + PER + 3-Step Return) on ALE/Pong-v5
python dqn_task3.py --student-id 315554051
```

### 3. Ablation Study

`dqn_task3.py` 支援透過命令列參數獨立開關各項強化機制：

```bash
# 移除 PER (保留 Double DQN + 3-Step Return)
python dqn_task3.py --no-per --wandb-run-name ablation-no-per --save-dir ./results/ablation_no_per

# 移除 Multi-Step (改為 1-Step，保留 Double DQN + PER)
python dqn_task3.py --n-step 1 --wandb-run-name ablation-1step --save-dir ./results/ablation_1step

# 移除 Double DQN (保留 PER + 3-Step Return)
python dqn_task3.py --no-ddqn --wandb-run-name ablation-no-ddqn --save-dir ./results/ablation_no_ddqn
```

## Results

| 實驗設定 (Setting) | 首次達到平均分數 $\ge 19.0$ 之環境步數 | 關鍵觀察 |
| :--- | :---: | :--- |
| **Vanilla DQN (Task 2)** | `5,099,602` | 1-Step 獎勵傳遞緩慢且均勻抽樣效率低 |
| **Full Enhanced DQN (DDQN + PER + 3-Step)** | `1,350,915` | 早期快速攀升且後期維持高度穩定 |
| **移除 PER** (保留 DDQN + 3-Step) | `> 2,500,000` | 早期上升快，但中後期缺乏關鍵失分樣本抽樣，卡在 16~18 分 |
| **移除 Multi-Step** (改為 1-Step，保留 DDQN + PER) | `> 2,500,000` | 早期獎勵訊號無法即時傳播，收斂速度明顯退化 |
| **移除 Double DQN (保留 PER + 3-Step)** | **`961,938`** | 在動作空間單純且確定性高的 Pong 中，適度樂觀偏誤配合 3-Step 最快突破 19 分 |

| Sample Efficiency (Task 2 vs. Task 3) | Ablation Study (5 Settings Comparison) |
| :---: | :---: |
| ![task2_cmp_task3](assets/task2_cmp_task3.png) | ![ablation](assets/ablation.png) |

## 完整報告

更詳細的數學推導、程式碼解析與各里程碑（600k / 1M / 1.5M / 2M / 2.5M）測試結果，請參閱：
- Markdown 報告：[doc/LAB5_315554051.md](doc/LAB5_315554051.md)
- PDF 報告：[doc/LAB5_315554051.pdf](doc/LAB5_315554051.pdf)
