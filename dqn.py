# Spring 2026, 535518 Deep Learning
# Lab5: Value-based RL
# Contributors: Kai-Siang Ma and Alison Wen
# Instructor: Ping-Chun Hsieh

import os
import time
import random
import argparse
from collections import deque
from typing import Tuple, List, Optional

import cv2
import numpy as np
import gymnasium as gym
import ale_py
import torch
import torch.nn as nn
import torch.optim as optim
import wandb

# 註冊 Atari 遊戲環境 (ALE/Pong-v5 等)
gym.register_envs(ale_py)


def init_weights(m: nn.Module):
    """
    使用 Kaiming Uniform 初始化卷積層與全連接層權重，偏置項初始化為 0。
    有助於 ReLU 激活函數下的梯度穩定傳播。
    """
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class DQN(nn.Module):
    """
    Deep Q-Network (DQN) 模型架構：
    - 採取高內聚設計，同時支援：
      1. Task 1 (CartPole-v1): 低維度狀態向量輸入 (use_cnn=False)，使用 3 層 MLP。
      2. Task 2 & 3 (ALE/Pong-v5): 高維度視覺堆疊影像輸入 (use_cnn=True, shape=[B, 4, 84, 84])，
         使用 Nature DQN 標準 3 層 CNN + 2 層全連接架構。
    - 欄位名稱 `self.network` 與 `test_model.py` 完全對齊，確保訓練存檔 (.pt) 可直接由測試腳本載入。
    """
    def __init__(self, input_dim: int, num_actions: int, use_cnn: bool = False):
        super(DQN, self).__init__()
        ########## YOUR CODE HERE (5~10 lines) ##########
        self.use_cnn = use_cnn
        if self.use_cnn:
            # 針對 Atari 84x84x4 灰階堆疊畫面的 CNN 特徵擷取網路
            self.network = nn.Sequential(
                nn.Conv2d(input_dim, 32, kernel_size=8, stride=4),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=4, stride=2),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(64 * 7 * 7, 512),
                nn.ReLU(),
                nn.Linear(512, num_actions)
            )
        else:
            # 針對 CartPole 4 維狀態向量的多層感知機 (MLP)
            self.network = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, num_actions)
            )
        ########## END OF YOUR CODE ##########

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 若為 CNN 視覺輸入，在進入網路前於 GPU 上將 uint8/float [0, 255] 正規化至 [0.0, 1.0]
        # 這樣 Replay Buffer 可以儲存 uint8 格式，節省 75% 記憶體並加速 PCIe 傳輸
        if self.use_cnn:
            return self.network(x.float() / 255.0)
        return self.network(x.float())


class AtariPreprocessor:
    """
    狀態預處理器 (State Preprocessor)：
    - 若 `is_atari=True`：將 RGB (210, 160, 3) 影像轉為 84x84 灰階 (uint8)，並維持長度為 4 的 Frame Stack。
    - 若 `is_atari=False` (如 CartPole)：直接將觀測向量轉為 float32 numpy array，維持相同介面 (reset/step) 以降低耦合。
    """
    def __init__(self, frame_stack: int = 4, is_atari: bool = True):
        self.frame_stack = frame_stack
        self.is_atari = is_atari
        self.frames = deque(maxlen=frame_stack)

    def preprocess(self, obs: np.ndarray) -> np.ndarray:
        if not self.is_atari:
            return np.asarray(obs, dtype=np.float32)
        # 處理彩色影像轉灰階
        if len(obs.shape) == 3 and obs.shape[2] == 3:
            gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        else:
            gray = obs
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return resized.astype(np.uint8)

    def reset(self, obs: np.ndarray) -> np.ndarray:
        if not self.is_atari:
            return self.preprocess(obs)
        frame = self.preprocess(obs)
        self.frames = deque([frame.copy() for _ in range(self.frame_stack)], maxlen=self.frame_stack)
        return np.stack(self.frames, axis=0)

    def step(self, obs: np.ndarray) -> np.ndarray:
        if not self.is_atari:
            return self.preprocess(obs)
        frame = self.preprocess(obs)
        self.frames.append(frame.copy())
        return np.stack(self.frames, axis=0)


class NStepTransitionCollector:
    """
    Multi-Step Return 轉換收集器 (低耦合中介模組)：
    - 負責在環境互動與 Replay Buffer 之間計算 n-step 累積折扣回報：
      R_t^(n) = \sum_{k=0}^{n-1} \gamma^k * r_{t+k}
    - 當 n_step = 1 時，行為完全退化為標準 1-step transition (s_t, a_t, r_t, s_{t+1}, done)。
    - 當回合結束 (done=True) 時，自動將佇列中剩餘不足 n 步的轉換一併結算並清空，確保邊界正確。
    """
    def __init__(self, n_step: int = 1, gamma: float = 0.99):
        self.n_step = max(1, int(n_step))
        self.gamma = gamma
        self.buffer = deque(maxlen=self.n_step)

    def reset(self):
        self.buffer.clear()

    def _compute_n_step_transition(self) -> Tuple[np.ndarray, int, float, np.ndarray, bool]:
        """從當前佇列頭部結算一筆 n-step (或到終止狀態為止) 的 transition"""
        state_0, action_0 = self.buffer[0][0], self.buffer[0][1]
        cum_reward = 0.0
        next_state = self.buffer[-1][3]
        done_n = self.buffer[-1][4]

        for idx, (_, _, r, s_next, d) in enumerate(self.buffer):
            cum_reward += (self.gamma ** idx) * r
            next_state = s_next
            if d:
                done_n = True
                break
        return (state_0, action_0, cum_reward, next_state, done_n)

    def append(self, transition: Tuple[np.ndarray, int, float, np.ndarray, bool]) -> List[Tuple]:
        """
        推入單步轉換 (s, a, r, s', done)，回傳所有已滿足 n-step 條件（或因 episode 結束而需結算）的轉換列表。
        """
        self.buffer.append(transition)
        ready_transitions = []

        _, _, _, _, done = transition
        if done:
            # 回合結束：將佇列中所有尚未結算的起點全部計算對應的多步回報並排出
            while len(self.buffer) > 0:
                ready_transitions.append(self._compute_n_step_transition())
                self.buffer.popleft()
        elif len(self.buffer) == self.n_step:
            # 佇列已滿 n 步：結算最舊的一筆起點
            ready_transitions.append(self._compute_n_step_transition())

        return ready_transitions


class UniformReplayBuffer:
    """
    標準均勻抽樣經驗回放緩衝區 (Task 1 & Task 2 使用)：
    - 與 PrioritizedReplayBuffer 實作統一介面 (add, sample, update_priorities, __len__)，
      使 DQNAgent 訓練迴圈無須撰寫重複的分支邏輯。
    """
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.buffer)

    def add(self, transition: Tuple, error: Optional[float] = None):
        self.buffer.append(transition)

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        # 均勻抽樣的 Importance-Sampling 權重皆為 1.0，indices 為空列表
        weights = np.ones(batch_size, dtype=np.float32)
        return (
            np.array(states),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
            weights,
            None
        )

    def update_priorities(self, indices, errors):
        # Uniform Replay 不需更新優先度，保留空實作以符合統一介面
        pass


class PrioritizedReplayBuffer:
    """
        Prioritizing the samples in the replay memory by the Bellman error
        See the paper (Schaul et al., 2016) at https://arxiv.org/abs/1511.05952
    """
    def __init__(self, capacity: int, alpha: float = 0.6, beta: float = 0.4, eps: float = 1e-6):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.buffer = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.pos = 0
        self.max_priority = 1.0  # 紀錄目前最大優先度 p_i，供新樣本初始化使用

    def __len__(self) -> int:
        return len(self.buffer)

    def add(self, transition, error=None):
        ########## YOUR CODE HERE (for Task 3) ##########
        # 計算優先度 p_i = |delta_i| + eps；若新進樣本尚未計算 TD error (error is None)，
        # 依據 Schaul et al. (2016) 論文規範，賦予目前緩衝區內的最大優先度，確保新經驗至少被抽樣一次。
        if error is None:
            priority = self.max_priority
        else:
            priority = float(abs(error) + self.eps)
            if priority > self.max_priority:
                self.max_priority = priority

        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.pos] = transition

        self.priorities[self.pos] = priority
        self.pos = (self.pos + 1) % self.capacity
        ########## END OF YOUR CODE (for Task 3) ##########
        return

    def sample(self, batch_size: int):
        ########## YOUR CODE HERE (for Task 3) ##########
        # 1. 取出有效長度的優先度並計算抽樣機率 P(i) = p_i^\alpha / \sum_k p_k^\alpha
        N = len(self.buffer)
        valid_priorities = self.priorities[:N]
        scaled_priorities = valid_priorities ** self.alpha
        prob_sum = scaled_priorities.sum()
        if prob_sum <= 0 or np.isnan(prob_sum):
            probs = np.full(N, 1.0 / N, dtype=np.float32)
        else:
            probs = scaled_priorities / prob_sum

        # 2. 根據 P(i) 抽樣 batch_size 筆索引
        indices = np.random.choice(N, size=batch_size, replace=False if N >= batch_size else True, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        states, actions, rewards, next_states, dones = zip(*samples)

        # 3. 計算 Importance-Sampling (IS) 權重：w_i = (1 / (N * P(i)))^\beta，並除以 max_j w_j 正規化以穩定梯度
        weights = (N * probs[indices]) ** (-self.beta)
        weights /= (weights.max() + 1e-8)
        weights = weights.astype(np.float32)

        return (
            np.array(states),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
            weights,
            indices
        )
        ########## END OF YOUR CODE (for Task 3) ##########

    def update_priorities(self, indices, errors):
        ########## YOUR CODE HERE (for Task 3) ##########
        if indices is None:
            return
        # 更新被抽樣經驗的優先度 p_i = |\delta_i| + \epsilon (未取 \alpha 次方前之原始優先度)
        priorities = np.abs(np.asarray(errors, dtype=np.float32)) + self.eps
        self.priorities[indices] = priorities
        current_max = float(priorities.max())
        if current_max > self.max_priority:
            self.max_priority = current_max
        ########## END OF YOUR CODE (for Task 3) ##########
        return


class DQNAgent:
    """
    高內聚、低耦合的 DQN 代理人類別：
    透過命令列參數自動組裝 Task 1 (CartPole Vanilla)、Task 2 (Pong Vanilla) 與 Task 3 (DDQN + PER + Multi-Step)。
    """
    def __init__(self, env_name: str = "CartPole-v1", args=None):
        self.args = args
        self.env_name = env_name
        self.is_atari = ("Pong" in env_name) or ("ALE/" in env_name)

        # 建立訓練與測試環境
        self.env = gym.make(env_name, render_mode="rgb_array")
        self.test_env = gym.make(env_name, render_mode="rgb_array")
        self.num_actions = self.env.action_space.n

        # 狀態預處理器與網路輸入維度設定
        self.preprocessor = AtariPreprocessor(frame_stack=4, is_atari=self.is_atari)
        self.input_dim = 4 if self.is_atari else self.env.observation_space.shape[0]

        # 硬體加速設定 (針對 RTX 5060 Ti 啟用 TF32 與 cuDNN benchmark)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        print(f"Using device: {self.device} | Env: {self.env_name} | Atari CNN: {self.is_atari}")
        print(f"Enhancements -> DDQN: {args.use_ddqn} | PER: {args.use_per} | N-Step: {args.n_step}")

        # 初始化主 Q 網路與目標 Q 網路
        self.q_net = DQN(self.input_dim, self.num_actions, use_cnn=self.is_atari).to(self.device)
        self.q_net.apply(init_weights)
        self.target_net = DQN(self.input_dim, self.num_actions, use_cnn=self.is_atari).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=args.lr, eps=1e-4 if self.is_atari else 1e-8)

        # 超參數與演算法開關設定
        self.batch_size = args.batch_size
        self.gamma = args.discount_factor
        self.n_step = max(1, args.n_step)
        self.gamma_n = self.gamma ** self.n_step  # n-step target 折扣因子 \gamma^n
        self.use_ddqn = args.use_ddqn
        self.use_per = args.use_per

        # 探索率 (Epsilon) 排程設定
        self.epsilon = args.epsilon_start
        self.epsilon_start = args.epsilon_start
        self.epsilon_decay = args.epsilon_decay
        self.epsilon_min = args.epsilon_min
        self.epsilon_decay_steps = args.epsilon_decay_steps

        # 經驗回放緩衝區與 Multi-step 收集器初始化
        self.n_step_collector = NStepTransitionCollector(n_step=self.n_step, gamma=self.gamma)
        if self.use_per:
            self.memory = PrioritizedReplayBuffer(
                capacity=args.memory_size,
                alpha=args.per_alpha,
                beta=args.per_beta_start
            )
            self.per_beta_start = args.per_beta_start
            self.per_beta_frames = args.per_beta_frames
        else:
            self.memory = UniformReplayBuffer(capacity=args.memory_size)

        # 計數器與評估門檻初始化
        self.env_count = 0
        self.train_count = 0
        self.best_reward = -21.0 if self.is_atari else 0.0  # CartPole 為 0，Pong 為 -21
        self.reached_19_step = None  # 記錄首次收斂達 19 分的環境步數 (Task 3 報告要求)

        self.max_episode_steps = args.max_episode_steps
        self.max_env_steps = args.max_env_steps
        self.replay_start_size = args.replay_start_size
        self.target_update_frequency = args.target_update_frequency
        self.train_frequency = args.train_frequency
        self.train_per_step = args.train_per_step
        self.eval_episodes = args.eval_episodes
        self.eval_every_steps = args.eval_every_steps

        # Task 3 規定必須提交的 5 個環境步數里程碑快照 (600k, 1M, 1.5M, 2M, 2.5M)
        self.milestone_steps = {600_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000}

        self.save_dir = args.save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        # 記錄最近一次訓練的監控數值供 wandb 輸出
        self.last_loss = 0.0
        self.last_q_mean = 0.0
        self.last_q_std = 0.0
        self.last_td_error = 0.0

    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-Greedy 動作選擇策略"""
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        state_tensor = torch.from_numpy(np.asarray(state)).unsqueeze(0).to(self.device, non_blocking=True)
        with torch.no_grad():
            q_values = self.q_net(state_tensor)
        return int(q_values.argmax(dim=1).item())

    def _update_schedules(self):
        """更新 Epsilon 探索率與 PER 的 Beta 權重退火 (Annealing)"""
        if self.epsilon_decay_steps > 0:
            # 線性衰減 (Atari 標準做法，確保在指定步數內穩定降至 epsilon_min)
            progress = min(1.0, max(0.0, (self.env_count - self.replay_start_size) / float(self.epsilon_decay_steps)))
            self.epsilon = max(self.epsilon_min, self.epsilon_start - progress * (self.epsilon_start - self.epsilon_min))
        else:
            # 指數衰減
            if self.epsilon > self.epsilon_min:
                self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # PER Beta 從 beta_start (0.4) 線性退火至 1.0
        if self.use_per and isinstance(self.memory, PrioritizedReplayBuffer):
            beta_progress = min(1.0, self.env_count / float(max(1, self.per_beta_frames)))
            self.memory.beta = self.per_beta_start + beta_progress * (1.0 - self.per_beta_start)

    def _save_milestone_if_needed(self):
        """當環境步數抵達 Task 3 規定的里程碑時，自動儲存對應模型快照並進行 20 回合評估"""
        if self.env_count in self.milestone_steps:
            prefix = f"LAB5_{self.args.student_id}_task3" if self.args.student_id else "model_step"
            sep = "_" if self.args.student_id else ""
            milestone_path = os.path.join(self.save_dir, f"{prefix}{sep}{self.env_count}.pt")
            torch.save(self.q_net.state_dict(), milestone_path)
            eval_reward = self.evaluate(num_episodes=self.eval_episodes)
            print(f"\n[Milestone {self.env_count}] Saved snapshot to {milestone_path} | 20-Ep Eval Reward: {eval_reward:.2f}\n")
            wandb.log({
                "Env Step Count": self.env_count,
                "Update Count": self.train_count,
                "Eval Reward": eval_reward,
                "Milestone Step": self.env_count
            })
            self._check_and_save_best(eval_reward)

    def _check_and_save_best(self, eval_reward: float):
        """檢查是否創下最佳評估分數，或首次達到 Pong 19 分收斂標準"""
        if eval_reward >= self.best_reward:
            self.best_reward = eval_reward
            best_path = os.path.join(self.save_dir, "best_model.pt")
            torch.save(self.q_net.state_dict(), best_path)
            if self.args.student_id:
                task_tag = f"task{self.args.task}_best.pt" if self.args.task == 3 else f"task{self.args.task}.pt"
                student_best_path = os.path.join(self.save_dir, f"LAB5_{self.args.student_id}_{task_tag}")
                torch.save(self.q_net.state_dict(), student_best_path)
            print(f"Saved new best model to {best_path} with {self.eval_episodes}-ep average reward {eval_reward:.2f}")

        # 記錄首次達到 19 分的環境步數 (Task 3 報告要求)
        if self.is_atari and eval_reward >= 19.0 and self.reached_19_step is None:
            self.reached_19_step = self.env_count
            reach19_path = os.path.join(self.save_dir, f"first_reach_19_step_{self.env_count}.pt")
            torch.save(self.q_net.state_dict(), reach19_path)
            print(f"🎉 [CONVERGED >= 19.0] Reached average reward {eval_reward:.2f} at Env Step {self.env_count}! Saved to {reach19_path}")
            wandb.log({
                "Env Step Count": self.env_count,
                "First Step Reaching 19": self.env_count
            })

    def run(self, episodes: int = 1000):
        start_time = time.time()
        for ep in range(episodes):
            if self.max_env_steps > 0 and self.env_count >= self.max_env_steps:
                print(f"Reached max_env_steps ({self.max_env_steps}). Stopping training.")
                break

            obs, _ = self.env.reset()
            state = self.preprocessor.reset(obs)
            self.n_step_collector.reset()
            done = False
            total_reward = 0.0
            step_count = 0

            while not done and step_count < self.max_episode_steps:
                action = self.select_action(state)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                next_state = self.preprocessor.step(next_obs)

                # 將單步經驗送入 N-Step Collector，取得已結算完畢的 1-step 或 n-step transitions
                ready_transitions = self.n_step_collector.append((state, action, reward, next_state, done))
                for trans in ready_transitions:
                    # 新樣本加入時 error=None，PrioritizedReplayBuffer 會自動賦予當前 max_priority
                    self.memory.add(trans, error=None)

                state = next_state
                total_reward += reward
                self.env_count += 1
                step_count += 1

                # 依設定頻率執行梯度更新 (Atari 預設每 4 步更新 1 次以大幅提升 RTX 5060 Ti 訓練速度；CartPole 每步更新)
                if self.env_count % self.train_frequency == 0:
                    for _ in range(self.train_per_step):
                        self.train()

                # 檢查是否達到 Task 3 規定之環境步數里程碑 (600k, 1M, 1.5M, 2M, 2.5M)
                self._save_milestone_if_needed()

                # 定期依環境步數評估 (對 Atari 長回合環境特別重要)
                if self.eval_every_steps > 0 and self.env_count % self.eval_every_steps == 0:
                    eval_reward = self.evaluate(num_episodes=self.eval_episodes)
                    self._check_and_save_best(eval_reward)
                    print(f"[StepEval] Ep: {ep} Step: {self.env_count} Eval Reward ({self.eval_episodes} eps): {eval_reward:.2f} Best: {self.best_reward:.2f}")
                    wandb.log({
                        "Env Step Count": self.env_count,
                        "Update Count": self.train_count,
                        "Eval Reward": eval_reward
                    })

                if self.env_count % 1000 == 0:
                    elapsed = time.time() - start_time
                    sps = self.env_count / max(1e-5, elapsed)
                    print(f"[Collect] Ep: {ep} Step: {step_count} SC: {self.env_count} UC: {self.train_count} Eps: {self.epsilon:.4f} SPS: {sps:.1f}")
                    wandb.log({
                        "Episode": ep,
                        "Step Count": step_count,
                        "Env Step Count": self.env_count,
                        "Update Count": self.train_count,
                        "Epsilon": self.epsilon,
                        ########## YOUR CODE HERE  ##########
                        # 記錄訓練損失、Q 值統計量、TD Error 與執行速度，方便於 WandB 進行收斂與穩定度分析
                        "Train Loss": self.last_loss,
                        "Q Value Mean": self.last_q_mean,
                        "Q Value Std": self.last_q_std,
                        "Mean Abs TD Error": self.last_td_error,
                        "Steps Per Second": sps,
                        ########## END OF YOUR CODE ##########
                    })

                if self.max_env_steps > 0 and self.env_count >= self.max_env_steps:
                    break

            print(f"[Eval] Ep: {ep} Total Reward: {total_reward} SC: {self.env_count} UC: {self.train_count} Eps: {self.epsilon:.4f}")
            wandb.log({
                "Episode": ep,
                "Total Reward": total_reward,
                "Env Step Count": self.env_count,
                "Update Count": self.train_count,
                "Epsilon": self.epsilon,
                ########## YOUR CODE HERE  ##########
                "Best Eval Reward": self.best_reward,
                ########## END OF YOUR CODE ##########
            })

            if ep % 100 == 0:
                model_path = os.path.join(self.save_dir, f"model_ep{ep}.pt")
                torch.save(self.q_net.state_dict(), model_path)
                print(f"Saved model checkpoint to {model_path}")

            if ep % self.args.eval_every_episodes == 0:
                eval_reward = self.evaluate(num_episodes=self.eval_episodes)
                self._check_and_save_best(eval_reward)
                print(f"[TrueEval] Ep: {ep} Eval Reward ({self.eval_episodes} eps): {eval_reward:.2f} Best: {self.best_reward:.2f} SC: {self.env_count} UC: {self.train_count}")
                wandb.log({
                    "Env Step Count": self.env_count,
                    "Update Count": self.train_count,
                    "Eval Reward": eval_reward
                })

                # Task 1 (CartPole) 提前收斂早停機制：若連續達到滿分 500 (遠高於滿分標準 480) 且已達最少步數則可提早結束
                if not self.is_atari and eval_reward >= 495.0 and self.env_count >= self.args.min_steps_before_early_stop:
                    print(f"✅ CartPole solved with 20-episode average reward {eval_reward:.2f} >= 495.0 at step {self.env_count}!")
                    break

    def evaluate(self, num_episodes: int = 20, base_seed: int = 0) -> float:
        """
        執行嚴格的多回合評估 (預設 20 回合，seeds 0 ~ 19)，
        與 `test_model.py` 的評估協定完全一致，確保 `best_model.pt` 在助教測試時重現 100% 相同的高分。
        """
        self.q_net.eval()
        eval_Preprocessor = AtariPreprocessor(frame_stack=4, is_atari=self.is_atari)
        rewards = []

        for ep in range(num_episodes):
            obs, _ = self.test_env.reset(seed=base_seed + ep)
            state = eval_Preprocessor.reset(obs)
            done = False
            total_reward = 0.0

            while not done:
                state_tensor = torch.from_numpy(np.asarray(state)).unsqueeze(0).to(self.device, non_blocking=True)
                with torch.no_grad():
                    action = int(self.q_net(state_tensor).argmax(dim=1).item())
                next_obs, reward, terminated, truncated, _ = self.test_env.step(action)
                done = terminated or truncated
                total_reward += reward
                state = eval_Preprocessor.step(next_obs)

            rewards.append(total_reward)

        self.q_net.train()
        return float(np.mean(rewards))

    def train(self):
        if len(self.memory) < self.replay_start_size:
            return

        # 更新 Epsilon 與 PER Beta 退火排程
        self._update_schedules()
        self.train_count += 1

        ########## YOUR CODE HERE (<5 lines) ##########
        # 從 Replay Buffer (Uniform 或 PER) 抽樣 mini-batch 與對應的 IS 權重、樣本索引
        states, actions, rewards, next_states, dones, weights, indices = self.memory.sample(self.batch_size)
        ########## END OF YOUR CODE ##########

        # 將 numpy 陣列轉換為 PyTorch Tensors 並送至 GPU (states 若為 Atari 則保持 uint8 傳入 GPU 後於 forward 正規化)
        states_t = torch.from_numpy(states).to(self.device, non_blocking=True)
        next_states_t = torch.from_numpy(next_states).to(self.device, non_blocking=True)
        actions_t = torch.from_numpy(actions).long().to(self.device, non_blocking=True)
        rewards_t = torch.from_numpy(rewards).float().to(self.device, non_blocking=True)
        dones_t = torch.from_numpy(dones).float().to(self.device, non_blocking=True)
        weights_t = torch.from_numpy(weights).float().to(self.device, non_blocking=True)

        # 計算當前狀態-動作對的預測 Q(s, a; \theta)
        q_values = self.q_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        ########## YOUR CODE HERE (~10 lines) ##########
        # 計算目標 Q 值 (支援 Vanilla DQN、Double DQN 與 Multi-Step Return \gamma^n)
        with torch.no_grad():
            if self.use_ddqn:
                # Double DQN: 由主網路 q_net 選出貪婪動作 a* = argmax_{a'} Q(s_{t+n}, a'; \theta)
                # 再由目標網路 target_net 評估該動作的價值 Q(s_{t+n}, a*; \bar{\theta})，消除過估計偏誤
                next_actions = self.q_net(next_states_t).argmax(dim=1, keepdim=True)
                next_q_values = self.target_net(next_states_t).gather(1, next_actions).squeeze(1)
            else:
                # Vanilla DQN: 直接取目標網路的最大 Q 值 max_{a'} Q(s_{t+n}, a'; \bar{\theta})
                next_q_values = self.target_net(next_states_t).max(dim=1)[0]

            # 結合 n-step 折扣因子 \gamma^n (當 n=1 時即為標準 \gamma)
            target_q_values = rewards_t + (1.0 - dones_t) * self.gamma_n * next_q_values

        # 計算 Bellman TD Error: \delta_i = target_i - Q(s_i, a_i; \theta)
        td_errors = target_q_values - q_values

        # 針對 Atari 使用 Smooth L1 (Huber) Loss 提升對離群梯度的穩定性，CartPole 使用 MSE (0.5 * \delta^2)，並乘上 PER IS 權重 w_i
        if self.is_atari:
            elementwise_loss = nn.functional.smooth_l1_loss(q_values, target_q_values, reduction="none")
        else:
            elementwise_loss = 0.5 * (td_errors ** 2)
        loss = (weights_t * elementwise_loss).mean()

        # 反向傳播與梯度裁剪 (防止極端 TD error 造成梯度爆炸)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # 若啟用 PER，使用最新計算出的 |\delta_i| 更新被抽樣經驗的優先度
        if self.use_per:
            self.memory.update_priorities(indices, td_errors.detach().cpu().numpy())
        ########## END OF YOUR CODE ##########

        if self.train_count % self.target_update_frequency == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        # 更新監控指標
        self.last_loss = float(loss.item())
        self.last_q_mean = float(q_values.mean().item())
        self.last_q_std = float(q_values.std().item()) if q_values.numel() > 1 else 0.0
        self.last_td_error = float(td_errors.abs().mean().item())

        if self.train_count % 1000 == 0:
            print(f"[Train #{self.train_count}] Loss: {self.last_loss:.4f} Q mean: {self.last_q_mean:.3f} std: {self.last_q_std:.3f}")


def apply_task_presets(args):
    """
    根據 `--task {1, 2, 3}` 自動套用對應任務的最佳預設超參數，
    同時保留使用者透過命令列傳入的明確覆寫值（方便進行 Task 3 消融實驗 Ablation Study）。
    """
    if args.task == 1:
        # Task 1: CartPole-v1 Vanilla DQN
        args.env_name = args.env_name or "CartPole-v1"
        args.save_dir = args.save_dir or "./results/task1_cartpole"
        args.wandb_project = args.wandb_project or "DLP-Lab5-DQN-CartPole"
        args.wandb_run_name = args.wandb_run_name or "task1-cartpole-vanilla-dqn"
        args.batch_size = args.batch_size or 64
        args.memory_size = args.memory_size or 50_000
        args.lr = args.lr or 5e-4
        args.discount_factor = args.discount_factor or 0.99
        args.epsilon_start = args.epsilon_start if args.epsilon_start is not None else 1.0
        args.epsilon_decay = args.epsilon_decay or 0.995
        args.epsilon_min = args.epsilon_min if args.epsilon_min is not None else 0.01
        args.epsilon_decay_steps = args.epsilon_decay_steps if args.epsilon_decay_steps is not None else 0
        args.target_update_frequency = args.target_update_frequency or 200
        args.replay_start_size = args.replay_start_size or 1_000
        args.max_episode_steps = args.max_episode_steps or 500
        args.max_env_steps = args.max_env_steps if args.max_env_steps is not None else 150_000
        args.train_frequency = args.train_frequency or 1
        args.train_per_step = args.train_per_step or 1
        args.episodes = args.episodes or 1200
        args.eval_every_episodes = args.eval_every_episodes or 20
        args.eval_every_steps = args.eval_every_steps if args.eval_every_steps is not None else 0
        args.n_step = args.n_step or 1

    elif args.task == 2:
        # Task 2: ALE/Pong-v5 Vanilla DQN
        args.env_name = args.env_name or "ALE/Pong-v5"
        args.save_dir = args.save_dir or "./results/task2_pong_vanilla"
        args.wandb_project = args.wandb_project or "DLP-Lab5-DQN-Pong"
        args.wandb_run_name = args.wandb_run_name or "task2-pong-vanilla-dqn"
        args.batch_size = args.batch_size or 32
        args.memory_size = args.memory_size or 100_000
        args.lr = args.lr or 1e-4
        args.discount_factor = args.discount_factor or 0.99
        args.epsilon_start = args.epsilon_start if args.epsilon_start is not None else 1.0
        args.epsilon_decay = args.epsilon_decay or 0.99999
        args.epsilon_min = args.epsilon_min if args.epsilon_min is not None else 0.02
        args.epsilon_decay_steps = args.epsilon_decay_steps if args.epsilon_decay_steps is not None else 250_000
        args.target_update_frequency = args.target_update_frequency or 1_000
        args.replay_start_size = args.replay_start_size or 10_000
        args.max_episode_steps = args.max_episode_steps or 10_000
        args.max_env_steps = args.max_env_steps if args.max_env_steps is not None else 2_500_000
        args.train_frequency = args.train_frequency or 4
        args.train_per_step = args.train_per_step or 1
        args.episodes = args.episodes or 5000
        args.eval_every_episodes = args.eval_every_episodes or 20
        args.eval_every_steps = args.eval_every_steps if args.eval_every_steps is not None else 50_000
        args.n_step = args.n_step or 1

    elif args.task == 3:
        # Task 3: ALE/Pong-v5 Enhanced DQN (預設啟用 DDQN + PER + 3-Step Return，針對 600k 步極速收斂調優)
        args.env_name = args.env_name or "ALE/Pong-v5"
        args.save_dir = args.save_dir or "./results/task3_pong_enhanced"
        args.wandb_project = args.wandb_project or "DLP-Lab5-DQN-Pong"
        if not args.no_auto_enhancements:
            args.use_ddqn = True
            args.use_per = True
            if args.n_step is None:
                args.n_step = 3
        else:
            args.n_step = args.n_step or 1
        args.wandb_run_name = args.wandb_run_name or f"task3-pong-ddqn{int(args.use_ddqn)}-per{int(args.use_per)}-n{args.n_step}"
        args.batch_size = args.batch_size or 64
        args.memory_size = args.memory_size or 100_000
        args.lr = args.lr or 1.5e-4
        args.discount_factor = args.discount_factor or 0.99
        args.epsilon_start = args.epsilon_start if args.epsilon_start is not None else 1.0
        args.epsilon_decay = args.epsilon_decay or 0.99999
        args.epsilon_min = args.epsilon_min if args.epsilon_min is not None else 0.01
        args.epsilon_decay_steps = args.epsilon_decay_steps if args.epsilon_decay_steps is not None else 120_000
        args.target_update_frequency = args.target_update_frequency or 1_000
        args.replay_start_size = args.replay_start_size or 10_000
        args.max_episode_steps = args.max_episode_steps or 10_000
        args.max_env_steps = args.max_env_steps if args.max_env_steps is not None else 2_500_000
        args.train_frequency = args.train_frequency or 4
        args.train_per_step = args.train_per_step or 1
        args.episodes = args.episodes or 5000
        args.eval_every_episodes = args.eval_every_episodes or 20
        args.eval_every_steps = args.eval_every_steps if args.eval_every_steps is not None else 25_000

    return args


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Modular DQN / DDQN / PER / Multi-Step Agent for Lab 5")
    # 任務與環境選擇
    parser.add_argument("--task", type=int, default=1, choices=[1, 2, 3],
                        help="1: CartPole Vanilla, 2: Pong Vanilla, 3: Pong Enhanced (DDQN+PER+Multi-Step)")
    parser.add_argument("--env-name", type=str, default=None, help="Override environment name (e.g., CartPole-v1 or ALE/Pong-v5)")
    parser.add_argument("--student-id", type=str, default="", help="Optional Student ID for auto-naming submission snapshots")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    # Task 3 強化模組開關 (支援單獨切換以執行 Ablation Study)
    parser.add_argument("--use-ddqn", action="store_true", default=False, help="Enable Double DQN")
    parser.add_argument("--use-per", action="store_true", default=False, help="Enable Prioritized Experience Replay (PER)")
    parser.add_argument("--n-step", type=int, default=None, help="Multi-step return N (default: 1 for Task 1/2, 3 for Task 3)")
    parser.add_argument("--no-auto-enhancements", action="store_true", default=False,
                        help="When --task 3 is set, do not auto-enable all 3 enhancements (useful for ablation study)")
    parser.add_argument("--per-alpha", type=float, default=0.6, help="PER prioritization exponent alpha")
    parser.add_argument("--per-beta-start", type=float, default=0.4, help="PER initial importance sampling exponent beta")
    parser.add_argument("--per-beta-frames", type=int, default=600_000, help="Frames over which PER beta is annealed to 1.0")

    # 訓練超參數 (設為 None 時由 apply_task_presets 依據 --task 自動帶入最佳預設值)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default="online", choices=["online", "offline", "disabled"],
                        help="WandB logging mode (use 'offline' or 'disabled' if not logged in)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--memory-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--discount-factor", type=float, default=None)
    parser.add_argument("--epsilon-start", type=float, default=None)
    parser.add_argument("--epsilon-decay", type=float, default=None)
    parser.add_argument("--epsilon-min", type=float, default=None)
    parser.add_argument("--epsilon-decay-steps", type=int, default=None,
                        help="Linear epsilon decay steps (0 = use multiplicative epsilon_decay)")
    parser.add_argument("--target-update-frequency", type=int, default=None)
    parser.add_argument("--replay-start-size", type=int, default=None)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--max-env-steps", type=int, default=None)
    parser.add_argument("--train-frequency", type=int, default=None, help="Env steps between gradient updates")
    parser.add_argument("--train-per-step", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=20, help="Number of episodes per evaluation (default: 20, seeds 0-19)")
    parser.add_argument("--eval-every-episodes", type=int, default=None)
    parser.add_argument("--eval-every-steps", type=int, default=None)
    parser.add_argument("--min-steps-before-early-stop", type=int, default=30_000)

    args = parser.parse_args()
    args = apply_task_presets(args)

    # 固定隨機種子確保實驗可重現性
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name,
        config=vars(args),
        mode=args.wandb_mode,
        save_code=True
    )

    agent = DQNAgent(env_name=args.env_name, args=args)
    agent.run(episodes=args.episodes)
    wandb.finish()
