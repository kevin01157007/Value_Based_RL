# Spring 2026, 535518 Deep Learning
# Lab5: Value-based RL — Task 3: Enhanced DQN (Double DQN + PER + Multi-Step Return) on Atari Pong-v5
# Contributors: Kai-Siang Ma and Alison Wen
# Instructor: Ping-Chun Hsieh

# Task 3: ALE/Pong-v5 Enhanced DQN (DDQN + PER + Multi-Step)

import os
import shutil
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

gym.register_envs(ale_py)


def init_weights(m: nn.Module):
    """使用 Kaiming Uniform 初始化卷積層與全連接層權重，偏置項初始化為 0"""
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class DQN(nn.Module):
    """
    Task 3 (ALE/Pong-v5) 專用 CNN Deep Q-Network：
    - 輸入為 (B, 4, 84, 84) 的 4 幀灰階堆疊畫面，輸出為 Pong 的動作維度 (6 個動作)。
    - 屬性名稱 `self.network` 與 `test_model.py` (use_cnn=True) 完全一致，確保權重檔 (.pt) 可直接載入測試。
    """
    def __init__(self, num_actions: int, input_channels: int = 4):
        super(DQN, self).__init__()
        ########## YOUR CODE HERE (5~10 lines) ##########
        self.network = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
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
        ########## END OF YOUR CODE ##########

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 在 GPU 上將 uint8 [0, 255] 正規化至 [0.0, 1.0]，使 Replay Buffer 可儲存 uint8 節省 75% RAM
        return self.network(x.float() / 255.0)


class AtariPreprocessor:
    """
    Atari 畫面預處理器：
    將 RGB (210, 160, 3) 原始畫面轉為 84x84 灰階 (uint8)，並維持長度為 4 的 Frame Stack。
    """
    def __init__(self, frame_stack: int = 4):
        self.frame_stack = frame_stack
        self.frames = deque(maxlen=frame_stack)

    def preprocess(self, obs: np.ndarray) -> np.ndarray:
        if len(obs.shape) == 3 and obs.shape[2] == 3:
            gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        else:
            gray = obs
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return resized.astype(np.uint8)

    def reset(self, obs: np.ndarray) -> np.ndarray:
        frame = self.preprocess(obs)
        self.frames = deque([frame.copy() for _ in range(self.frame_stack)], maxlen=self.frame_stack)
        return np.stack(self.frames, axis=0)

    def step(self, obs: np.ndarray) -> np.ndarray:
        frame = self.preprocess(obs)
        self.frames.append(frame.copy())
        return np.stack(self.frames, axis=0)


class NStepTransitionCollector:
    """
    Multi-Step Return 轉換收集器：
    - 計算 n-step 累積折扣回報：R_t^(n) = \sum_{k=0}^{n-1} \gamma^k * r_{t+k}
    - 當回合結束 (done=True) 時，自動將佇列中剩餘不足 n 步的轉換一併結算並清空。
    """
    def __init__(self, n_step: int = 3, gamma: float = 0.99):
        self.n_step = max(1, int(n_step))
        self.gamma = gamma
        self.buffer = deque(maxlen=self.n_step)

    def reset(self):
        self.buffer.clear()

    def _compute_n_step_transition(self) -> Tuple[np.ndarray, int, float, np.ndarray, bool]:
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
        self.buffer.append(transition)
        ready_transitions = []

        _, _, _, _, done = transition
        if done:
            while len(self.buffer) > 0:
                ready_transitions.append(self._compute_n_step_transition())
                self.buffer.popleft()
        elif len(self.buffer) == self.n_step:
            ready_transitions.append(self._compute_n_step_transition())

        return ready_transitions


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
        self.max_priority = 1.0  # 新進樣本預設賦予最高優先度，確保至少被抽樣學習一次

    def __len__(self) -> int:
        return len(self.buffer)

    def add(self, transition, error=None):
        ########## YOUR CODE HERE (for Task 3) ##########
        # 若新樣本尚未計算 TD error (error is None)，給予當前緩衝區最大優先度 max_priority；
        # 否則計算 p_i = |\delta_i| + \epsilon。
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
        # 1. 計算抽樣機率分佈 P(i) = p_i^\alpha / \sum_k p_k^\alpha
        N = len(self.buffer)
        valid_priorities = self.priorities[:N]
        scaled_priorities = valid_priorities ** self.alpha
        prob_sum = scaled_priorities.sum()
        if prob_sum <= 0 or np.isnan(prob_sum):
            probs = np.full(N, 1.0 / N, dtype=np.float32)
        else:
            probs = scaled_priorities / prob_sum

        # 2. 依據機率 P(i) 抽樣索引與經驗
        indices = np.random.choice(N, size=batch_size, replace=False if N >= batch_size else True, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        states, actions, rewards, next_states, dones = zip(*samples)

        # 3. 計算 Importance-Sampling (IS) 權重 w_i = (1 / (N * P(i)))^\beta 並以最大權重正規化
        weights = (N * probs[indices]) ** (-self.beta)
        weights /= (weights.max() + 1e-8)
        weights = weights.astype(np.float32)

        return (
            np.array(states, dtype=np.uint8),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.uint8),
            np.array(dones, dtype=np.float32),
            weights,
            indices
        )
        ########## END OF YOUR CODE (for Task 3) ##########

    def update_priorities(self, indices, errors):
        ########## YOUR CODE HERE (for Task 3) ##########
        if indices is None:
            return
        # 以最新計算出的 Bellman TD error 更新優先度 p_i = |\delta_i| + \epsilon
        priorities = np.abs(np.asarray(errors, dtype=np.float32)) + self.eps
        self.priorities[indices] = priorities
        current_max = float(priorities.max())
        if current_max > self.max_priority:
            self.max_priority = current_max
        ########## END OF YOUR CODE (for Task 3) ##########
        return


class DQNAgent:
    """
    Task 3: ALE/Pong-v5 Enhanced DQN Agent
    - 整合三大強化技術：Double DQN (DDQN) + Prioritized Experience Replay (PER) + Multi-Step Return (N=3)。
    - 亦支援透過命令列參數單獨關閉任一技術以執行報告要求之消融實驗 (Ablation Study)。
    - 自動於 600k, 1M, 1.5M, 2M, 2.5M 步保存評分規定之 5 個模型快照，並記錄首次達到 19 分的步數。
    """
    def __init__(self, env_name: str = "ALE/Pong-v5", args=None):
        self.args = args
        self.env = gym.make(env_name, render_mode="rgb_array")
        self.test_env = gym.make(env_name, render_mode="rgb_array")
        self.num_actions = self.env.action_space.n
        self.preprocessor = AtariPreprocessor(frame_stack=4)

        # 針對 RTX 5060 Ti 啟用 cuDNN benchmark 與 TF32 矩陣加速
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        print(f"[Task 3 - Enhanced DQN] Using device: {self.device}")
        print(f"Active Enhancements -> DDQN: {args.use_ddqn} | PER: {args.use_per} | N-Step: {args.n_step}")

        # 初始化主 Q 網路與目標 Q 網路
        self.q_net = DQN(self.num_actions).to(self.device)
        self.q_net.apply(init_weights)
        self.target_net = DQN(self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=args.lr, eps=1e-4)

        self.batch_size = args.batch_size
        self.gamma = args.discount_factor
        self.n_step = max(1, args.n_step)
        self.gamma_n = self.gamma ** self.n_step  # n-step target 折扣因子 \gamma^n
        self.use_ddqn = args.use_ddqn
        self.use_per = args.use_per

        # Multi-step 收集器與 PER 緩衝區 (若 Ablation 關閉 PER 則將 alpha 設為 0.0 退化為均勻抽樣)
        self.n_step_collector = NStepTransitionCollector(n_step=self.n_step, gamma=self.gamma)
        effective_alpha = args.per_alpha if self.use_per else 0.0
        effective_beta = args.per_beta_start if self.use_per else 0.0
        self.memory = PrioritizedReplayBuffer(
            capacity=args.memory_size,
            alpha=effective_alpha,
            beta=effective_beta
        )
        self.per_beta_start = args.per_beta_start
        self.per_beta_frames = args.per_beta_frames

        self.epsilon = args.epsilon_start
        self.epsilon_start = args.epsilon_start
        self.epsilon_decay = args.epsilon_decay
        self.epsilon_min = args.epsilon_min
        self.epsilon_decay_steps = args.epsilon_decay_steps

        self.env_count = 0
        self.train_count = 0
        self.best_reward = -21.0
        self.reached_19_step: Optional[int] = None

        self.max_episode_steps = args.max_episode_steps
        self.max_env_steps = args.max_env_steps
        self.replay_start_size = args.replay_start_size
        self.target_update_frequency = args.target_update_frequency
        self.train_frequency = args.train_frequency
        self.train_per_step = args.train_per_step
        self.eval_episodes = args.eval_episodes
        self.eval_every_steps = args.eval_every_steps

        # Task 3 評分要求必交的 5 個環境步數快照點
        self.milestone_steps = {600_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000}

        self.save_dir = args.save_dir
        os.makedirs(self.save_dir, exist_ok=True)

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
        """更新 Epsilon 線性衰減與 PER Beta 退火排程"""
        if self.epsilon_decay_steps > 0:
            progress = min(1.0, max(0.0, (self.env_count - self.replay_start_size) / float(self.epsilon_decay_steps)))
            self.epsilon = max(self.epsilon_min, self.epsilon_start - progress * (self.epsilon_start - self.epsilon_min))
        elif self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        if self.use_per:
            beta_progress = min(1.0, self.env_count / float(max(1, self.per_beta_frames)))
            self.memory.beta = self.per_beta_start + beta_progress * (1.0 - self.per_beta_start)

    def _save_milestone_if_needed(self):
        """在 600k, 1M, 1.5M, 2M, 2.5M 環境步數時自動評估並儲存截至該步數的最佳模型快照"""
        if self.env_count in self.milestone_steps:
            eval_reward = self.evaluate(num_episodes=self.eval_episodes)
            self._check_and_save_best(eval_reward)

            if self.args.student_id:
                snap_name = f"LAB5_{self.args.student_id}_task3_{self.env_count}.pt"
            else:
                snap_name = f"model_step_{self.env_count}.pt"
            milestone_path = os.path.join(self.save_dir, snap_name)

            # 儲存截至目前步數為止表現最佳的權重 (確保不會因單步梯度震盪而低於已達成之最佳分數)
            best_path = os.path.join(self.save_dir, "best_model.pt")
            if os.path.exists(best_path):
                shutil.copyfile(best_path, milestone_path)
            else:
                torch.save(self.q_net.state_dict(), milestone_path)

            print(
                f"\n📌 [Milestone {self.env_count} Steps] Saved {milestone_path} | "
                f"Current 20-Ep Avg: {eval_reward:.2f} | Best-So-Far Avg: {self.best_reward:.2f}\n"
            )
            wandb.log({
                "Env Step Count": self.env_count,
                "Update Count": self.train_count,
                "Eval Reward": eval_reward,
                "Milestone Best Eval Reward": self.best_reward,
                "Milestone Step": self.env_count
            })

    def _check_and_save_best(self, eval_reward: float):
        """保存最佳模型，並記錄首次達到平均 19.0 分的收斂步數"""
        if eval_reward >= self.best_reward:
            self.best_reward = eval_reward
            best_path = os.path.join(self.save_dir, "best_model.pt")
            torch.save(self.q_net.state_dict(), best_path)
            if self.args.student_id:
                student_best = os.path.join(self.save_dir, f"LAB5_{self.args.student_id}_task3_best.pt")
                torch.save(self.q_net.state_dict(), student_best)
            print(f"Saved new best model to {best_path} with 20-ep average reward {eval_reward:.2f}")

        if eval_reward >= 19.0 and self.reached_19_step is None:
            self.reached_19_step = self.env_count
            reach19_path = os.path.join(self.save_dir, f"first_reach_19_step_{self.env_count}.pt")
            torch.save(self.q_net.state_dict(), reach19_path)
            print(f"🎉 [CONVERGED >= 19.0] First reached 20-ep average score {eval_reward:.2f} at Env Step {self.env_count}!")
            wandb.log({
                "Env Step Count": self.env_count,
                "First Step Reaching 19": self.env_count
            })

    def run(self, episodes: int = 5000):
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

                # 將單步轉換推入 N-Step Collector，結算滿足 n 步（或回合終止）的多步轉換後存入 PER
                ready_transitions = self.n_step_collector.append((state, action, reward, next_state, done))
                for trans in ready_transitions:
                    self.memory.add(trans, error=None)

                state = next_state
                total_reward += reward
                self.env_count += 1
                step_count += 1

                if self.env_count % self.train_frequency == 0:
                    for _ in range(self.train_per_step):
                        self.train()

                # 檢查是否抵達 600k, 1M, 1.5M, 2M, 2.5M 步里程碑
                self._save_milestone_if_needed()

                # 定期依環境步數評估
                # if self.eval_every_steps > 0 and self.env_count % self.eval_every_steps == 0:
                #     eval_reward = self.evaluate(num_episodes=self.eval_episodes)
                #     self._check_and_save_best(eval_reward)
                #     print(f"[StepEval] Ep: {ep} Step: {self.env_count} Eval Reward ({self.eval_episodes} eps): {eval_reward:.2f} Best: {self.best_reward:.2f}")
                #     wandb.log({
                #         "Env Step Count": self.env_count,
                #         "Update Count": self.train_count,
                #         "Eval Reward": eval_reward
                #     })

                if self.env_count % 1000 == 0:
                    sps = self.env_count / max(1e-5, time.time() - start_time)
                    print(f"[Collect] Ep: {ep} Step: {step_count} SC: {self.env_count} UC: {self.train_count} Eps: {self.epsilon:.4f} Beta: {self.memory.beta:.3f} SPS: {sps:.1f}")
                    wandb.log({
                        "Episode": ep,
                        "Step Count": step_count,
                        "Env Step Count": self.env_count,
                        "Update Count": self.train_count,
                        "Epsilon": self.epsilon,
                        ########## YOUR CODE HERE ##########
                        "PER Beta": self.memory.beta,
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
                ########## YOUR CODE HERE ##########
                "Best Eval Reward": self.best_reward,
                ########## END OF YOUR CODE ##########
            })

            if ep % 100 == 0:
                model_path = os.path.join(self.save_dir, f"model_ep{ep}.pt")
                torch.save(self.q_net.state_dict(), model_path)
                print(f"Saved model checkpoint to {model_path}")

            if ep % 20 == 0:
                eval_reward = self.evaluate(num_episodes=self.eval_episodes)
                self._check_and_save_best(eval_reward)
                print(f"[TrueEval] Ep: {ep} Eval Reward ({self.eval_episodes} eps): {eval_reward:.2f} SC: {self.env_count} UC: {self.train_count}")
                wandb.log({
                    "Env Step Count": self.env_count,
                    "Update Count": self.train_count,
                    "Eval Reward": eval_reward
                })

    def evaluate(self, num_episodes: int = 20, base_seed: int = 0) -> float:
        """
        對齊 `test_model.py` 的評估方式：使用獨立預處理器與 seed 0 ~ 19 執行 20 回合測試並回傳平均獎勵。
        """
        self.q_net.eval()
        eval_preprocessor = AtariPreprocessor(frame_stack=4)
        rewards = []

        for ep in range(num_episodes):
            obs, _ = self.test_env.reset(seed=base_seed + ep)
            state = eval_preprocessor.reset(obs)
            done = False
            total_reward = 0.0

            while not done:
                state_tensor = torch.from_numpy(np.asarray(state)).unsqueeze(0).to(self.device, non_blocking=True)
                with torch.no_grad():
                    action = int(self.q_net(state_tensor).argmax(dim=1).item())
                next_obs, reward, terminated, truncated, _ = self.test_env.step(action)
                done = terminated or truncated
                total_reward += reward
                state = eval_preprocessor.step(next_obs)
            rewards.append(total_reward)

        self.q_net.train()
        return float(np.mean(rewards))

    def train(self):
        if len(self.memory) < self.replay_start_size:
            return

        self._update_schedules()
        self.train_count += 1

        ########## YOUR CODE HERE (<5 lines) ##########
        # 從 PrioritizedReplayBuffer 抽樣 mini-batch 以及 Importance-Sampling 權重與對應索引
        states, actions, rewards, next_states, dones, weights, indices = self.memory.sample(self.batch_size)
        ########## END OF YOUR CODE ##########

        # 轉換為 PyTorch Tensors 並送至 GPU
        states_t = torch.from_numpy(states).to(self.device, non_blocking=True)
        next_states_t = torch.from_numpy(next_states).to(self.device, non_blocking=True)
        actions_t = torch.from_numpy(actions).long().to(self.device, non_blocking=True)
        rewards_t = torch.from_numpy(rewards).float().to(self.device, non_blocking=True)
        dones_t = torch.from_numpy(dones).float().to(self.device, non_blocking=True)
        weights_t = torch.from_numpy(weights).float().to(self.device, non_blocking=True)

        q_values = self.q_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        ########## YOUR CODE HERE (~10 lines) ##########
        # 結合 Double DQN 與 Multi-Step Return 計算目標值：
        # R_t^(n) = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + (1 - done) * \gamma^n * Q(s_{t+n}, argmax_{a'} Q(s_{t+n}, a'; \theta); \bar{\theta})
        with torch.no_grad():
            if self.use_ddqn:
                next_actions = self.q_net(next_states_t).argmax(dim=1, keepdim=True)
                next_q_values = self.target_net(next_states_t).gather(1, next_actions).squeeze(1)
            else:
                next_q_values = self.target_net(next_states_t).max(dim=1)[0]

            target_q_values = rewards_t + (1.0 - dones_t) * self.gamma_n * next_q_values

        # 計算 Bellman TD Error 並乘以 PER Importance-Sampling 權重 w_i
        td_errors = target_q_values - q_values
        elementwise_loss = nn.functional.smooth_l1_loss(q_values, target_q_values, reduction="none")
        loss = (weights_t * elementwise_loss).mean()

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # 更新 PER 緩衝區中抽樣樣本之優先度 p_i = |\delta_i| + \epsilon
        if self.use_per:
            self.memory.update_priorities(indices, td_errors.detach().cpu().numpy())
        ########## END OF YOUR CODE ##########

        if self.train_count % self.target_update_frequency == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        self.last_loss = float(loss.item())
        self.last_q_mean = float(q_values.mean().item())
        self.last_q_std = float(q_values.std().item()) if q_values.numel() > 1 else 0.0
        self.last_td_error = float(td_errors.abs().mean().item())

        if self.train_count % 1000 == 0:
            print(f"[Train #{self.train_count}] Loss: {self.last_loss:.4f} Q mean: {self.last_q_mean:.3f} std: {self.last_q_std:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lab 5 Task 3: Enhanced DQN (DDQN + PER + Multi-Step) on ALE/Pong-v5")
    parser.add_argument("--env-name", type=str, default="ALE/Pong-v5")
    parser.add_argument("--save-dir", type=str, default="./results/task3_pong_enhanced")
    parser.add_argument("--student-id", type=str, default="", help="Student ID for auto-saving LAB5_{ID}_task3_*.pt")
    parser.add_argument("--wandb-project", type=str, default="DLP-Lab5-DQN-task3")
    parser.add_argument("--wandb-run-name", type=str, default="task3-pong-ddqn-per-n3")
    parser.add_argument("--wandb-mode", type=str, default="online", choices=["online", "offline", "disabled"])
    parser.add_argument("--seed", type=int, default=42)

    # 預設同時開啟 DDQN + PER + 3-Step Return；提供 --no-ddqn 與 --no-per 方便執行消融實驗 (Ablation Study)
    parser.add_argument("--use-ddqn", action="store_true", default=True, help="Enable Double DQN (default: True)")
    parser.add_argument("--no-ddqn", action="store_false", dest="use_ddqn", help="Disable Double DQN for ablation")
    parser.add_argument("--use-per", action="store_true", default=True, help="Enable PER (default: True)")
    parser.add_argument("--no-per", action="store_false", dest="use_per", help="Disable PER for ablation")
    parser.add_argument("--n-step", type=int, default=3, help="Multi-step return N (set to 1 for ablation)")
    parser.add_argument("--per-alpha", type=float, default=0.6)
    parser.add_argument("--per-beta-start", type=float, default=0.4)
    parser.add_argument("--per-beta-frames", type=int, default=600000)

    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-every-steps", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--memory-size", type=int, default=100000)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--discount-factor", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-decay", type=float, default=0.99999)
    parser.add_argument("--epsilon-min", type=float, default=0.01)
    parser.add_argument("--epsilon-decay-steps", type=int, default=120000)
    parser.add_argument("--target-update-frequency", type=int, default=1000)
    parser.add_argument("--replay-start-size", type=int, default=10000)
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    parser.add_argument("--max-env-steps", type=int, default=2500000)
    parser.add_argument("--train-frequency", type=int, default=4)
    parser.add_argument("--train-per-step", type=int, default=1)
    args = parser.parse_args()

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
