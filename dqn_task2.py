# Spring 2026, 535518 Deep Learning
# Lab5: Value-based RL — Task 2: Vanilla DQN with Visual Observations on Atari Pong-v5
# Contributors: Kai-Siang Ma and Alison Wen
# Instructor: Ping-Chun Hsieh

# Task 2: ALE/Pong-v5 Vanilla DQN

import os
import time
import random
import argparse
from collections import deque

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
    Task 2 (ALE/Pong-v5) 專用 CNN Deep Q-Network：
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
        # 在 GPU 上將 uint8 [0, 255] 像素正規化至 [0.0, 1.0]，使 Replay Buffer 可儲存 uint8 節省 75% RAM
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


class PrioritizedReplayBuffer:
    """
    保留 Lab 模板規定之類別結構 (Task 2 使用均勻抽樣 Replay Buffer，PER 於 Task 3 實作)。
    """
    def __init__(self, capacity: int, alpha: float = 0.6, beta: float = 0.4):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.buffer = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.pos = 0

    def add(self, transition, error):
        return

    def sample(self, batch_size: int):
        return

    def update_priorities(self, indices, errors):
        return


class DQNAgent:
    """
    Task 2: ALE/Pong-v5 Vanilla DQN Agent
    - 採用 CNN + Frame Stacking + Experience Replay (Uniform) + Target Network。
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
        print(f"[Task 2 - Pong Vanilla DQN] Using device: {self.device}")

        # 初始化主 Q 網路與目標 Q 網路
        self.q_net = DQN(self.num_actions).to(self.device)
        self.q_net.apply(init_weights)
        self.target_net = DQN(self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=args.lr, eps=1e-4)

        # 建立 Uniform Experience Replay 緩衝區 (儲存 uint8 84x84x4 堆疊畫面)
        self.memory = deque(maxlen=args.memory_size)

        self.batch_size = args.batch_size
        self.gamma = args.discount_factor
        self.epsilon = args.epsilon_start
        self.epsilon_start = args.epsilon_start
        self.epsilon_decay = args.epsilon_decay
        self.epsilon_min = args.epsilon_min
        self.epsilon_decay_steps = args.epsilon_decay_steps

        self.env_count = 0
        self.train_count = 0
        self.best_reward = -21.0  # Pong 最低分為 -21.0
        self.max_episode_steps = args.max_episode_steps
        self.max_env_steps = args.max_env_steps
        self.replay_start_size = args.replay_start_size
        self.target_update_frequency = args.target_update_frequency
        self.train_frequency = args.train_frequency
        self.train_per_step = args.train_per_step
        self.eval_episodes = args.eval_episodes
        self.eval_every_steps = args.eval_every_steps
        self.save_dir = args.save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        self.last_loss = 0.0
        self.last_q_mean = 0.0
        self.last_q_std = 0.0

    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-Greedy 動作選擇策略"""
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        state_tensor = torch.from_numpy(np.asarray(state)).unsqueeze(0).to(self.device, non_blocking=True)
        with torch.no_grad():
            q_values = self.q_net(state_tensor)
        return int(q_values.argmax(dim=1).item())

    def _update_epsilon(self):
        """更新探索率 Epsilon (支援依步數線性衰減或乘法衰減)"""
        if self.epsilon_decay_steps > 0:
            progress = min(1.0, max(0.0, (self.env_count - self.replay_start_size) / float(self.epsilon_decay_steps)))
            self.epsilon = max(self.epsilon_min, self.epsilon_start - progress * (self.epsilon_start - self.epsilon_min))
        elif self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def _save_if_best(self, eval_reward: float):
        if eval_reward >= self.best_reward:
            self.best_reward = eval_reward
            model_path = os.path.join(self.save_dir, "best_model.pt")
            torch.save(self.q_net.state_dict(), model_path)
            if self.args.student_id:
                student_path = os.path.join(self.save_dir, f"LAB5_{self.args.student_id}_task2.pt")
                torch.save(self.q_net.state_dict(), student_path)
            print(f"Saved new best model to {model_path} with 20-ep average reward {eval_reward:.2f}")

    def run(self, episodes: int = 5000):
        start_time = time.time()
        for ep in range(episodes):
            if self.max_env_steps > 0 and self.env_count >= self.max_env_steps:
                print(f"Reached max_env_steps ({self.max_env_steps}). Stopping training.")
                break

            obs, _ = self.env.reset()
            state = self.preprocessor.reset(obs)
            done = False
            total_reward = 0.0
            step_count = 0

            while not done and step_count < self.max_episode_steps:
                action = self.select_action(state)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                next_state = self.preprocessor.step(next_obs)
                self.memory.append((state, action, reward, next_state, done))

                state = next_state
                total_reward += reward
                self.env_count += 1
                step_count += 1

                # Atari 標準做法：每 4 個環境步數執行一次網路更新
                if self.env_count % self.train_frequency == 0:
                    for _ in range(self.train_per_step):
                        self.train()

                # 定期依環境步數執行 20 回合評估
                if self.eval_every_steps > 0 and self.env_count % self.eval_every_steps == 0:
                    eval_reward = self.evaluate(num_episodes=self.eval_episodes)
                    self._save_if_best(eval_reward)
                    print(f"[StepEval] Ep: {ep} Step: {self.env_count} Eval Reward ({self.eval_episodes} eps): {eval_reward:.2f} Best: {self.best_reward:.2f}")
                    wandb.log({
                        "Env Step Count": self.env_count,
                        "Update Count": self.train_count,
                        "Eval Reward": eval_reward
                    })

                if self.env_count % 1000 == 0:
                    sps = self.env_count / max(1e-5, time.time() - start_time)
                    print(f"[Collect] Ep: {ep} Step: {step_count} SC: {self.env_count} UC: {self.train_count} Eps: {self.epsilon:.4f} SPS: {sps:.1f}")
                    wandb.log({
                        "Episode": ep,
                        "Step Count": step_count,
                        "Env Step Count": self.env_count,
                        "Update Count": self.train_count,
                        "Epsilon": self.epsilon,
                        ########## YOUR CODE HERE ##########
                        "Train Loss": self.last_loss,
                        "Q Value Mean": self.last_q_mean,
                        "Q Value Std": self.last_q_std,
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
                self._save_if_best(eval_reward)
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

        self._update_epsilon()
        self.train_count += 1

        ########## YOUR CODE HERE (<5 lines) ##########
        # 從 Replay Buffer 均勻抽樣一個 mini-batch 的 (s, a, r, s', done)
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        ########## END OF YOUR CODE ##########

        # 轉換為 PyTorch Tensors 並送至 GPU (states 保持 uint8，進入網路 forward 時正規化)
        states = torch.from_numpy(np.array(states, dtype=np.uint8)).to(self.device, non_blocking=True)
        next_states = torch.from_numpy(np.array(next_states, dtype=np.uint8)).to(self.device, non_blocking=True)
        actions = torch.tensor(actions, dtype=torch.int64, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        ########## YOUR CODE HERE (~10 lines) ##########
        # 計算 Vanilla DQN 目標值：y = r + \gamma * (1 - done) * max_{a'} Q(s', a'; \bar{\theta})
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(dim=1)[0]
            target_q_values = rewards + (1.0 - dones) * self.gamma * next_q_values

        # 使用 Smooth L1 (Huber) Loss 穩定視覺環境之梯度更新
        loss = nn.functional.smooth_l1_loss(q_values, target_q_values)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        ########## END OF YOUR CODE ##########

        if self.train_count % self.target_update_frequency == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        self.last_loss = float(loss.item())
        self.last_q_mean = float(q_values.mean().item())
        self.last_q_std = float(q_values.std().item()) if q_values.numel() > 1 else 0.0

        if self.train_count % 1000 == 0:
            print(f"[Train #{self.train_count}] Loss: {self.last_loss:.4f} Q mean: {self.last_q_mean:.3f} std: {self.last_q_std:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lab 5 Task 2: Vanilla DQN on ALE/Pong-v5")
    parser.add_argument("--env-name", type=str, default="ALE/Pong-v5")
    parser.add_argument("--save-dir", type=str, default="./results/task2_pong_vanilla")
    parser.add_argument("--student-id", type=str, default="", help="Student ID for auto-saving LAB5_{ID}_task2.pt")
    parser.add_argument("--wandb-project", type=str, default="DLP-Lab5-DQN-Pong")
    parser.add_argument("--wandb-run-name", type=str, default="task2-pong-vanilla-dqn")
    parser.add_argument("--wandb-mode", type=str, default="online", choices=["online", "offline", "disabled"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-every-steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--memory-size", type=int, default=100000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--discount-factor", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-decay", type=float, default=0.99999)
    parser.add_argument("--epsilon-min", type=float, default=0.02)
    parser.add_argument("--epsilon-decay-steps", type=int, default=250000)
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
