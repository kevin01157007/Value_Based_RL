# Spring 2026, 535518 Deep Learning
# Lab5: Value-based RL — Task 1: Vanilla DQN on CartPole-v1
# Contributors: Kai-Siang Ma and Alison Wen
# Instructor: Ping-Chun Hsieh

# Task 1: CartPole-v1 Vanilla DQN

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
    """使用 Kaiming Uniform 初始化線性層權重，偏置項初始化為 0"""
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class DQN(nn.Module):
    """
    Task 1 (CartPole-v1) 專用 Deep Q-Network：
    - 輸入維度為狀態空間維度 (CartPole 為 4)，輸出維度為動作數量 (CartPole 為 2)。
    - 屬性名稱 `self.network` 與 `test_model.py` (use_cnn=False) 完全一致，確保權重檔 (.pt) 可直接載入測試。
    """
    def __init__(self, input_dim: int, num_actions: int):
        super(DQN, self).__init__()
        ########## YOUR CODE HERE (5~10 lines) ##########
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions)
        )
        ########## END OF YOUR CODE ##########

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.float())


class AtariPreprocessor:
    """
    (Task 1 CartPole 直接使用原始 4 維狀態向量，不需影像灰階縮放)。
    """
    def __init__(self, frame_stack: int = 4):
        self.frame_stack = frame_stack
        self.frames = deque(maxlen=frame_stack)

    def preprocess(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(obs, dtype=np.float32)

    def reset(self, obs: np.ndarray) -> np.ndarray:
        return self.preprocess(obs)

    def step(self, obs: np.ndarray) -> np.ndarray:
        return self.preprocess(obs)


class PrioritizedReplayBuffer:
    """
    (Task 1 使用均勻抽樣 Replay Buffer，PER 於 Task 3 實作)。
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
    Task 1: CartPole-v1 Vanilla DQN Agent
    - 採用 Experience Replay (Uniform Sampling) + Target Network + Epsilon-Greedy 策略。
    """
    def __init__(self, env_name: str = "CartPole-v1", args=None):
        self.args = args
        self.env = gym.make(env_name, render_mode="rgb_array")
        self.test_env = gym.make(env_name, render_mode="rgb_array")
        self.input_dim = self.env.observation_space.shape[0]
        self.num_actions = self.env.action_space.n
        self.preprocessor = AtariPreprocessor()

        # 針對 RTX 5060 Ti 啟用 CUDA 與 TF32 加速
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        print(f"[Task 1 - CartPole Vanilla DQN] Using device: {self.device}")

        # 初始化主 Q 網路與目標 Q 網路
        self.q_net = DQN(self.input_dim, self.num_actions).to(self.device)
        self.q_net.apply(init_weights)
        self.target_net = DQN(self.input_dim, self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=args.lr)

        # 建立 Uniform Experience Replay 緩衝區
        self.memory = deque(maxlen=args.memory_size)

        self.batch_size = args.batch_size
        self.gamma = args.discount_factor
        self.epsilon = args.epsilon_start
        self.epsilon_decay = args.epsilon_decay
        self.epsilon_min = args.epsilon_min

        self.env_count = 0
        self.train_count = 0
        self.best_reward = 0.0  # CartPole 初始最佳獎勵設為 0
        self.max_episode_steps = args.max_episode_steps
        self.replay_start_size = args.replay_start_size
        self.target_update_frequency = args.target_update_frequency
        self.train_per_step = args.train_per_step
        self.eval_episodes = args.eval_episodes
        self.save_dir = args.save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        self.last_loss = 0.0
        self.last_q_mean = 0.0
        self.last_q_std = 0.0

    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-Greedy 動作選擇策略"""
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        state_tensor = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0).to(self.device, non_blocking=True)
        with torch.no_grad():
            q_values = self.q_net(state_tensor)
        return int(q_values.argmax(dim=1).item())

    def run(self, episodes: int = 1000):
        for ep in range(episodes):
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

                for _ in range(self.train_per_step):
                    self.train()

                state = next_state
                total_reward += reward
                self.env_count += 1
                step_count += 1

                if self.env_count % 1000 == 0:
                    print(f"[Collect] Ep: {ep} Step: {step_count} SC: {self.env_count} UC: {self.train_count} Eps: {self.epsilon:.4f}")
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
                        ########## END OF YOUR CODE ##########
                    })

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
                if eval_reward >= self.best_reward:
                    self.best_reward = eval_reward
                    model_path = os.path.join(self.save_dir, "best_model.pt")
                    torch.save(self.q_net.state_dict(), model_path)
                    if self.args.student_id:
                        student_path = os.path.join(self.save_dir, f"LAB5_{self.args.student_id}_task1.pt")
                        torch.save(self.q_net.state_dict(), student_path)
                    print(f"Saved new best model to {model_path} with 20-ep average reward {eval_reward:.2f}")
                print(f"[TrueEval] Ep: {ep} Eval Reward ({self.eval_episodes} eps): {eval_reward:.2f} SC: {self.env_count} UC: {self.train_count}")
                wandb.log({
                    "Env Step Count": self.env_count,
                    "Update Count": self.train_count,
                    "Eval Reward": eval_reward
                })

                # 當 20 回合平均達到 495 分以上（滿分門檻為 480 分）且步數足夠時可提早結束
                if eval_reward >= 495.0 and self.env_count >= 30_000:
                    print(f"✅ Task 1 CartPole solved! 20-episode average reward: {eval_reward:.2f} >= 480.0")
                    break

    def evaluate(self, num_episodes: int = 20, base_seed: int = 0) -> float:
        """
        對齊 `test_model.py` 的評估方式：使用 seed 0 ~ 19 執行 20 回合測試並回傳平均獎勵。
        """
        self.q_net.eval()
        rewards = []
        for ep in range(num_episodes):
            obs, _ = self.test_env.reset(seed=base_seed + ep)
            state = self.preprocessor.reset(obs)
            done = False
            total_reward = 0.0

            while not done:
                state_tensor = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0).to(self.device, non_blocking=True)
                with torch.no_grad():
                    action = int(self.q_net(state_tensor).argmax(dim=1).item())
                next_obs, reward, terminated, truncated, _ = self.test_env.step(action)
                done = terminated or truncated
                total_reward += reward
                state = self.preprocessor.step(next_obs)
            rewards.append(total_reward)

        self.q_net.train()
        return float(np.mean(rewards))

    def train(self):
        if len(self.memory) < self.replay_start_size:
            return

        # Epsilon 指數衰減
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.train_count += 1

        ########## YOUR CODE HERE (<5 lines) ##########
        # 從 Replay Buffer 均勻抽樣一個 mini-batch 的 (s, a, r, s', done)
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        ########## END OF YOUR CODE ##########

        # 轉換為 PyTorch Tensors 並移至 GPU
        states = torch.from_numpy(np.array(states, dtype=np.float32)).to(self.device, non_blocking=True)
        next_states = torch.from_numpy(np.array(next_states, dtype=np.float32)).to(self.device, non_blocking=True)
        actions = torch.tensor(actions, dtype=torch.int64, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        ########## YOUR CODE HERE (~10 lines) ##########
        # 計算 Vanilla DQN 目標值：y = r + \gamma * (1 - done) * max_{a'} Q(s', a'; \bar{\theta})
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(dim=1)[0]
            target_q_values = rewards + (1.0 - dones) * self.gamma * next_q_values

        # 計算 MSE Loss: L(\theta) = \frac{1}{2} E[(y - Q(s, a; \theta))^2]
        loss = 0.5 * nn.functional.mse_loss(q_values, target_q_values)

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
    parser = argparse.ArgumentParser(description="Lab 5 Task 1: Vanilla DQN on CartPole-v1")
    parser.add_argument("--env-name", type=str, default="CartPole-v1")
    parser.add_argument("--save-dir", type=str, default="./results/task1_cartpole")
    parser.add_argument("--student-id", type=str, default="", help="Student ID for auto-saving LAB5_{ID}_task1.pt")
    parser.add_argument("--wandb-project", type=str, default="DLP-Lab5-DQN-CartPole")
    parser.add_argument("--wandb-run-name", type=str, default="cartpole-vanilla-dqn")
    parser.add_argument("--wandb-mode", type=str, default="online", choices=["online", "offline", "disabled"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--memory-size", type=int, default=50000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--discount-factor", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-decay", type=float, default=0.995)
    parser.add_argument("--epsilon-min", type=float, default=0.01)
    parser.add_argument("--target-update-frequency", type=int, default=200)
    parser.add_argument("--replay-start-size", type=int, default=1000)
    parser.add_argument("--max-episode-steps", type=int, default=500)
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
