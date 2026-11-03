import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import gymnasium as gym
import cv2
import imageio
import ale_py
import os
from collections import deque
import argparse

# 註冊 Atari 遊戲環境
gym.register_envs(ale_py)


class DQN(nn.Module):
    """
    測試用 Deep Q-Network 模型定義：
    同時支援 Atari Pong 的 3 層 CNN 架構 (use_cnn=True) 以及 CartPole 的 3 層 MLP 架構 (use_cnn=False)。
    """
    def __init__(self, input_channels, num_actions, use_cnn=True):
        super(DQN, self).__init__()
        self.use_cnn = use_cnn
        if self.use_cnn:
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
        else:
            self.network = nn.Sequential(
                nn.Linear(input_channels, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, num_actions)
            )

    def forward(self, x):
        # 若為 CNN 影像輸入則將像素值由 [0, 255] 正規化至 [0, 1]
        if self.use_cnn:
            return self.network(x / 255.0)
        return self.network(x)


class AtariPreprocessor:
    """
    Atari 畫面預處理器：將 RGB 影像轉為 84x84 灰階畫面，並維持長度為 4 的 Frame Stack。
    """
    def __init__(self, frame_stack=4):
        self.frame_stack = frame_stack
        self.frames = deque(maxlen=frame_stack)

    def preprocess(self, obs):
        if len(obs.shape) == 3 and obs.shape[2] == 3:
            gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        else:
            gray = obs
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return resized

    def reset(self, obs):
        frame = self.preprocess(obs)
        self.frames = deque([frame for _ in range(self.frame_stack)], maxlen=self.frame_stack)
        return np.stack(self.frames, axis=0)

    def step(self, obs):
        frame = self.preprocess(obs)
        self.frames.append(frame.copy())
        stacked = np.stack(self.frames, axis=0)
        return stacked


def evaluate(args):
    """
    載入訓練好的 .pt 權重檔，在指定環境執行 20 個評估回合 (預設 seed 0 ~ 19)，
    輸出每回合得分、20 回合平均得分，並選擇性將過程錄製為 mp4 影片。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    is_atari = ("Pong" in args.env_name) or ("ALE/" in args.env_name)
    env = gym.make(args.env_name, render_mode="rgb_array")
    env.action_space.seed(args.seed)
    env.observation_space.seed(args.seed)

    preprocessor = AtariPreprocessor()
    num_actions = env.action_space.n
    input_dim = 4 if is_atari else env.observation_space.shape[0]

    model = DQN(input_dim, num_actions, use_cnn=is_atari).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    os.makedirs(args.output_dir, exist_ok=True)
    rewards = []

    for ep in range(args.episodes):
        ep_seed = args.seed + ep
        obs, _ = env.reset(seed=ep_seed)
        state = preprocessor.reset(obs) if is_atari else np.asarray(obs, dtype=np.float32)
        done = False
        total_reward = 0
        frames = []
        frame_idx = 0

        while not done:
            if args.save_video:
                frame = env.render()
                frames.append(frame)

            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
            with torch.no_grad():
                action = model(state_tensor).argmax().item()

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            state = preprocessor.step(next_obs) if is_atari else np.asarray(next_obs, dtype=np.float32)
            frame_idx += 1

        rewards.append(total_reward)
        if args.save_video:
            out_path = os.path.join(args.output_dir, f"eval_ep{ep}.mp4")
            with imageio.get_writer(out_path, fps=30) as video:
                for f in frames:
                    video.append_data(f)
            print(f"seed: {ep_seed}, eval reward: {total_reward} → {out_path}")
        else:
            print(f"seed: {ep_seed}, eval reward: {total_reward}")

    print(f"Average reward over {args.episodes} episodes: {np.mean(rewards):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True, help="Path to trained .pt model")
    parser.add_argument("--env-name", type=str, default="ALE/Pong-v5", help="CartPole-v1 or ALE/Pong-v5")
    parser.add_argument("--output-dir", type=str, default="./eval_videos")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0, help="Starting random seed for evaluation (0 to 19)")
    parser.add_argument("--save-video", action="store_true", default=True, help="Save mp4 videos")
    parser.add_argument("--no-video", action="store_false", dest="save_video", help="Disable video saving for fast evaluation")
    args = parser.parse_args()
    evaluate(args)
