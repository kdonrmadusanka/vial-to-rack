import torch
import torch.nn as nn
import gymnasium as gym
from mlp_policy import MLPPolicy          # reuse the same class

device = "cuda" if torch.cuda.is_available() else "cpu"

policy = MLPPolicy().to(device)
policy.load_state_dict(torch.load("policy.pth", map_location=device))
policy.eval()                             # play mode, not learn mode

env = gym.make("CartPole-v1")
scores = []

for episode in range(10):
    obs, info = env.reset()
    total = 0

    while True:
        with torch.no_grad():             # no learning, just playing
            out = policy(torch.tensor(obs, dtype=torch.float32, device=device))

        action = out.argmax().item()      # always the best move now
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward

        if terminated or truncated:
            break

    scores.append(total)
    print(f"episode {episode}  score {total:.0f}")

print("average:", sum(scores) / len(scores))
env.close()