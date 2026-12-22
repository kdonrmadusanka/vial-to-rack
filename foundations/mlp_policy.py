import torch
import torch.nn as nn
import gymnasium as gym


class MLPPolicy(nn.Module):
    def __init__(self, obs_dim=4, hidden_dim=64, n_actions=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),      # 4 -> 64
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),   # 64 -> 64
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),    # 64 -> 2
        )

    def forward(self, obs):
        return self.net(obs)                     # raw logits, shape (B, 2)


if __name__ == "__main__":    # <-- everything below only runs directly
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = MLPPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    env = gym.make("CartPole-v1")

    obs, info = env.reset()
    log_probs = []
    rewards = []
    step = 0

    for episode in range(500):
        obs, info = env.reset()
        log_probs, rewards = [], []

        while True:
            out = policy(torch.tensor(obs, dtype=torch.float32))
            dist = torch.distributions.Categorical(logits=out)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))

            obs, reward, terminated, truncated, info = env.step(action.item())
            rewards.append(reward)
            if terminated or truncated:
                break

            returns = torch.tensor([sum(rewards[i:]) for i in range(len(rewards))])
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
            loss = -(torch.stack(log_probs) * returns).sum()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if episode % 20 == 0:
                print(f"episode {episode:3d}  score {sum(rewards):.0f}")

            torch.save(policy.state_dict(), "policy.pth")
            env.close()