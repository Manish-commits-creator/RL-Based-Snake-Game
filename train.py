from snake_env import SnakeEnv
from agents.dqn_agent import DQNAgent
import numpy as np
import torch

# Hyperparameters
EPISODES = 500
MAX_STEPS = 100
BATCH_SIZE = 32
GRID_SIZE = (10, 10)

# Create environment and agent
env = SnakeEnv(grid_size=GRID_SIZE, n_agents=1)
agent = DQNAgent(agent_id=0, state_shape=GRID_SIZE, action_size=4)

for episode in range(EPISODES):
    obs = env.reset()
    state = obs[0].flatten()
    total_reward = 0
    step = 0

    while not env.dones[0] and step < MAX_STEPS:
        action = agent.act(state)
        obs_, rewards, dones = env.step({0: action})
        next_state = obs_[0].flatten()
        reward = rewards[0]
        done = dones[0]

        agent.remember(state, action, reward, next_state, done)
        agent.replay(BATCH_SIZE)

        state = next_state
        total_reward += reward
        step += 1

    print(f"Episode {episode+1}/{EPISODES} - Total Reward: {total_reward:.2f} - Epsilon: {agent.epsilon:.2f}")

# Save the trained model
torch.save(agent.model.state_dict(), "dqn_agent_0.pt")
print("Training complete. Model saved as dqn_agent_0.pt")
