from snake_env import SnakeEnv
from agents.random_agent import RandomAgent
import time

if __name__ == '__main__':
    env = SnakeEnv(grid_size=(10, 10), n_agents=2)
    agents = {i: RandomAgent(i) for i in range(2)}
    
    obs = env.reset()
    for step in range(50):
        actions = {}
        for i in agents:
            actions[i] = agents[i].act(obs[i])

        obs, rewards, dones = env.step(actions)
        env.render()
        print(f"Step {step + 1} | Rewards: {rewards} | Done: {dones}")
        time.sleep(0.3)

        if all(dones.values()):
            print("All agents are done.")
            break
