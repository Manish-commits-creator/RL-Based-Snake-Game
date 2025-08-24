import numpy as np
import random

DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # UP, DOWN, LEFT, RIGHT

class SnakeEnv:
    def __init__(self, grid_size=(10, 10), n_agents=2):
        self.grid_size = grid_size
        self.n_agents = n_agents
        self.reset()

    def reset(self):
        self.snakes = {}
        self.dones = {i: False for i in range(self.n_agents)}
        self.rewards = {i: 0 for i in range(self.n_agents)}

        center = (self.grid_size[0] // 2, self.grid_size[1] // 2)
        for i in range(self.n_agents):
            head_pos = (center[0] + i, center[1])
            self.snakes[i] = {
                "alive": True,
                "positions": [head_pos]
            }

        self._place_food()
        return self._get_obs()

    def _place_food(self):
        while True:
            x = random.randint(0, self.grid_size[0] - 1)
            y = random.randint(0, self.grid_size[1] - 1)
            if all((x, y) not in snake["positions"] for snake in self.snakes.values()):
                self.food = (x, y)
                break

    def _get_obs(self):
        obs = {}
        for i in range(self.n_agents):
            grid = np.zeros(self.grid_size, dtype=np.float32)
            for j, snake in self.snakes.items():
                for x, y in snake["positions"]:
                    grid[x, y] = 0.5 if j == i else 0.3
            if self.food:
                fx, fy = self.food
                grid[fx, fy] = 1.0
            obs[i] = grid.copy()
        return obs

    def step(self, actions):
        rewards = {i: 0 for i in range(self.n_agents)}
        new_snakes = {}

        for i, action in actions.items():
            snake = self.snakes[i]
            if self.dones[i] or not snake["alive"]:
                new_snakes[i] = snake
                continue

            head = snake["positions"][0]
            move = DIRECTIONS[action]
            new_head = (head[0] + move[0], head[1] + move[1])

            if (
                new_head[0] < 0 or new_head[0] >= self.grid_size[0] or
                new_head[1] < 0 or new_head[1] >= self.grid_size[1] or
                any(new_head in s["positions"] for j, s in self.snakes.items())
            ):
                self.dones[i] = True
                snake["alive"] = False
                new_snakes[i] = snake
                continue

            if new_head == self.food:
                rewards[i] = 1
                new_positions = [new_head] + snake["positions"]
                self._place_food()
            else:
                new_positions = [new_head] + snake["positions"][:-1]

            new_snakes[i] = {
                "alive": True,
                "positions": new_positions
            }

        self.snakes = new_snakes
        self.rewards = rewards
        obs = self._get_obs()
        return obs, rewards, self.dones
