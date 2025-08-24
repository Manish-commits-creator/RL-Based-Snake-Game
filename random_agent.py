import random

class RandomAgent:
    def __init__(self, agent_id):
        self.agent_id = agent_id

    def act(self, observation):
        return random.choice([0, 1, 2, 3])  
