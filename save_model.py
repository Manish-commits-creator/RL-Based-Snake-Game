# save_model.py
import torch
import torch.nn as nn

class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.net(x)

model = DQN(input_dim=100, output_dim=4)  # for 10x10 grid
torch.save(model.state_dict(), "dqn_agent_0.pt")
print("✅ Model saved as dqn_agent_0.pt")
