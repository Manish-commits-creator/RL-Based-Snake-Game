# 🐍 Multi-Agent Snake Game with Reinforcement Learning

This project is a multi-agent Snake game environment enhanced with **Reinforcement Learning (DQN)** and a beautiful **Pygame GUI**. It allows both human and AI agents to play on a grid. One agent can be trained using Deep Q-Learning while others can be random or human-controlled.

---

## 🚀 Features

- 🎮 Interactive Snake Game in Pygame
- 🧠 Trainable AI using Deep Q-Learning (DQN)
- 👥 Multi-agent support
- 🧪 Train vs Random, Human vs AI, or AI vs AI
- 📦 Fully modular code with reusable components

---

## 📁 Project Structure

```
.
├── agents/
│   ├── __init__.py
│   ├── random_agent.py
│   └── dqn_agent.py
├── snake_env.py          # Custom multi-agent snake environment
├── main.py               # Runs a basic random vs random simulation
├── train.py              # Trains DQN agent
├── play_gui.py           # GUI for human vs AI or AI vs AI
├── dqn_agent_0.pt        # Saved trained model
└── README.md             # You are here
```

---

## 🛠️ Installation

1. Clone the repo:
   ```bash
   git clone https://github.com/yourusername/snake-dqn-multi-agent.git
   cd snake-dqn-multi-agent
   ```

2. Install dependencies:
   ```bash
   pip install torch pygame numpy
   ```

---

## 🧠 Training the AI Agent

Train the DQN agent with:
```bash
python train.py
```

After training, the model is saved as `dqn_agent_0.pt`.

---

## 🎮 Play the Game (GUI)

Use the arrow keys to control the **human agent**. The **AI** will play as the opponent.

```bash
python play_gui.py
```

---

## 🤖 Main Simulation (No GUI)

Simulate a simple console-based game between agents:

```bash
python main.py
```

---

## 🧪 Customize

- You can adjust `GRID_SIZE`, `EPISODES`, `BATCH_SIZE` in `train.py`.
- You can easily plug in other agent strategies.

---

## 📸 Demo

> Add screenshots or GIFs of your gameplay here!

---

## 📚 Concepts Used

- Deep Q-Learning
- Experience Replay
- Multi-Agent Coordination
- Pygame GUI
- Environment Design (like OpenAI Gym)

---

## 🧑‍🎓 Author

**Your Name**  
B.Sc. Data Science, 3rd Year  
📧 your.email@example.com

---

## 📝 License

This project is licensed under the MIT License.

---
