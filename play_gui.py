import pygame
import sys
from snake_env import SnakeEnv
from agents.dqn_agent import DQNAgent
import torch
import random

# Initialize pygame
pygame.init()

# Window size (smaller and equalized)
WIDTH, HEIGHT = 600, 600

# Game grid
GRID_SIZE = (10, 10)
CELL_SIZE = int(min(WIDTH // GRID_SIZE[1], HEIGHT // GRID_SIZE[0]) * 0.7)

# Game window (windowed mode)
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("🐍 Multi-Agent Snake")

# Assets
snake_head_img = pygame.image.load("C:/Users/Pawan/Desktop/multi_agent_snake/assets/snake_head.png")
snake_body_img = pygame.image.load("C:/Users/Pawan/Desktop/multi_agent_snake/assets/snake_body.png")
food_img = pygame.image.load("C:/Users/Pawan/Desktop/multi_agent_snake/assets/snake_food.png")
background_img = pygame.image.load("C:/Users/Pawan/Desktop/multi_agent_snake/assets/snake_background.png")

snake_head_img = pygame.transform.scale(snake_head_img, (CELL_SIZE, CELL_SIZE))
snake_body_img = pygame.transform.scale(snake_body_img, (CELL_SIZE, CELL_SIZE))
food_img = pygame.transform.scale(food_img, (CELL_SIZE, CELL_SIZE))
background_img = pygame.transform.scale(background_img, (WIDTH, HEIGHT))

# Fonts
font = pygame.font.SysFont(None, 48)
small_font = pygame.font.SysFont(None, 32)

# Speed configuration
snake_speed = 10

mode = "agent"
def mode_selection():
    global mode, snake_speed
    menu_running = True

    while menu_running:
        screen.blit(background_img, (0, 0))
        title = font.render("Choose Mode", True, (255, 255, 255))
        agent_btn = small_font.render("1. Agent Mode", True, (0, 255, 0))
        human_btn = small_font.render("2. Human Mode", True, (0, 200, 255))
        speed_info = small_font.render(f"UP/DOWN to set speed: {snake_speed}", True, (255, 255, 0))
        proceed = small_font.render("ENTER = Start | ESC = Exit", True, (255, 255, 255))

        screen.blit(title, ((WIDTH - title.get_width()) // 2, HEIGHT // 4))
        screen.blit(agent_btn, ((WIDTH - agent_btn.get_width()) // 2, HEIGHT // 2 - 40))
        screen.blit(human_btn, ((WIDTH - human_btn.get_width()) // 2, HEIGHT // 2))
        screen.blit(speed_info, ((WIDTH - speed_info.get_width()) // 2, HEIGHT // 2 + 40))
        screen.blit(proceed, ((WIDTH - proceed.get_width()) // 2, HEIGHT // 2 + 100))
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1:
                    mode = "agent"
                elif event.key == pygame.K_2:
                    mode = "human"
                elif event.key == pygame.K_UP:
                    snake_speed = min(snake_speed + 1, 30)
                elif event.key == pygame.K_DOWN:
                    snake_speed = max(snake_speed - 1, 1)
                elif event.key == pygame.K_RETURN:
                    return
                elif event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

mode_selection()
env = SnakeEnv(grid_size=GRID_SIZE, n_agents=1)
agent = DQNAgent(agent_id=0, state_shape=GRID_SIZE, action_size=4)
agent.model.load_state_dict(torch.load("dqn_agent_0.pt"))
agent.model.eval()
obs = env.reset()
game_over = False
human_action = 3
clock = pygame.time.Clock()
running = True

while running:
    screen.blit(background_img, (0, 0))
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_m:
                mode_selection()
                obs = env.reset()
                game_over = False
            elif game_over and event.key == pygame.K_r:
                obs = env.reset()
                game_over = False
            elif mode == "human":
                if event.key == pygame.K_UP:
                    human_action = 0
                elif event.key == pygame.K_DOWN:
                    human_action = 1
                elif event.key == pygame.K_LEFT:
                    human_action = 2
                elif event.key == pygame.K_RIGHT:
                    human_action = 3

    if not game_over:
        state = obs[0].flatten()
        action = agent.act(state) if mode == "agent" else human_action
        obs, rewards, dones = env.step({0: action})
        game_over = dones[0]

    elif mode == "agent":
        obs = env.reset()
        game_over = False

    for agent_id, snake in env.snakes.items():
        if not snake["alive"]:
            continue
        for i, (x, y) in enumerate(snake["positions"]):
            img = snake_head_img if i == 0 else snake_body_img
            screen.blit(img, (y * CELL_SIZE, x * CELL_SIZE))

    fx, fy = env.food
    screen.blit(food_img, (fy * CELL_SIZE, fx * CELL_SIZE))

    if game_over and mode == "human":
        text = font.render("Game Over! Press R to restart.", True, (255, 255, 255))
        screen.blit(text, ((WIDTH - text.get_width()) // 2, (HEIGHT - text.get_height()) // 2))
    else:
        info_text = small_font.render(f"Mode: {mode.upper()} | Press R to reset | Press M for menu", True, (255, 255, 255))
        screen.blit(info_text, (20, 20))

    pygame.display.flip()
    clock.tick(snake_speed)

pygame.quit()
sys.exit()
