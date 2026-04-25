import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

from agent import MarioAgent

env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
env = JoypadSpace(env, SIMPLE_MOVEMENT)

state_dim = (4, 84, 84)
action_dim = env.action_space.n

agent = MarioAgent(state_dim, action_dim)

episodes = 50

for ep in range(episodes):
    state = env.reset()[0]
    done = False
    total_reward = 0

    while not done:
        action = agent.act(state)
        next_state, reward, done, _, _ = env.step(action)

        agent.memory.push(state, action, reward, next_state, done)
        agent.learn()

        state = next_state
        total_reward += reward

    if ep % 10 == 0:
        agent.update_target()

    print(f"Episode {ep}, Reward: {total_reward}")
