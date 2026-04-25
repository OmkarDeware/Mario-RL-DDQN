import torch
import torch.nn as nn
import torch.optim as optim
import random

from model import MarioNet
from replay_buffer import ReplayBuffer

class MarioAgent:
    def __init__(self, state_dim, action_dim):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.net = MarioNet(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.net.online.parameters(), lr=1e-4)
        self.memory = ReplayBuffer(10000)

        self.gamma = 0.99
        self.batch_size = 32

        self.epsilon = 1.0
        self.epsilon_decay = 0.999
        self.epsilon_min = 0.1

        self.action_dim = action_dim

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        q_values = self.net(state, model="online")
        return torch.argmax(q_values).item()

    def learn(self):
        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        states = torch.FloatTensor(list(states)).to(self.device)
        next_states = torch.FloatTensor(list(next_states)).to(self.device)
        actions = torch.LongTensor(list(actions)).to(self.device)
        rewards = torch.FloatTensor(list(rewards)).to(self.device)
        dones = torch.FloatTensor(list(dones)).to(self.device)

        q_values = self.net(states, "online")
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze()

        next_actions = torch.argmax(self.net(next_states, "online"), dim=1)
        next_q = self.net(next_states, "target").gather(1, next_actions.unsqueeze(1)).squeeze()

        target_q = rewards + (1 - dones) * self.gamma * next_q

        loss = nn.MSELoss()(current_q, target_q.detach())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def update_target(self):
        self.net.target.load_state_dict(self.net.online.state_dict())
