import sys, time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "common"))

import numpy as np, torch, torch.nn as nn, matplotlib.pyplot as plt
from torch.nn.utils import parameters_to_vector as to_vec, vector_to_parameters as to_net
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from common import CarEnv, run

torch.manual_seed(0)
torch.set_num_threads(1)
env = CarEnv()

policy = nn.Sequential(nn.Linear(7, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(),
                       nn.Linear(32, 2), nn.Tanh())

def act(obs):
    with torch.no_grad():
        return policy(torch.from_numpy(obs)).numpy()

def evaluate(fn):
    return np.mean([run(env, fn, s)[0] for s in range(100, 105)])

# Evolution Strategy
rng = np.random.default_rng(0)
theta = to_vec(policy.parameters()).detach()
POP, ELITE, SIGMA, GENS = 32, 8, 0.1, 40
w = np.log(ELITE + 0.5) - np.log(np.arange(1, ELITE + 1))
w = torch.tensor(w / w.sum(), dtype=torch.float32)
es_x, es_y, steps, start = [], [], 0, time.time()

for gen in range(GENS):
    noise = torch.from_numpy(rng.standard_normal((POP, len(theta)))).float()
    fitness = []
    for eps in noise:
        to_net(theta + SIGMA * eps, policy.parameters())
        results = [run(env, act, gen * 2 + k) for k in range(2)]
        fitness.append(np.mean([r[0] for r in results]))
        steps += sum(r[1] for r in results)
    best = np.argsort(fitness)[::-1][:ELITE].copy()
    theta = theta + SIGMA * (w @ noise[best])
    to_net(theta, policy.parameters())
    es_x.append(steps)
    es_y.append(evaluate(act))
    print(f"ES gen {gen}: steps {steps}, reward {es_y[-1]:.1f}")

es_time = time.time() - start
torch.save(policy.state_dict(), "es_policy.pt")

# PPO
class Log(BaseCallback):
    def __init__(self):
        super().__init__()
        self.x, self.y = [], []

    def _on_step(self):
        if self.num_timesteps % 5000 == 0:
            self.x.append(self.num_timesteps)
            self.y.append(evaluate(lambda o: self.model.predict(o, deterministic=True)[0]))
            print(f"PPO steps {self.num_timesteps}: reward {self.y[-1]:.1f}")
        return True

log, start = Log(), time.time()
model = PPO("MlpPolicy", CarEnv(), seed=0, device="cpu")
model.learn(200_000, callback=log)
ppo_time = time.time() - start
model.save("ppo_car")

print(f"Training time: ES {es_time:.0f}s, PPO {ppo_time:.0f}s")
plt.plot(es_x, es_y, label="ES")
plt.plot(log.x, log.y, label="PPO")
plt.xlabel("Environment steps"); plt.ylabel("Evaluation reward"); plt.legend()
plt.savefig("es_vs_ppo.png")