import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "common"))

import numpy as np, torch, matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from common import CarEnv, run

torch.set_num_threads(1)
env = CarEnv()

class Log(BaseCallback):
    def __init__(self):
        super().__init__()
        self.x, self.y = [], []

    def record(self, model, steps):
        fn = lambda o: model.predict(o, deterministic=True)[0]
        self.x.append(steps)
        self.y.append(np.mean([run(env, fn, s)[0] for s in range(100, 105)]))
        print(f"  steps {steps}: reward {self.y[-1]:.1f}")

    def _on_step(self):
        if self.num_timesteps % 5000 == 0:
            self.record(self.model, self.num_timesteps)
        return True

for name, pretrained in [("PPO scratch", False), ("ES to PPO", True)]:
    print(name)
    model = PPO("MlpPolicy", CarEnv(), seed=0, device="cpu",
                policy_kwargs=dict(net_arch=dict(pi=[32, 32], vf=[64, 64]), log_std_init=-1.5))
    if pretrained:
        es = torch.load("es_policy.pt")
        p = model.policy
        layers = [p.mlp_extractor.policy_net[0], p.mlp_extractor.policy_net[2], p.action_net]
        with torch.no_grad():
            for layer, i in zip(layers, (0, 2, 4)):
                layer.weight.copy_(es[f"{i}.weight"])
                layer.bias.copy_(es[f"{i}.bias"])
    log = Log()
    log.record(model, 0)
    model.learn(100_000, callback=log)
    plt.plot(log.x, log.y, label=name)

plt.xlabel("PPO environment steps"); plt.ylabel("Evaluation reward"); plt.legend()
plt.savefig("es_to_ppo.png")