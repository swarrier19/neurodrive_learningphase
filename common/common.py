import numpy as np, gymnasium as gym, matplotlib.pyplot as plt
from gymnasium import spaces

class CarEnv(gym.Env):
    HALF_W, MAX_V, RAY_MAX, DT = 5.0, 15.0, 30.0, 0.1

    def __init__(self):
        a = np.linspace(0, 2*np.pi, 200, endpoint=False)
        r = 40 + 8*np.sin(3*a) + 4*np.cos(2*a)
        self.center = np.c_[r*np.cos(a), r*np.sin(a)]
        t = np.roll(self.center, -1, 0) - np.roll(self.center, 1, 0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        n = np.c_[-t[:, 1], t[:, 0]]
        walls = [self.center + s*self.HALF_W*n for s in (1, -1)]
        self.a = np.vstack(walls)
        self.e = np.vstack([np.roll(w, -1, 0) - w for w in walls])
        seg = np.linalg.norm(np.roll(self.center, -1, 0) - self.center, axis=1)
        self.s = np.r_[0, np.cumsum(seg)[:-1]]
        self.length = seg.sum()
        self.observation_space = spaces.Box(-1, 1, (7,), np.float32)
        self.action_space = spaces.Box(-1, 1, (2,), np.float32)

    def _obs(self):
        ang = self.h + np.radians([-90, -45, 0, 45, 90])
        d = np.c_[np.cos(ang), np.sin(ang)][:, None, :]
        w, e = self.a - self.p, self.e
        den = d[..., 0]*e[:, 1] - d[..., 1]*e[:, 0]
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        t = (w[:, 0]*e[:, 1] - w[:, 1]*e[:, 0]) / den
        u = (w[:, 0]*d[..., 1] - w[:, 1]*d[..., 0]) / den
        hit = np.where((t >= 0) & (u >= 0) & (u <= 1), t, self.RAY_MAX)
        rays = np.minimum(hit.min(1), self.RAY_MAX) / self.RAY_MAX
        return np.r_[rays, self.v/self.MAX_V, self.steer].astype(np.float32)

    def _nearest(self):
        d = np.linalg.norm(self.center - self.p, axis=1)
        i = d.argmin()
        return i, d[i]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        i = self.np_random.integers(200)
        nxt = self.center[(i+1) % 200] - self.center[i]
        self.h = np.arctan2(nxt[1], nxt[0]) + self.np_random.uniform(-0.1, 0.1)
        self.p = self.center[i].copy()
        self.v = self.steer = 0.0
        self.i, self.t = i, 0
        return self._obs(), {}

    def step(self, action):
        steer, throttle = np.clip(action, -1, 1)
        self.steer = float(steer)
        self.v = float(np.clip(self.v + (8*throttle - 0.2*self.v)*self.DT, 0, self.MAX_V))
        self.h += self.v/2.5*np.tan(0.5*steer)*self.DT
        self.p += self.v*self.DT*np.array([np.cos(self.h), np.sin(self.h)])
        i, dist = self._nearest()
        L = self.length
        reward = (self.s[i] - self.s[self.i] + L/2) % L - L/2
        self.i, self.t = i, self.t + 1
        crashed = bool(dist > self.HALF_W - 1)
        if crashed:
            reward -= 10
        return self._obs(), float(reward), crashed, self.t >= 500, {}

def run(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    total, steps, done = 0, 0, False
    while not done:
        obs, r, term, trunc, _ = env.step(policy(obs))
        total, steps, done = total + r, steps + 1, term or trunc
    return total, steps

if __name__ == "__main__":
    env = CarEnv()
    env.action_space.seed(0)
    res = [run(env, lambda o: env.action_space.sample(), s) for s in range(10)]
    print("Random: avg reward %.2f, avg length %.1f" % tuple(np.mean(res, 0)))

    def score(w):
        pol = lambda o: np.tanh(w[:, :7] @ o + w[:, 7])
        return np.mean([run(env, pol, s)[0] for s in range(3)])

    rng = np.random.default_rng(0)
    best = np.zeros((2, 8))
    best_score, history = score(best), []
    for it in range(300):
        cand = best + 0.5*rng.standard_normal(best.shape)
        s = score(cand)
        if s > best_score:
            best, best_score = cand, s
        history.append(best_score)
        if it % 25 == 0:
            print(it, round(best_score, 1))
    np.save("best.npy", best)
    plt.plot(history)
    plt.xlabel("Iteration"); plt.ylabel("Best reward")
    plt.savefig("reward.png")