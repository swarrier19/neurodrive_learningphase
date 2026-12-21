# Neurodrive Learning phase

Completed: Common Task, Role 1 (AI & ML), Role 2 (3D Game Dev & Networking)

Setup: `pip install gymnasium numpy matplotlib ursina torch stable-baselines3`

---

## Common Task (folder: `common/`)

Run: `python common.py`

| Requirement | Done as |
|---|---|
| Custom Gymnasium 2D car environment | Closed-loop track |
| Observation | 5 ray distances, speed, previous steering |
| Action | Steering and throttle (continuous) |
| Reward | Progress along track, -10 for leaving the road |
| Seeded resets | `reset(seed=...)` gives the same start |
| Random agent, 10 episodes | Average reward 10.36, average length 154.7 |
| Simple agent with plot | Hill climbing, best reward 786.1 (`reward.png`) |

---

## Role 1: AI & ML (folder: `ai_ml/`)

Run: `python train.py`, then `python es_to_ppo.py`

| Requirement | Done as |
|---|---|
| PyTorch policy | 7 inputs, two layers of 32, 2 outputs |
| Evolution Strategy by hand | Population 32, top 8 weighted update, 40 generations |
| PPO agent | Stable-Baselines3, 200,000 steps |
| ES vs PPO curves | `es_vs_ppo.png` |

| Method | Env steps | Final reward | Training time |
|---|---|---|---|
| ES | 636,700 | 784.8 | 242 s |
| PPO | 200,000 | 790.6 | 488 s |

Bonus, PPO initialised with ES policy (`es_to_ppo.png`):

| Method | Reward at step 0 | Reward at step 100,000 |
|---|---|---|
| PPO from scratch | 0.0 | 730.8 |
| ES to PPO | 785.6 | 788.9 |

The ES to PPO head start excludes the ES steps needed beforehand. Results use one training seed.

---

## Role 2: 3D Game Dev & Networking (folder: `game_dev/`)

Run: `python server.py`, then `python game.py` in two more terminals. WASD to drive, R to restart.

| Requirement | Done as |
|---|---|
| 3D scene with drivable car | Ursina |
| Third-person chase camera | Follows the car |
| Obstacles with collisions | Blocks and boundary walls |
| Health bar and timer | On screen |
| TCP server and two clients | Positions and speeds sent as JSON |
| Non-blocking game loop | Threads and queues |
| Client disconnect | Server keeps running |
| Round-trip time | About 0.5 to 0.8 ms (localhost) |
| Bonus | Minimap |