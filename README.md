# Local Reinforcement Learning Studio

Train and compare simulated agents on Windows x64. The portable archive contains a CPU runtime. Extract into a short writable folder and run LocalReinforcementLearningStudio.exe. Use **Exit studio** to close the server.

![GridWorld editor](studio.png)

## Walkthrough

Paint a start, goal and obstacles, then select Train agent. Inspect the greedy arrows, visits and Q values. Play an independent evaluation episode. Try a positive cell next to the start and watch for repeated collection instead of reaching the goal. Change the environment to CartPole to train PPO. History restores settings and replays saved episodes. Load an experiment's ID into Resume policy ID to initialize another run from its best checkpoint. The new budget is additional. Optimizers, exploration schedules and replay buffers restart.

## Training architecture

```mermaid
flowchart LR
 A[Validate environment] --> B[Interact on CPU]
 B --> C[Update values or neural policy]
 C --> B
 C --> D[Three validation episodes]
 D --> E[Save best policy]
 E --> F[Reload and evaluate on separate seeds]
 F --> G[Canvas replay and metrics]
```

GridWorld uses a discrete cell index, four moves and configurable entry rewards. Walls leave the agent in place. Reachability is checked before training. FrozenLake and CliffWalking are discrete alternatives. Q-Learning bootstraps from the maximum next action value. SARSA bootstraps from the sampled next action. Both decay epsilon each episode. In DQN, decay is the fraction of training spent annealing exploration. DQN uses replay and a target network. PPO uses clipped policy updates. A2C uses a synchronous advantage actor-critic. These Stable-Baselines3 methods use two hidden layers and discrete actions. CartPole, Acrobot and MountainCar have continuous observations. No SAC or Pendulum in this release.

Each run uses up to 100,000 steps with a cooperative deadline. Select a frequency allowing at most 100 checks. The callback stops at the requested step, so an unfinished rollout can be discarded. Validation uses seeds 2000000–2000002. Final evaluation defaults to deterministic actions on seeds 100–107. Random actions use the same episode seeds. CartPole success means reaching the configured horizon. GridWorld success requires the goal. Replay uses recorded evaluation transitions, including the latest validation trajectory during training. No agent controls the desktop.

## Measurements

Windows 11 Pro, i7-12700H, CPU, three training seeds and eight final evaluation episodes per seed. Mean reward by training seed is below. CartPole awards one point per step, so reward equals length. Grid policies reached the goal in nine moves. Comparison is meaningful within an environment and budget. No claim of convergence.

Environment | Steps | Agent | 7 | 19 | 42 | Random
---|---:|---|---:|---:|---:|---:
GridWorld | 4000 | Q-Learning | 9.6 | 9.6 | 9.6 | −5.7875
GridWorld | 4000 | SARSA | 9.6 | 9.6 | 9.6 | −5.7875
CartPole | 4096 | DQN | 150.5 | 99.625 | 127.75 | 31.25
CartPole | 4096 | PPO | 223.5 | 500 | 413.875 | 31.25
CartPole | 4096 | A2C | 95.875 | 42.5 | 316 | 31.25

[Recorded histories and per-episode measurements](measurements.json) include timings and configuration. Timing includes periodic evaluation. High variability is visible even with the same step budget.

![Policy replay and training curves](results.png)

## Exports and development

Each runs subdirectory contains environment and configuration JSON, evaluation paths, training CSV, and either Q-table JSON or Safetensors policy weights. Long runs retain a rolling window of up to 2500 training episodes. Only resume files created by this application. Use example.json in the grid loader. Trial lists accept up to six objects with lr, gamma, epsilon, network or seed overrides.

Use Python 3.12 with requirements.txt and the PyTorch CPU extra wheel index. Run python test.py for the 15 reference runs. For packaging use the CPython x64 embedded runtime with site enabled, Lib/site-packages and .. on python312._pth. Install dependencies into this runtime and run .\build.ps1 -Runtime .\rt with the .NET Framework C# compiler.

![CartPole replay](cartpole.png)
