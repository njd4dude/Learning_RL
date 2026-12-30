# Learning reinforcement learning

My work through the [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course). I turned each unit's notebook into a small Python project with commands to train, evaluate and record the agent, then ran experiments beyond the course.

| Unit | Algorithm | Environments |
| --- | --- | --- |
| [1. Lunar Lander](unit1_lunar_lander) | PPO, DQN | LunarLander |
| [2. Q-learning](unit2_q_learning) | Tabular Q-learning | FrozenLake, Taxi |
| [3. Space Invaders](unit3_space_invaders) | DQN | Atari Space Invaders |
| [4. Policy gradients](unit4_reinforce) | REINFORCE in PyTorch, PPO | CartPole, Pixelcopter |

## Experiments

**Which DQN settings matter on Space Invaders?** I trained five configurations with two seeds each, for 1M steps per run. The standard Atari settings won on both seeds, with a training reward of about 630. A random agent scores about 150. A 10x higher learning rate was unstable, and a 10x lower one was too slow. [Full findings](unit3_space_invaders/experiments/findings_2026-10-27.txt)

**Can tuning beat more training on Pixelcopter?** I searched 32 sets of PPO settings with Optuna and retested the best over 300 new episodes. The top one averaged 278 after 2M steps, against 181 for the original settings after 5M. Each was trained only once, so part of that gap may be luck. [Details](unit4_reinforce/README.md#ppo-results)

**Can REINFORCE learn from pixels?** Unit 4 also has a CNN version of Pixelcopter that sees the last four frames, and a tool that makes videos of what the network sees.

## Running it

Each unit has its own requirements and README:

```bash
cd unit4_reinforce
pip install -r requirements.txt
python main.py train
python main.py evaluate
```

## Where I took it next

- [highwayRL](https://github.com/njd4dude/highwayRL): RL and planning for highway driving
- [CraftGround](https://github.com/njd4dude/CraftGround): Minecraft agents that chop trees from pixels
