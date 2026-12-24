# vial-to-rack

Training a robot arm to pick a test tube from a tray and place it in a rack —
collected in simulation, trained with imitation + RL, deployed to real hardware.

Prep project for NVIDIA robotics internship applications.

## Planned pipeline

1. Scene + task in Isaac Sim / Isaac Lab (SO-101 arm)
2. Teleoperated demos recorded in LeRobot format
3. Domain randomization (mass, friction, lighting, sensor noise, action delay)
4. Imitation learning: ACT baseline, then GR00T N1.6 post-training
5. RL refinement with PPO in Isaac Lab
6. Sim2real: ONNX + TensorRT, served from a ROS 2 node

## Status

| Phase | State |
|---|---|
| Foundations (PyTorch, C++) | done |
| Reinforcement learning to PPO | in progress |
| ROS 2 | not started |
| Isaac Sim / Isaac Lab scene | not started |
| Demo collection | not started |
| GR00T post-training | not started |
| Sim2real | not started |

## Results

| Policy | Sim success | Real success |
|---|---|---|
| ACT, no randomization | - | - |
| ACT + domain randomization | - | - |
| GR00T N1.6 post-trained | - | - |
| GR00T + PPO refinement | - | - |

## Contents

### `foundations/`

`mlp_policy.py` — 4->2 MLP policy trained on CartPole-v1 with REINFORCE.
Reaches score 500 by episode 460. `test_policy.py` evaluates the saved
checkpoint greedily: 418.9 average over 10 episodes.

### `foundations/cpp/`

`pid.cpp` — PID controller on a pure-integrator plant. With
kp=2.0, ki=0.0, kd=0.0 it reaches 9.74 of a 10.0 setpoint by step 180
with no overshoot; adding integral gain causes windup and overshoot.


## Environment

Ubuntu 24.04 (WSL2), Python 3.11, PyTorch 2.16 + CUDA 13.2, RTX 4060 8GB.
EOF