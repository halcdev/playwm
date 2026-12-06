<p align="center"><img src="assets/hero.png" alt="PlayWM" width="100%"></p>

# PlayWM

PlayWM is a JEPA world model that learns [Push-T Pro](https://haddyalchaer.com/pusht-pro) with no expert demonstrations and no task reward, trained on goal-free play and then on 9 rounds of its own practice attempts. It plans the way other JEPA world models do, by imagining candidate action sequences in latent space and executing the best one, except that it scores each imagined future with a learned critic that estimates the number of steps left to the goal, instead of the distance between two embeddings. From camera images and one goal image, with the T, the pusher and the goal placed at random anywhere on the table, it solves 485 of the 500 Push-T Pro test tasks I kept sealed (97%), and 478 of the 500 tasks in the public test set that anyone can rerun with the [JEPA Dojo](https://github.com/halcdev/jepa-dojo) grader.

[The PlayWM writeup](https://haddyalchaer.com/playwm) shows how it all came together. This repo has the model code, the trained weights (36 MB) and the code that trains every stage from scratch.

## Results

A task counts as solved when the block's centre of mass stays within 20 px and 20° of the goal on the 512 px table for 10 steps in a row, within 300 steps, wherever the pusher ends up. The sealed test is 500 tasks I kept out of all development, and the public test is JEPA Dojo's own 500-task test split.

| Method | Trained on | Sealed test (Wilson 95% CI) | Public test (Wilson 95% CI) |
|---|---|---|---|
| LeWM recipe | 1,600 expert demos | 0 / 500 (0 to 0.8%) | |
| Goal-conditioned behaviour cloning, 3 seeds | 1,600 expert demos | 43 to 48 / 500 (6.4 to 12.5%) | |
| Goal-conditioned behaviour cloning | play | 14 / 500 (1.7 to 4.6%) | |
| Lookup and replay of the nearest play segment, from the true state | play | 3 / 500 (0.2 to 1.7%) | |
| PlayWM's proposer alone, no world model | play | 3 / 500 (0.2 to 1.7%) | |
| **PlayWM** | play, then its own practice | **485 / 500** (95.1 to 98.2%) | **478 / 500** (93.4 to 97.1%) |
| PlayWM with the real simulator in place of its world model | play, then its own practice | 485 / 500 (95.1 to 98.2%) | |

The public-test number is the Quick start command below, run with this repo on one A100. The physics is chaotic, so a single task can come out differently on another GPU model, and the original research code with the same weights and grader solves the same 478 on an A100 and solved 481 on an RTX PRO 6000. With the second planner seed PlayWM solves 485 of the sealed tasks and 476 of the public ones, and critics retrained with two more training seeds, everything else unchanged, solved 489 and 482 of the sealed tasks. The real-simulator row keeps the critic, the proposals and the planner seed and plays every candidate out in the simulator, and with the second planner seed it solves 481, so on this task swapping in exact physics does not raise the score. For scale, LeWM's paper reports 96% on the standard Push-T evaluation, whose goals are taken from the expert demonstrations it trains on.

## Quick start

```bash
git clone https://github.com/halcdev/playwm && cd playwm
pip install -e .
python -m jepa_dojo.pusht_pro.grade --policy playwm.policy --split test
```

The grader runs PlayWM in its own process on the 500 public test tasks and prints one JSON result, with the fraction solved, its 95% interval, a breakdown by distance, turn and closeness to a wall, and `"privileged": []`, which confirms that the policy's process imported none of the benchmark's internals, such as the simulator, the task sampler or the renderer. On one A100 the 500 tasks take 10 to 13 minutes, or 1.2 to 1.6 GPU-seconds per task, and one run peaks under 8 GB of GPU memory. The first run on a new GPU also compiles the Warp kernels, which takes a few minutes once. Add `--policy-arg '{"seed": "bed2b"}'` for the second planner seed, `--policy-arg '{"N": 256}'` for fewer candidates per replan on a smaller card, and `--split dev` to tune on the development set instead.

You need an NVIDIA GPU, Python 3.10 or later and PyTorch 2.1 or later with CUDA, and `pip` installs JEPA Dojo and NVIDIA Warp with the package. The default `warp-lang` wheel needs an NVIDIA driver from the R580 series or newer (`nvidia-smi` shows CUDA 13), and with an older driver you install Warp's CUDA 12 build instead.

```bash
pip install "warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl"
```

The tests run on a CPU in about two minutes with `pip install -e ".[test]"` and `pytest`.

## Using the model in Python

```python
import playwm
model = playwm.load("cuda")                       # encoder, world model, critic, proposer (float32 weights)
M, phi = model.encode(images)                     # uint8 torch [B, 224, 224, 3] -> maps [B, 32, 16, 16], phi [B, 512]
M_next = model.predict(M_prev, M, action)         # action [B, 2] in [-1, 1], M_prev = M at the first step
steps = model.cost(M_next, M_goal)                # predicted steps from M_next to M_goal
planner = model.planner(n_envs=B)                 # reset(goal_images), then act(images) -> float32 [B, 2] on the CPU
```

## How it works

The encoder is a small convolutional network (an Impala CNN) that shrinks each 224 px frame to 128 px and turns it into a feature map `M` of 32 × 16 × 16, a grid that keeps where each part of the scene sits on the table. A learned projection of that grid, a linear layer and a LayerNorm, gives a 512-D vector `phi`. The world model and the critic work on the map, and the proposer reads `phi`.

The world model predicts the next feature map from the last two and an action, with a residual convolutional network and no decoder, so it never produces pixels. The critic reads the current map and the goal map stacked as channels and estimates the number of steps between them. It was trained offline with goal-conditioned implicit V-learning (GCIVL, from OGBench), with hindsight goals, a reward of −1 per step and no task reward, and its discounted value is converted back to steps. The proposer is a goal-conditioned policy on `[phi_prev, phi_cur, phi_goal]`, trained on play by advantage-weighted regression with an earlier steps-to-goal value on `phi` as the advantage.

At every replan the planner rolls 1,024 candidate sequences of 10 actions forward in the world model. At each imagined step the proposer suggests an action from the imagined state, every candidate but the first adds its own noise to it, and at the end the critic prices each imagined map against the goal map. The planner executes the 10 actions of the candidate with the fewest steps left, encodes the new frame and plans again, for at most 300 steps.

| Part | Input | Output | Parameters |
|---|---|---|---|
| Encoder | 128 px frame | map 32 × 16 × 16, `phi` 512-D | 4.29M |
| World model | two maps and an action | next map | 0.17M |
| Critic | state map and goal map | steps to the goal | 3.22M |
| Proposer | `phi` of the last two frames and of the goal | an action in [-1, 1]² | 1.31M |

The encoder was trained through an earlier steps-to-goal critic's temporal-difference loss on play frames and then frozen, and the world model and the final critic were trained on top of it. I trained it this way because the encoder of LeWM's recipe trained on the same play data barely registers the T turning in place, and a critic trained on that encoder solved 31 of the 190 development tasks that a planner with the true simulator solves. Destrade et al. shape a JEPA encoder with a goal-conditioned value of the same kind, and they found that adding the prediction loss back made planning worse or no better.

## Train it yourself

```bash
bash playwm/train/all.sh runs/playwm
```

`all.sh` runs every stage in order on one device (`DEV=cuda` by default), each stage reading the earlier ones' outputs from the run directory, and a rerun resumes the long stages from their last save. Each stage also runs on its own as `python -m playwm.train.<stage>`, in the order listed in `all.sh`, and the trained model loads with `playwm.load("cuda", weights_dir="runs/playwm")`. The times below are what each stage took when it trained the shipped weights.

| Stage | Length | Time |
|---|---|---|
| 0. Play data, 2,000 episodes of 200 steps | | 39.6 s on a CPU |
| 1. Encoder | 375k steps, batch 256 | about 2 h on an A100 to step 150k, then 3 h 10 min on an RTX 3090 |
| 2. Value on `phi` (used by stages 3 and 4, not shipped) | 1M steps, batch 1024 | 30.4 min on an RTX 4090 shared with two other trainings |
| 3. Proposer | 100k steps, batch 1024 | 272 s on an RTX 4090 shared with other jobs |
| 4. Practice, 9 rounds of 1,000 attempts of 200 steps | | about 2.1 GPU-hours on RTX 4090, A40 and A100 cards |
| 5. World model | 54k steps, batch 1024 | about 2.4 h on A40s, peak 39.2 GiB |
| 6. Critic | 300k steps, batch 1024 | 3,294 s on an RTX 5090 shared with a second critic |

The world model holds every training frame's feature map in GPU memory, so it needs a card with about 48 GB, and since `all.sh` runs every stage on one device that is the card for the whole run. The critic's map cache takes 15.9 GB, and every other stage fits on a 24 GB card. The default step counts reproduce the shipped weights, which are the encoder at step 375,000 of a run planned for 500,000 that hit its time budget and the world model at step 54,000 of a run planned for 80,000 that I stopped by hand, and since the learning rates are constant those step counts are the whole schedule.

Practice collects its attempts with a planner built from the earlier stages, aimed at random tasks from Push-T Pro's task sampler on seeds of its own, and the attempts go back into training with hindsight goals only, so the goal each attempt was aimed at and whether it got there are never read. I ran each stage's training code beside the original code that trained the shipped weights, on a CPU at small size, and their first 20 training losses match exactly, as do the attempts practice collects. A test runs every stage for a few steps on synthetic data, chained through one run directory, and loads the result. I did not retrain the full model with this repo, and a run on other cards matches the shipped weights only up to GPU numerics.

## Using it on your own benchmark

PlayWM needs image trajectories with actions from any behaviour that moves things around, with no goals or rewards, then a way to run the system's own attempts at image goals for practice, and a goal image at test time. The task-specific code sits in two files. `playwm/train/data.py` loads the play set and renders frames from states through JEPA Dojo's renderer (`load_play`, `renderer`, `render_feat`, `render_planner`), so a new task replaces these with its own frames. `playwm/train/practice.py` creates the simulator, samples the practice tasks and runs the attempts in `collect` and `run`, and those are the calls to point at your own simulator or robot. A policy for a new task keeps the planner's interface, `reset(goal_images)` once per batch and `act(images)` at every step. The settings tied to Push-T Pro include the 128 px input, the 2-D actions in [-1, 1], plans of 10 steps executed 10 steps at a time, the critic's discount of 0.99 and the 300-step budget.

## Related work

PlayWM plans like the JEPA world models [DINO-WM](https://arxiv.org/abs/2411.04983) and [LeWM](https://arxiv.org/abs/2603.19312). Its critic is trained with GCIVL from [OGBench](https://arxiv.org/abs/2410.20092), and its proposer is extracted from a value the way [HIQL](https://arxiv.org/abs/2307.11949) and OGBench's value-only methods extract theirs. [Destrade et al.](https://arxiv.org/abs/2601.00844) train a JEPA encoder with a goal-conditioned value and plan with it in 2D navigation, which is the same skeleton, and [TD-MPC2](https://arxiv.org/abs/2310.16828) plans through a latent model with a learned value under a task reward. Learning from play goes back to [Lynch et al.](https://arxiv.org/abs/1903.01973), [PLDM](https://arxiv.org/abs/2502.14819) planned with a latent model learned from reward-free data in navigation, and [PlayWorld](https://arxiv.org/abs/2603.09030) learns a video world model from a robot's autonomous play. [ID-WM](https://arxiv.org/abs/2610.42146) reaches 100% on random-goal Push-T from the true state and 26% from images, with expert data and a different step budget and success rule. As far as I know, PlayWM is the first JEPA-style world model to plan Push-T from pixels to goals drawn at random over the whole table without expert demonstrations.

## Citation

```bibtex
@misc{alchaer2026playwm,
  author = {Haddy Alchaer},
  title  = {{PlayWM}: a JEPA world model that learns from play and its own practice},
  year   = {2026},
  url    = {https://github.com/halcdev/playwm}
}
```

## License

MIT.
