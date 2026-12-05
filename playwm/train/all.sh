#!/bin/bash
# Train PlayWM from scratch: every stage in order, each reading the run directory's earlier outputs.
#   bash playwm/train/all.sh runs/playwm      # DEV=cuda by default; a rerun resumes the long stages from their last save
# The result loads with playwm.load(device, weights_dir="runs/playwm") (encoder.pt, world.pt, critic.pt, proposer.pt).
#
# Times are measured on the run that produced the shipped weights. Several stages shared their card with other jobs,
# as noted. GPU memory: the world model peaked at 39.2 GiB (its bf16 map cache is 31.8 GB), the critic's uint8 map
# cache is 15.9 GB; every other stage ran on 24 GB cards.
set -euo pipefail
OUT=${1:?usage: all.sh RUN_DIR}
DEV=${DEV:-cuda}
PLAY=${PLAY:-$OUT/play.pt}
mkdir -p "$OUT"

# 0. Play data: 2,000 episodes x 200 steps of goal-free play (jepa_dojo). 39.6 s on a CPU.
#    On a CPU with the reference torch / Warp builds it matches the original play data (digest 8d3a37dad7a5).
[ -f "$PLAY" ] || python -m jepa_dojo.pusht_pro.play --out "$PLAY"

# 1. Encoder, trained end to end by a steps-to-goal value: 375k steps, batch 256. 0 -> 150k on an A100 at 31 ms/step
#    (~2 h), then 150k -> 375k on an RTX 3090 at ~50 ms/step (3 h 10 min).
python -m playwm.train.encoder --play "$PLAY" --out "$OUT" --device "$DEV"

# 2. Value on the frozen encoder's phi (computes and caches the play phi table): 1M steps, batch 1024. RTX 4090 at
#    1.82 ms/step with three such trainings sharing the card: 1M steps in 30.4 min.
python -m playwm.train.phi_value --play "$PLAY" --out "$OUT" --device "$DEV"

# 3. Proposer (advantage-weighted regression on play): 100k steps, batch 1024. 272 s on an RTX 4090.
python -m playwm.train.proposer --play "$PLAY" --out "$OUT" --device "$DEV"

# 4. Practice: 9 rounds x 1,000 attempts x 200 steps, with the collectors' phi models and cost values trained between
#    rounds. GPU time, measured per piece: phi model on play 100k steps 3,000 s (RTX 4090, card shared); fine-tunes
#    30k steps 932 / 618 / 617 s (RTX 4090); a round of 1,000 attempts 131 s (RTX 4090; 258 s for round 1's first
#    900), 222 s (A40), 124-143 s (A100); cost values 300k steps at 1.3 ms/step (RTX 4090) and 11.1 min (A100).
#    About 2.1 GPU-hours (7,630 s) in all.
python -m playwm.train.practice --play "$PLAY" --out "$OUT" --device "$DEV"

# 5. World model on the encoder's maps: 54k steps, batch 1024, 48 channels. A40 at 160.6 ms/step, peak 39.2 GiB;
#    ~2.4 h of training in three resumed legs (the last one 40k -> 54k).
python -m playwm.train.world --play "$PLAY" --out "$OUT" --device "$DEV"

# 6. Critic on [map(s), map(g)]: 300k steps, batch 1024. RTX 5090 at 21.5 ms/step while a second map critic trained
#    on the same card (3,294 s of training); the same recipe alone on an A100-40GB: 13.7 ms/step, about 80 min in
#    two legs (a later retrain with another seed).
python -m playwm.train.critic --play "$PLAY" --out "$OUT" --device "$DEV"

python -c "import playwm, sys; playwm.load('$DEV', weights_dir=sys.argv[1]); print('loaded', sys.argv[1])" "$OUT"
