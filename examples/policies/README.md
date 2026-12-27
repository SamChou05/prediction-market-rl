# Try all three algorithms without training

The three original JSON policies come from the first study. They use the
standard environment, binary training reward, 1,048,576 transitions and
training seed 11, the first seed in the protocol. The DQN model uses the
corrected exploration stream. These examples let you inspect a single fit.
The main comparison averages across five seeds.

From the project root with the basic environment installed, run the following.

```bash
uv run --locked pmrl evaluate --model examples/policies/q.json \
  --model examples/policies/dqn.json --model examples/policies/ppo.json \
  --episodes 250 --start-seed 1200000
uv run --locked pmrl inspect --model examples/policies/ppo.json \
  --seed 1200000 --out runs/ppo-episode.html
```

Try switching the model to `dqn.json` while keeping the same scenario seed.
Save a separate output file. Why does the neural policy choose to trade on
one side of the book at certain times? Distinguish the order it requests
from what the inventory limit allows.

[Reproduce the training and full comparison](../../docs/study-method.md).

## Compare two ways of training PPO

The additional `ppo-innovation.json` checkpoint comes from the
[training reward study](../../results/rewards.md). It uses the same budget
and seed as `ppo.json`. Only the training reward changed. Evaluate both
on the same simulated paths with ordinary 0 or 1 settlement.

```bash
uv run --locked pmrl evaluate --model examples/policies/ppo.json \
  --model examples/policies/ppo-innovation.json --episodes 250 --start-seed 1200000
```

Check the difference between mean P&L and mean reward for each model.
Which one paid the larger inventory penalty? Look at the tail losses before
deciding whether you prefer a policy. This exercise describes one pair of fits.
