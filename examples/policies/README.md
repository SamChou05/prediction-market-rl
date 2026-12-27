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

### Why did the lead reverse on the final step?

Open a single market from that comparison. The page is self-contained.

```bash
uv run --locked pmrl inspect --model examples/policies/ppo.json \
  --model examples/policies/ppo-innovation.json --seed 1200000 --out runs/compare.html
```

![Two PPO strategies compared at decision 34](../../docs/comparison.png)

At decision 34, the agent trained with the innovation adjustment leads by
4¢. Move to decision 59. How much of a lead does it have now? Before
moving to 60, predict what a YES payout would do to both accounts.
Remember that one more order may fill before settlement.

<details>
<summary>Reconcile the last two decisions</summary>

At step 59, ordinary PPO holds two shares and has 14¢ in marked equity.
The innovation-trained policy holds zero shares and has 19¢. Both choose
wide quotes on the last step. Each sells one share, earning 2¢ above the
54¢ midpoint. Immediately before settlement the policies have 16¢ and 21¢
in marked equity. Their respective positions are now +1 and −1.

YES wins. Ordinary PPO gains another 46¢ and ends at **+62¢**. The other
policy loses 46¢ and ends at **−25¢**. A 5¢ lead became an 87¢ deficit.
The direction of one settlement dominates this path. Compare this result
with the 250-episode means and the [five-seed report](../../results/rewards.md)
before ranking the policies.

</details>
