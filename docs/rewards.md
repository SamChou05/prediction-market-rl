# Does the payout drown out the lesson?

A maker buys a YES share for 49¢ on the last step. A new signal puts the
probability of YES at 46%. Ignore fees and inventory costs for a moment.
The trade earns **51¢** if YES wins and loses **49¢** otherwise. Its expected
gain given that signal is `0.46 × 51¢ + 0.54 × (−49¢) = −3¢`.

One lucky payout can make a poor bid look attractive. In a simulator we know
the probability law that generated the payout. We can ask whether learning
from the conditional mean helps an agent make better decisions.

## Three training rewards

All three modes use the same [market](simulator.md), actions, fills, fee
schedule and inventory costs. The default is `binary`.

| Mode | What reaches the learning update |
| --- | --- |
| `binary` | Change in marked equity minus the penalty. The final mark is the actual 0 or 1 payout. |
| `posterior` | Same until the last step. Value the final shares at the exact probability after the last signal. |
| `innovation` | Start with the posterior reward. At every step, subtract the change in probability times the position held **before** this step's fills. |

The innovation is the unpredictable change in the model's probability. A
maker who already held one share when the probability fell from 51% to 46%
experienced a 5¢ loss on that existing share. The innovation correction adds
5¢ back to the training reward. A maker who entered the interval flat and
bought at 49¢ keeps the full −3¢ learning signal from the opening example.

**Why keep the new fill exposed?** An informed taker can trade just before
the price moves against the maker. Subtracting the price change on the whole
post-fill position would remove part of this adverse selection cost.

## Try the same two decisions three times

Run this from the project root. Follow the position after each decision and
compare the reward with the marked equity in the last column.

```bash
uv run python - <<'PY'
from pmrl.rewards import REWARD_MODES, training_env
from pmrl.spec import Action, MarketConfig

cfg = MarketConfig(steps=2, arrival_rate=1)
for mode in REWARD_MODES:
    with training_env(cfg, mode) as env:
        obs, _ = env.reset(seed=2)
        for action in (Action.JOIN, Action.IDLE):
            obs, reward, done, _, info = env.step(action)
            print(mode, action.name, info["inventory"], round(reward, 5), round(info["equity"], 5))
PY
```

The first fill sells one share at 52¢. YES wins, so the short position costs
a dollar at resolution. Every ledger ends at **−48¢**. The final training
rewards differ because the three modes treat the payout and price move
differently. Only the raw binary rewards plus penalties reconcile exactly to
cash on each path.

To run an ablation, hold the algorithm, budget and seed fixed while changing
`--reward-mode` on `pmrl train` or `reward_mode=` on
[`pmrl.agents.train`](../src/pmrl/agents/__init__.py). Repeat with several
training seeds. Evaluate all frozen policies on the same held-out paths using
the ordinary binary environment. Compare net dollars, penalty, exposure at
resolution and poor outcomes as well as mean reward.

## Why the expected return stays the same

Number decisions from `t = 0` through `T − 1`. Let `p_t` be the exact YES
probability given all signals so far, before rounding to a displayed price.
Let `Y` be the outcome. Write `I_t` for shares before a fill and `I_(t+1)` for
shares after the fill, just before settlement on the last step.

```text
posterior reward  = binary reward − I_T × (Y − p_T)      on the final step only
innovation reward = posterior reward − I_t × (p_(t+1) − p_t)     on every step
```

1. Conditional on all signals and the independent order and policy draws,
   the expected payout is `p_T`. The informed taker uses the next signal,
   which is included by the end. Final inventory is known under this
   conditioning. The terminal correction therefore has mean zero.
2. Before the next signal, the expected next posterior is the current one.
   The existing position is already known. Its product with the probability
   change also has conditional mean zero.
3. Average again over the unobserved signals consistent with the public
   history. For a fixed policy that uses public observations, each correction
   has mean zero given the history and current action. Multiplying future
   corrections by fixed discount weights leaves that result unchanged. It
   holds for both a 0.99 discount and an undiscounted episode.

The timing matters. Conditioning on today's fill or the next book can change
the expected innovation because both may depend on the upcoming signal.
The displayed midpoint also rounds and clips the probability. For example,
a constant 53.3% probability can produce a 53¢ midpoint. Using 53¢ as the
terminal expectation would miss 0.3¢ per long share.

## What this experiment can establish

- For a frozen observation-only policy, replacing the payout by its conditional
  mean removes a source of return variance. The extra innovation correction
  can raise or lower variance because later actions and costs can depend on
  the price move. Neither method guarantees better training results.
- The [wrapper](../src/pmrl/rewards.py) changes only the returned training
  reward. Observations and step info remain unchanged. The exact probability
  stays private to the simulator. The adjusted reward itself can convey
  information about that probability. Feeding it back as a policy input
  would give the policy information unavailable in ordinary deployment.
- Expected returns for the same fixed policy say little about which policy a
  learning run will produce. Updates change later actions. Individual profits,
  losses and tail risk must still be measured with actual binary settlement.
  Historical books alone do not supply the exact probabilities used here.

The [tests](../tests/test_rewards.py) check the original seeded paths, the
cash ledger, the distinction between rounded prices and exact probabilities,
and the adverse selection loss for a fully informed taker.

[Read the results from 135 trained models](../results/rewards.md) or [try two frozen PPO policies](../examples/policies/README.md#compare-two-ways-of-training-ppo).
