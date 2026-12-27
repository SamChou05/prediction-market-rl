# How does a market maker choose a quote?

Start with [one hand-worked fill and two Q-updates](learn/README.md). Then inspect
a learned decision while holding the book fixed. You can use the same experiment
to investigate which features a neural policy reacts to.

## Inspect one decision

Run `uv run python` in the project directory. The following code trains the
tabular policy, saves it, and scores all seven actions on a new market. The
training budget counts **decisions**. The environment's `steps` field counts
decisions **per episode**.

```python
from pathlib import Path
from pmrl.agents import baseline, load, train
from pmrl.agents.tabular import discretize
from pmrl.env import MarketEnv
from pmrl.spec import Action, MarketConfig

config = MarketConfig(steps=60)
model = train("q", config, steps=15_360, seed=11)
path = Path("models/lesson.json")
model.save(path)
model = load(path)

env = MarketEnv(config)
obs, _ = env.reset(seed=54_321)
for position in (-1.0, -0.2, 0.0, 0.2, 1.0):
    probe = obs.copy()
    probe[2] = position
    values = model.scores(probe)
    decision = Action(model.act(probe)).name
    rule = Action(baseline("inventory").act(probe)).name
    print(position, discretize(probe), decision, rule, values.round(3))

env.close()
```

Each row poses a hypothetical question. What would the policy do if we had a
different position in that same book? This changes only the input to the policy.
The simulator's actual inventory stays flat. The scores use the
[action order](simulator.md#trace-one-episode) in `model.metadata["actions"]`.
A row of zeros can mean the training run never reached that state. It can
also mean every observed update there had zero net effect. Scores alone
cannot distinguish those cases.

Check the first row against the position limit. At −100% inventory, an `ASK`
would make a short position larger. The [quote generator](../src/pmrl/market.py)
suppresses that order. A selected action can therefore produce no working
quotes. Check actual fills and inventory changes when interpreting a decision.

Try changing only `probe[4]`, the last price move. This Q-table must give the same
answer because all last moves share one bin. The neural policies can react to
this input. Seeing a reaction does not establish that the move predicts returns.

## Controls

Pass one name to `baseline(name, seed=0)` to construct a policy. Every policy
supports `act(observation) -> int`. The shared quote generator applies the same
inventory limit to every action.

| Policy | Rule | Question for the experiment |
| --- | --- | --- |
| `idle` | Post neither side | Does a flat account stay at zero? |
| `fixed` | Join the current best bid and ask | How much does continuous quoting earn here? |
| `inventory` | Join when flat. Lean toward reducing small positions. Quote only to reduce exposure at ≥50% of the limit or ≤20% time left with inventory. | Does a simple rule control resolution risk? |
| `random` | Independently sample from all seven actions | Is selective quoting doing more than random thinning? |

The fixed policy joins the displayed spread, which can vary over time.
Recreate the random policy with the same seed and observation order to reproduce
its actions. Each call consumes one draw. The other controls have no memory.

## Tabular Q-learning

[Read the learning loop](../src/pmrl/agents/tabular.py). A row represents a group
of observations. Each cell estimates the reward for taking one action plus
the discounted value of the best continuation.

| Feature | Cuts between bins | Bin count |
| --- | --- | ---: |
| Midpoint | 0.3, 0.7 | 3 |
| Spread in dollars | 0.03 | 2 |
| Fraction of inventory limit | −0.5, −0.0000001, 0.0000001, 0.5 | 5 |
| Fraction of time remaining | 0.1, 0.4 | 3 |
| Last midpoint change | Pooled | 1 |
| Depth imbalance | −0.2, 0.2 | 3 |

A value exactly on a cut goes into the higher bin. The narrow center bin
separates flat inventory from long and short positions. These choices keep
the example at 270 rows and 1,890 cells. The compression loses information.
For example, a spread of 1¢ shares a bin with 2¢.

1. Initialize the table to zero. With probability ε, choose uniformly among all
   actions. Otherwise choose a maximum and break ties randomly. ε drops linearly
   from 0.60 to 0.05 during the first 80% of the budget and stays at 0.05.
2. Submit the chosen action and observe reward `r` and the next state `s′`.
3. The target is `r + 0.99 × max Q(s′, ·)`. At settlement use `r` alone.
   An external interruption to a continuing episode still permits bootstrapping.
4. Move the chosen cell 8% of the way toward the target. Every other cell stays put.

For a worked update and a known optimum, see
[the learner tests](../tests/test_agents.py). The one-step example gives +1 to
`WIDE` and −1 to every other action. A correct implementation learns to choose
`WIDE` there. The stochastic simulator offers no such guarantee.

## DQN and PPO

Use `uv run --extra deep python` for training. Replace `"q"` in the first
example with `"dqn"` or `"ppo"`. Both consume the six raw observations. The
[training code](../src/pmrl/agents/deep.py) uses Stable-Baselines3 on one CPU
thread with two 64-unit hidden layers, a 0.0003 learning rate and 64-sample batches.

| Method | Training signal | Scores returned by the saved model |
| --- | --- | --- |
| DQN | Samples past transitions from a buffer of at most 50,000. Uses a target network refreshed every 500 decisions. | Seven Q-values from the online network with ReLU hidden layers |
| PPO | Collects 128 new decisions, then updates the actor and value function for five epochs with a clipped policy objective. | Seven unnormalized action preferences (logits) from the actor with tanh hidden layers |

PPO's training policy samples actions. Evaluation always chooses the highest
score for all three learners. Ties go to the first action in index order.
For an unseen all-zero Q-table row this is `IDLE`. A PPO logit has no dollar
interpretation. Only compare scores **within one model on one observation**
when explaining its action.

The methods share a discount of 0.99 per decision. A dollar received 59 decisions
later contributes about 55¢ to today's discounted target. Episode reports sum
undiscounted rewards and P&L, so a learner optimizing its discounted objective
can lose on a reported metric. Check inventory just before settlement and
the worst 5% of episodes alongside mean P&L.

## Why DQN uses a separate action seed

The market samples the hidden outcome with its first random number. During
warm-up, DQN samples random actions. If both generators start from the same
seed, the first outcome and second action can use the same random bits. In
the sample below with identical seeds, second actions 0–2 occur only for YES
and 4–6 only for NO. This accidental relationship involves
training exploration. Greedy evaluation never samples random DQN actions.

Reproduce the problem with just NumPy. Each output row is a **second action**,
and its two columns count NO and YES outcomes across 2,000 seeds.

```python
import numpy as np

for stream in (0, 3):
    counts = np.zeros((7, 2), dtype=int)
    for seed in range(800_000, 802_000):
        outcome = int(np.random.default_rng(seed).random() < 0.5)
        actions = np.random.default_rng(seed + stream * 2**32)
        second = actions.integers(7, size=2)[1]
        counts[second, outcome] += 1
    print(stream, counts)
```

Stream 0 reuses the market seed. Stream 3 yields both outcomes for every
action in this check. After Stable-Baselines3 creates DQN and before the first
decision, we seed its action space with `seed + 3 * 2**32`. NumPy treats this
as the two seed words `[seed, 3]`. The random baseline uses `[seed, 1]` and
tabular exploration uses `[seed, 2]`. The first market seed stays the same
across all learners.

Check `model.metadata["hyperparameters"]["action_space_seed"]` for the DQN
action seed. DQN checkpoints from before the correction lack this field.
Keep them separate from corrected fits when comparing training results.

## Budgets, seeds and checkpoints

- `train(algorithm, config, steps, seed)` starts from scratch. Choose a positive
  integer budget and a seed between 0 and 4,294,967,295 inclusive. The first
  simulator reset uses this seed. Subsequent resets advance the same stream.
  Use independent seeds for evaluation and reuse them across the policies.
- Q takes exactly the requested steps. DQN finishes a group of four and PPO
  finishes a group of 128. Use a multiple of 128 for equal decision counts.
  `model.metadata` records `requested_steps`, `actual_steps`, seed, algorithm,
  configuration, hyperparameters, library versions and feature and action order.
- The neural training routine temporarily changes process-wide random seeds and
  thread settings. Run concurrent training jobs in separate processes. The tests
  check repeatability in the same CPU environment. Different versions and
  hardware can introduce numerical differences.
- `model.save(path)` writes a JSON file with metadata and inference weights.
  `load(path)` checks the schema, dimensions and finite weights. The file
  contains no optimizer, replay buffer or executable object. Loading all three
  policy types works with the base installation. Retrain to change a model.
- [Deployment tests](../tests/test_deep.py) compare NumPy scores and greedy
  actions with Stable-Baselines3. Very small floating-point differences can
  change a decision when scores nearly tie.

For the original methods, read [Watkins and Dayan on Q-learning](https://link.springer.com/article/10.1007/BF00992698),
[Mnih et al. on deep Q-networks](https://www.nature.com/articles/nature14236)
and [Schulman et al. on PPO](https://arxiv.org/abs/1707.06347). The
[Stable-Baselines3 guide](https://stable-baselines3.readthedocs.io/en/v2.8.0/guide/algos.html)
explains rollout rounding and reproducibility limits.

## Read alongside the code

- **After your first Q-update**, compare our finite training loop with
  [Watkins and Dayan, Q-learning (1992)](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf).
  Which convergence assumptions would you need to check? We combine observations
  into bins, use a fixed learning rate and visit some states infrequently.
  The theorem alone cannot establish that this particular table is optimal.
- **After training DQN**, read the experience replay discussion in
  [Mnih et al., Playing Atari with Deep Reinforcement Learning (2013)](https://arxiv.org/abs/1312.5602).
  Find the replay buffer size and update frequency in our neural trainer.
  The input here is six market features, so the network uses dense layers.
- **After training PPO**, look at the clipped objective in
  [Schulman et al., Proximal Policy Optimization Algorithms (2017)](https://arxiv.org/abs/1707.06347).
  Find the clipping range in the training metadata. Explain in words what
  would happen if the agent made a profitable action much more likely in one update.
- **Before changing the reward**, compare inventory risk in
  [Spooner et al., Market Making via Reinforcement Learning (2018)](https://arxiv.org/abs/1804.04216)
  with the penalty in our simulator. Which risks become especially important
  when the contract jumps to a binary payout? See the
  [training reward lesson](rewards.md) for a controlled experiment.
