# Prediction market RL

Learn how an agent decides where to quote a binary contract, how much inventory
to carry, and when to sit out. The research question is whether learning improves
on simple rules once costs, adverse selection and event settlement are included.

**Research only.** Simulated balances and paper orders. The planned public
data reader needs no account, private key or funds.

## Build plan

1. Trace a round trip and settlement by hand, then reproduce them in a seeded Gymnasium market.
2. Compare idle, random, fixed-spread and inventory-aware rules on identical scenarios.
3. Implement tabular Q-learning. Compare it with DQN and PPO under matched training budgets.
4. Test on unseen seeds and harder regimes. Report profit and risk separately.
5. Record public order books, replay snapshots and run a read-only paper session.

## Development

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Install the environment with
`uv sync --locked`. For neural training use `uv sync --locked --extra deep`.
See the [progress log](docs/progress.md) and [interfaces](docs/contracts.md).
