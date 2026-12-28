# Prediction market RL

**Can a learning agent manage inventory better than a simple quoting rule?**
Build a market maker for a binary contract, inspect its decisions, and test
whether it still works when trading gets harder.

A YES share settles at $1 or $0. Buying at 48¢ and selling at 52¢ earns 4¢
before fees. The hard part is what happens when only one order fills. That
trade-off drives the entire lab.

## Automatically test a trading signal

Run the [paper scanner](docs/scanner.md) from the repository root with
[uv](https://docs.astral.sh/uv/).

```bash
uv run --locked pmrl desk --scan --open
```

It checks five-minute BTC, ETH, SOL and XRP markets, compares an independent
Coinbase price estimate to displayed offers and rechecks each qualifying
signal after a delay. It simulates entries, records skips and verifies
payouts automatically. Compare gross and net paper results after fees
and the extra cost allowance. The forecast is a hypothesis under test.

On macOS, double-click **Run Paper Scanner.command** to start or resume it.
The scanner runs locally while the server is running and the computer is awake.
Read [the prospective test plan](experiments/scanner-protocol.md).

## Try a real market

Open the [local paper desk](docs/desk.md) with [uv](https://docs.astral.sh/uv/).

```bash
uv run --locked pmrl desk --open
```

Search Polymarket, choose an outcome and type your own probability. Compare
entry costs across share sizes, including fees and price impact. Save a
forecast locally, estimate the value of selling into current bids and score
your prediction against the original midpoint after settlement. No account
or orders are involved. On macOS, double-click **Open Market Desk.command**
to reopen it.

[See why a 52% forecast can lose money at a 49% midpoint](docs/desk.md#a-52-forecast-can-have-negative-expected-profit).

## Start here

Use [uv](https://docs.astral.sh/uv/) from the repository root. The first
command installs the pinned Python environment. The demo runs offline.

```bash
uv sync --locked
uv run --locked pmrl demo --out runs/lesson
```

Open **`runs/lesson/episode.html`** in your browser. Select a decision, then
switch between the Q-table and the inventory rule. The market path stays
fixed. Watch how a change in quotes affects fills and exposure at resolution.

![Interactive comparison of market prices, fills, running net profit, inventory and action values](docs/episode.png)

Open `runs/lesson/episodes.csv` to inspect the results by scenario. Compare
the **inventory** rule with the **q** learner. Which loses less in the worst
5% of episodes? Does that agree with their ranking by average reward?

To try DQN and PPO without installing PyTorch, [load the three example policies](examples/policies/README.md).
The examples use the first training seed. Compare the five-seed study before
drawing conclusions from a single episode.

## Learning path

Start with [your first hour in the lab](docs/learn/first-hour.md). Follow one fill, calculate a Q-update and predict the exact cost of a fee change.

| Step | Question | Exercise |
| --- | --- | --- |
| 1 | How does a fill change my risk? | [Work through one trade and a Q-update](docs/learn/README.md) |
| 2 | What can the agent see? | [Trace a simulated episode](docs/simulator.md) |
| 3 | What does training learn? | [Compare Q-learning, DQN and PPO](docs/algorithms.md) |
| 4 | Did the policy improve? | [Run a held-out comparison](docs/learn/investigate.md) |
| 5 | What happens on recorded prices? | [Replay quotes and test latency](docs/replay.md) |
| 6 | Can I observe a market live? | [Record a public book and run paper trades](docs/commands.md#from-simulated-fills-to-observed-prices) |

For a check with a known answer, [solve a small market by backward induction](docs/oracle.md). To move beyond the synthetic tape, [convert a historical Bitcoin book](docs/history.md).

The [command guide](docs/commands.md) includes the deep-learning install,
training examples and instructions for changing costs and adverse selection.
See the [study protocol](experiments/protocol.md), [research log](docs/progress.md)
and [data sources](docs/data-research.md).

For a deeper execution study, [record trades alongside quotes](docs/stream.md),
then [compare assumptions about queue priority](docs/prints.md). The [eight-session
report](results/stream.md) shows what changed when we varied latency and queue
position. [Two football recordings](results/field.md) illustrate why a last
observed price and a verified payout can tell different stories.

## What the experiments found

The inventory rule led on mean reward across 5,000 held-out scenarios.
Its mean loss in the worst 5% was $0.67, compared with $2.47 for the
Q-table. All active strategies lost money on average under a strict
historical fill rule. [Inspect the evidence and limitations](results/README.md).

![Simulated P&L and the effect of inventory penalties](results/reward.svg)

Reducing payout noise during training [helped all three learners](results/rewards.md).
In a [fresh test on 10,000 simulated markets](results/replication.md), the
adjusted PPO policy beat the inventory rule by 1.9¢ per episode on average
reward. Its losses in the worst 5% were almost twice as large. Under all
three stress conditions together, staying idle did best. [All 24 PPO fits
lost money on average in the historical replay](results/replication.md#did-the-simulator-advantage-transfer-to-historical-books)
under its assumed fill rule.

[Compare two PPO models at the same decision](examples/policies/README.md#why-did-the-lead-reverse-on-the-final-step)
to see how a 5¢ lead turned into an 87¢ deficit at settlement.

Open [the fee and inventory lab](results/risk-lab.html) locally in your browser.
Move the fee slider until sitting out wins on mean reward. The page uses
the saved study results and works without installing Python.

For a portable copy, [build the offline handbook](docs/commands.md#build-an-offline-copy)
with the lessons, all three interactive exercises and the source code.

## Scope

Simulation and paper trading only. Public market data requires no trading
credentials. There is no order submission code. Simulated profit depends on
assumptions about fills, collateral and fees. A book snapshot cannot establish
that a real order would have filled.

## Development

```bash
uv sync --locked --all-extras
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

See the [interface guide](docs/contracts.md) for state, reward, model and tape
formats. Neural training runs on CPU with Stable-Baselines3. All saved policies
can be evaluated using the smaller base installation.
