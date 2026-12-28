# Run the lab

Run commands in the repository root. Use `uv sync --locked` for the standard
environment or `uv sync --locked --extra deep` for neural training. Activate
with `source .venv/bin/activate`. The examples below use the activated shell.
Each command accepts `--help`. Use a fresh output name each time.

## Collect a forward sample automatically

```bash
pmrl desk --scan --open
python experiments/audit_scanner.py
```

Use a second terminal for the read-only audit. The [scanner guide](scanner.md)
explains when entries are eligible, how to pause collection and how to
interpret the uncertainty interval.

## Price a paper position

```bash
pmrl desk --open
```

See the [paper desk walkthrough](desk.md) for public data, local storage,
pricing and forecast scoring. Use the same journal on later visits.

## Learn on a laptop

```bash
pmrl demo --out runs/lesson
pmrl inspect --model runs/lesson/q.json --seed 73 --out runs/another-episode.html
pmrl trace --model runs/lesson/q.json --seed 73 > runs/lesson/decisions.jsonl
pmrl train q --steps 131072 --seed 29 --out runs/q-long.json
pmrl evaluate --model runs/lesson/q.json --model runs/q-long.json \
  --episodes 1000 --start-seed 1100000 --out runs/comparison
```

Open `runs/lesson/episode.html` locally. Use the arrow keys, the slider or
a point on the chart to select a step. The price and P&L charts show the
whole path for review. The chosen policy only received observations up to
the current decision. The price chart shows a fill at the price of the
previously posted order, aligned with the post-fill midpoint. The final
P&L includes resolution. For another episode, use `pmrl inspect` with a
new seed. Omit the model to explore just the rules.

Repeat `--model` to inspect several saved policies on one shared path.
You can compare two fits of the same algorithm, including fits trained
with different rewards. The explorer opens on the last supplied model
with the first as its dashed reference. Use **Compare with** to change
that reference. The P&L difference subtracts the dashed policy's equity
from the selected policy's equity at the current decision. Training reward
appears with each model's decision details. All traces use binary settlement.

With multiple models, each button uses its filename without the extension.
Choose distinct names, ignoring case. Start with a letter or digit and use
ASCII letters, digits, dots, underscores or hyphens. Avoid rule names and
the reserved names `constructor` and `prototype`. Use `--config` to select a
shared environment if their training settings differ.

The demo trains a small Q-table, then runs it and four rules on the same
simulated markets. Check `summary.json` for assumptions and `episodes.csv`
for each policy, scenario, action count and outcome. Larger P&L and reward are
better. A dollar of inventory penalty lowers reward by one without reducing
cash. The lower tail is the average P&L of the worst 5% of episodes, rounding
the number of episodes up. The default reference rule reduces its exposure
as inventory grows or resolution approaches.

The intervals resample paired scenarios, holding the trained model constant.
One training seed is insufficient to establish robustness. Exclude the
training seeds from evaluation. Use fresh seeds for the last comparison
after you finish tuning. Seed reuse is useful for debugging the same path.

For neural training install the deep extra first. A budget divisible by 128
makes the number of training transitions equal for all three algorithms.

```bash
pmrl train dqn --steps 131072 --seed 29 --out runs/dqn.json
pmrl train ppo --steps 131072 --seed 29 --out runs/ppo.json
pmrl evaluate --model runs/q-long.json --model runs/dqn.json --model runs/ppo.json \
  --episodes 1000 --start-seed 1200000 --out runs/three
```

### Change the environment

`--config` takes a JSON object with [market settings](../src/pmrl/spec.py).
All omitted values take the package defaults. Without this option, a saved
model supplies its training configuration. Models trained on different settings
need an explicit shared evaluation config. Filenames identify models in the
report, so give them unique stems.

```bash
echo '{"fee": 0.005, "adverse_selection": 0.8}' > runs/hard.json
pmrl evaluate --config runs/hard.json --model runs/lesson/q.json --episodes 500
```

Here `fee` is a hypothetical dollar charge per share. The simulator does
not implement an exchange's fee schedule or rebates.

## From simulated fills to observed prices

Try the small synthetic tape first. Each line of the trace explains what
happened to the previous order and what the policy quoted next.

```bash
mkdir -p runs
pmrl replay data/examples/synthetic.jsonl --policy fixed --trace runs/example.jsonl
pmrl replay data/examples/synthetic.jsonl --policy fixed --latency-ms 6000
```

The following commands use public GET requests. No wallet is involved.
Choose a YES token from `discover`, then replace the example variable value.
The number of polls is bounded, and malformed or missing books may reduce
the number recorded. A recording never overwrites an existing file.

```bash
pmrl discover --limit 5
TOKEN='paste-the-decimal-token-id-here'
pmrl paper --token "$TOKEN" --count 60 --interval 5 \
  --out runs/live.jsonl --trace runs/paper.jsonl --policy inventory
pmrl replay runs/live.jsonl --policy inventory
pmrl replay runs/live.jsonl --model runs/lesson/q.json
```

Use `pmrl record --token "$TOKEN" --count 60 --out runs/other.jsonl` to
capture without evaluating. The [public discovery API](https://docs.polymarket.com/market-data/discover-markets)
is sampled from the first 100 active markets ranked by reported daily volume.
We require two YES/NO outcomes, map the YES label to its own token and select
the numerically highest bid and lowest ask from the
[order book](https://docs.polymarket.com/api-reference/market-data/get-order-book).
The feeds may be delayed or temporarily unavailable.

**Read the quality fields before interpreting P&L.** Review status, stale rows,
gaps, touches and fills. A zero-fill run says little about execution quality.
A strict cross is only a possible fill. Paper quotes have no queue position or
market impact, and the default size of one share is illustrative. Verify the
asset's size rules and set the simulated `order_size` and `max_inventory`
accordingly when studying size sensitivity. See [replay mechanics](replay.md).
A paper session ends at its last usable midpoint. Supply `--settlement 0`
or `--settlement 1` to offline replay only after independently verifying
the outcome for that specific token.

## Research extensions

The default goal is still binary settlement. For an advanced experiment, use
`pmrl train q --steps 131072 --seed 29 --reward-mode posterior --out runs/conditional.json`.
Compare that model with the ordinary Q-table trained on the same seed and
budget. Only the training signal changes. See the
[reward experiment design](../experiments/reward-protocol.md).

The first controlled study has a [reproduction guide](study-method.md).
The [larger historical archive](archive.md) requires the optional archive
extra. With the archive converted and the frozen study models available,
run the following to score the eligible markets and write the per-market audit.

```bash
.venv/bin/python experiments/archive_score.py --archive runs/archive \
  --root runs/primary --out runs/archive-study
```

The [historical protocol](../experiments/archive-protocol.md) explains how to
count markets, model exposure through gaps, and interpret the timing assumption.
For one recording, use the [field analysis script](field-method.md).

## Build an offline copy

From a Git clone, run the following command. The Markdown renderer is an
optional build tool. The lab itself needs no web server.

```bash
uv run --locked --with 'Markdown==3.8.2' python experiments/handbook.py --out runs/handbook
```

Open `runs/handbook/START.html` or unpack `runs/handbook.zip` and open
`START.html` inside the project folder. The three exercises run in a local
browser, with no installation needed by the reader. The notes link to the
source, synthetic sample, saved models and study reports.

The builder uses Git's tracked file list and reads the working copy,
including any local edits to tracked files. It trains a small Q-table for
the demo. It skips local runs, exchange recordings, virtual environments
and GitHub workflows. Use a fresh output name for each edition.
