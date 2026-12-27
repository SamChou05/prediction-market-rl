# Interfaces

The source of truth for shared types is [spec.py](../src/pmrl/spec.py).

## Simulator

`pmrl.env.MarketEnv(config=MarketConfig())` supports Gymnasium reset and step.
An episode has exactly `config.steps` decisions. Changes in equity are measured from
zero initial equity. Negative YES inventory represents collateralized short exposure
in this simplified model. A positive inventory earns one dollar per YES share if the
market resolves YES. All money values are in synthetic dollars.

Step info contains at least the following fields, with cumulative dollar amounts
where noted.

| Key | Meaning |
| --- | --- |
| `equity` | Marked equity after the step, binary payout included on terminal step |
| `inventory` | Signed YES units after fills, before settlement |
| `fees` | Cumulative dollars charged |
| `fills` | Number of fills this step |
| `penalty` | Risk penalty this step |
| `mid` | Post-step reference price before resolution |
| `outcome` | Only available on the terminal step, 0 or 1 |

Reward equals the change in equity minus the penalty. Per-step penalty equals
`risk_penalty * inventory ** 2` after fills, even on the last decision.
Episode totals satisfy `sum(rewards) + sum(penalties) == final equity` to rounding.

## Policies

`pmrl.agents.baseline(name, seed=0)` returns idle, fixed, random or inventory.
`pmrl.agents.train(algorithm, config, steps, seed)` returns a model supporting
`.act(observation)`, `.metadata` and `.save(path)`. Reload via `pmrl.agents.load(path)`.
Algorithms are q, dqn and ppo. A budget divisible by 128 matches training steps.
Training seeds the first episode, then continues the random stream.
Evaluation resets on independent paired seeds for every episode.

## Books and replay

One UTF-8 JSON object per line, following `BookSnapshot`. Times are Unix milliseconds.
`timestamp_ms` is when a quote is observed locally. `source_ms` is the optional
server time when the book was last updated. The best bid and ask refer to the
same outcome token. Prices are dollars, sizes are shares.

`pmrl.replay.replay(snapshots, policy, config, *, settlement=None, max_gap_ms=60000,
max_age_ms=60000, on_step=None)` consumes an iterable in arrival order, returns a summary
dict and can emit one dict per event. `read_books(path)` reads JSONL.
Time left is the fraction of an explicitly chosen session horizon. It need not coincide
with event expiration. Without a verified outcome, the final position is marked.

Recorders set the optional `gap_before` flag on the next valid snapshot after
a failed request or an invalid book. The replay engine cancels resting quotes
before considering fills. Older tapes omit the flag. Use a time gap threshold
suited to the original sample interval as an additional safeguard.
