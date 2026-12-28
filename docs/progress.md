# Research log

All dates and times in UTC. The initial work window is 2026-12-27 08:38–18:38.

| Time | Milestone | Evidence |
| --- | --- | --- |
| 08:38 | Isolated the project and created a private repository. | Separate Git root, Python 3.12, no credentials or orders. |
| 08:40 | Defined simulator, model and recording interfaces. | Dependency resolution and local installation including PyTorch and Stable-Baselines3 succeeded. |
| 08:42 | Tested public discovery and order book parsing. | 13 offline tests. Began two read-only recordings, market IDs 7923692 and 8008434. |
| 08:44 | Integrated simulator, four rules, three learners, replay and evaluation. | All 126 tests then present passed with neural dependencies installed. |
| 08:45 | Started 45 matched training runs with two CPU workers. | [First comparison protocol](../experiments/protocol.md) committed before training. |
| 08:46 | Ran the Q-learning demo and saved the first episode trace. | 200 paired scenarios. Verified that the saved model reproduced the same evaluation files. |
| 08:48 | Verified one historical sample and the exact reference policy. | 168 tests passed. Both 277-row BTC tapes describe the same event. |
| 08:48 | Found common random bits in DQN exploration and the simulated outcome. | [Amendment A](../experiments/protocol.md) specifies isolated streams before testing. |
| 08:50 | Started all 15 corrected DQN fits. | The old models are excluded from the main comparison. Tests cover direct trace reproduction and canceling orders across bad book samples. |
| 08:51 | Added an offline GitHub Actions job and field sensitivity checks. | The first remote check passed. The local suite passed all 184 tests then present. |
| 08:55 | Added a standalone interactive episode explorer to the demo. | Verified policy switches, keyboard navigation, settlement and layout at 320, 390 and 1280 pixels. Confirmed the built wheel includes the page. |
| 08:56 | Fixed the historical evaluation design before computing policy results. | [Coverage and execution assumptions](../experiments/archive-protocol.md) include all 320 eligible markets and retain inventory across gaps. |
| 08:57 | Started a one-session paper replay consistency check. | Q-table trained for 1,048,576 steps with seed 11. Compare every recorded decision and the summary with offline replay. |
| 08:58 | Reproduced the demo in a clean GitHub clone. | The model, CSV, summary and HTML matched byte for byte, with no neural or archive packages installed. |
| 09:02 | Completed the live Q-table paper test. | 60 GET attempts, one future server timestamp rejected, 59 observations, one gap, zero simulated fills. Every decision and summary matched offline replay byte for byte. |
| 09:03 | Added historical scoring and a follow-up experiment design. | All 245 current tests passed. [Training reward experiment](../experiments/reward-protocol.md) changes only training targets. |
| 09:04 | Verified training-only reward variants. | Retrained one 8,192-step fit per algorithm using the binary reward. All three were byte-identical to their earlier checkpoints. |
| 09:05 | Added a first-hour walkthrough and tested its fee exercise. | 1,500 pairs of policy episodes matched the predicted fee difference exactly up to numerical rounding. |
| 09:20 | Completed the 45 corrected primary fits. | 17,817,600 training transitions across three algorithms, three budgets and five seeds. |
| 09:21 | Completed the historical diagnostic. | 5,760 simulated policy-market rows from 320 eligible events. Every active policy had negative mean settled P&L under the strict snapshot rule. |
| 09:23 | Added inference examples for the first training seed. | All three checkpoints load and reconcile terminal rewards under the base evaluator. |
| 09:24 | Reviewed the 5,000 paired default test scenarios. | The inventory rule led on mean reward. Registered an [eight-session prospective check](../experiments/stream-protocol.md) to study fill assumptions with anonymous trade prints. |
| 09:25 | Finished all five synthetic evaluation phases. | 307,000 policy episodes covering validation, default and three stress conditions. [Results and intervals](../results/README.md). |
| 09:28 | Checked and documented the first reports. | Verified CSV and checkpoint fingerprints, chart rendering and aggregation by asset. The inventory rule led on mean reward. Idle led under high informed trading. |
| 09:29 | Verified a pre-study WebSocket capture and restored the CI format check. | A 23-second near-expiry smoke test observed 80 prints and seven two-sided frames. The remaining 16 frames had incomplete books. The smoke test is excluded from the study. |
| 10:05 | Completed the first planned five-minute capture. | 1,450 trades, 261 valid book frames and 259 contiguous intervals. Exchange stamps were later than local decision time on 249 books. |
| 10:06 | Finished the 45 posterior-reward fits. | Started the innovation treatment on identical budgets and training seeds. |
| 10:09 | Isolated an exploratory [clock sensitivity check](clock-sensitivity.md) from the registered analysis. | In the first session at 250 ms, fixed snapshot fills changed from 4 to 99. Trade-through fills stayed at 25. All 347 tests passed. |
| 10:15 | Verified the first scheduled Bitcoin payout. | Two public sources agreed on session identity and the unique winning token. |
| 10:50 | Completed the additional 45 innovation fits. | 135 fits in total across three training rewards, three budgets and three algorithms. |
| 10:54 | Scored all 135 fits on 2,000 fresh binary payout paths. | 270,000 rows. All 15 middle-budget innovation fits improved mean reward over their matched controls. [Tables and intervals](../results/rewards.md). |
| 11:05 | Logged the second capture as sparse. | 1,068 public prints and 217 two-sided observations. Below the registered minimum of 240. |
| 11:09 | Registered and started the [PPO replication](../experiments/replication-protocol.md). | Twelve new seed pairs, matched binary and innovation training. The primary comparison uses 10,000 fresh scenarios against inventory. |
| 11:11 | Independently audited reward scores and added a matched PPO example. | All 156 fingerprints verified. Settlement, pairing, tail losses and bootstrap comparisons reproduced from local data. |
| 11:12 | Added crossed bootstrap comparisons for the replication. | Synthetic tests match a direct resampling calculation across both markets and training seeds. [Worked example](replication.md). |
| 11:13 | Extended the episode explorer to compare multiple saved models on one path. | 378 tests passed. Verified both PPO policies at widths 320, 390, 720 and 1280. [Last-step exercise](../examples/policies/README.md#why-did-the-lead-reverse-on-the-final-step) reconciles a 92¢ reversal from binary settlement. |
| 12:05 | Completed the third prospective capture. | 750 trades and 221 two-sided frames. Recorded as sparse without replacement. |
| 12:41 | Completed all twelve fresh PPO training pairs. | 25,165,824 transitions with binary or innovation training. |
| 12:48 | Completed [replication scores](../results/replication.md). | 520,000 policy episodes. Innovation PPO led inventory by 1.90¢ in mean default reward but lost more on average in the worst 5%. |
| 13:05 | Completed the fourth prospective capture. | 1,961 trades and 295 two-sided frames. All four outcomes independently confirmed by 13:15 UTC. |
| 13:13 | The Hearts recorder stopped at its consecutive error limit. | 3,089 valid rows from 3,122 attempts. The 8-second gap guard identified all 27 internal interruptions. The incomplete tape ends before settlement. |
| 13:18 | Independently reproduced the replication metrics. | All 160 manifest entries, 168 policy summaries and 72 bootstrap intervals matched. All 65,000 paired fee rows reconciled to half a cent per fill. |
| 13:20 | Added a policy-independent check for missing data. | Of 27 interrupted pairs in the Hearts tape, 15 changed price, compared with 165 of 3,061 continuous pairs. A crossing observed across a gap never generates a paper fill. |
| 13:21 | Released the [interactive fee exercise](../results/risk-lab.html). | Verified every displayed policy mean against the six recorded conditions. Tested control extremes and layout from 320 to 1170 pixels, including dark mode. All 384 offline tests passed. |
| 14:05 | Completed the fifth planned five-minute recording. | 1,472 anonymous prints and 212 two-sided observations. Excluded from primary scoring for sparse coverage. Outcome verified at 14:15 UTC. |
| 14:19 | Replayed all 24 replication policies on the original historical sample. | 8,640 unique market and policy rows including three rules. All controls reproduced. All PPO fits lost money on average under the assumed crossing rule. [Transfer diagnostic](../results/replication.md#did-the-simulator-advantage-transfer-to-historical-books). |
| 15:05 | Completed the sixth five-minute Bitcoin recording. | 797 prints and 259 two-sided frames. Payout verified at 15:15 UTC. |
| 15:18 | Retested installation from GitHub commit `f900f92`. | Clean clone reproduced the learning runs and figures. 376 tests passed in the minimal environment with three optional skips. All 385 passed with extras. Built a wheel and checked 173 local links. |
| 15:19 | Chelsea stopped after five successive unusable books. | Last two-sided snapshot at 15:18:33 UTC. Saved 4,562 observations. Both five-second recorders ended at their configured error limit. |
| 16:05 | Completed the seventh scheduled Bitcoin recording. | 1,912 trades and 215 valid books. Sparse. Payout verified at 16:15 UTC. |
| 16:17 | Matched both football payouts and checked all six timing scenarios. | [Two interrupted recordings](../results/field.md) contained 7,651 two-sided observations. The last mark and hypothetical hold to payout differed by $1.485 for the fixed Hearts account. |
| 17:05 | Completed the eighth five-minute recording. | 2,689 prints and 265 valid book observations. Verified the eighth payout at 17:15. All collectors stopped. |
| 17:16 | Scored the [prospective comparison](../results/stream.md) and separate clock sensitivity. | 12,099 prints across eight sessions. Four met the two-sided coverage threshold. All 60 primary combinations had negative average paper P&L on those four. |
| 17:17 | Began a clean reproduction of the first study from GitHub. | One CPU worker, fresh training for all 45 jobs. Compare checkpoint and episode fingerprints, including the historical replay. |
| 17:19 | Independently reproduced all 240 eligible stream rows and all 120 primary and exploratory group summaries. | The second replay used only the published policy inference engine for actions. Rechecked all eight outcome pairs with public endpoints and retained [verification fields](../results/metrics/stream/resolutions.json). |
| 17:20 | Added offline verification of the published stream and field evidence. | 388 tests passed. The payout extracts reproduce the eight original outcome fingerprints, including the four sparse sessions. |
| 17:56 | Finished the clean-clone retraining. | All 45 checkpoint files matched the originals byte for byte on the same machine. |
| 18:00 | Reproduced the original simulator and archive comparisons. | The five simulation CSVs, five summaries and three archive CSVs matched exactly. The archive summary differed only in the recorded dependency lock digest after the optional WebSocket addition. |
| 18:05 | Started follow-up reproduction checks from commit `6433f88`. | Retrain three innovation fits and one new PPO seed pair, reuse the other checkpoints, and independently regenerate the follow-up reports. |
| 18:07 | Verified an offline teaching edition. | Opened all three exercises in the extracted package with networking disabled. Checked 37 HTML pages and 413 relative links on mobile and desktop. |
| 18:19 | All five additional checkpoint files matched exactly. | First seed for Q, DQN and PPO with innovation training, plus replication seed 101 under both training rewards. |
| 18:22 | Recomputed the three reward comparisons. | All three summaries, including their underlying CSV fingerprints, matched byte for byte. |
| 18:29 | Recomputed the fresh-seed PPO replication. | All five phase summaries and CSV fingerprints matched. |
| 18:30 | Reran historical transfer and both prospective analyses. | Historical transfer, primary Bitcoin scores, every market-level CSV row and the separate clock report matched exactly. |
| 18:32 | Verified the football replay results and full installation from the GitHub clone. | All 36 cases and both coverage grids matched. 388 tests passed with optional packages installed. Lock, lint and formatting checks passed. |

## What the study counts mean

The three simulator experiments used **159 distinct trained policies** and
78,618,624 training transitions. They produced 1,097,000 policy episodes
across shared scenarios. One episode is a single policy on a single test
path. A large episode count does not imply that many independent markets.
Reproduction runs, demonstrations and superseded DQN checkpoints are excluded.

We retrained 50 of those policies on the same machine from a clean GitHub
checkout. The other 109 were reused for scoring. Every regenerated checkpoint
matched exactly. The comparison also used locally retained inputs, including
the public archive and original recordings. Another machine or a new market
recording may yield different results. The [study guide](study-method.md)
explains the data checks, and the [first hour](learn/first-hour.md) gives a
short route through the experiments without waiting for neural training.

## Follow-up on December 27, 2026

At 20:08 UTC the [local paper desk](desk.md) passed 205 focused tests
and the full suite passed 593 with all optional packages installed. The
desk uses a personal probability and displayed bids and asks. It makes
no change to the pre-registered RL comparisons above.

A separate test journal verified discovery, outcome switching, a multi-level
buy estimate, saving and reopening a forecast, an early exit estimate, a
pending resolution check and CSV export using public data. The browser
layout was checked at widths from 320 to 1,366 pixels. A fictional weather
contract verified expiration, refresh, a confirmed payout and both Brier
scores. Test entries were isolated from the default journal.

## Automated paper scanner on December 28, 2026

The [first prospective scanner protocol](../experiments/scanner-protocol.md)
was committed before collecting the sample. The first four decisions covered
the 18:40 UTC window and were skips. The next four covered 18:45 UTC. Three
passed the recheck. Their combined paper cost of $14.267255 was independently
recomputed from stored levels, fees and the 0.5¢ per share allowance. These
three entries all share one five-minute window.

The [scanner guide](scanner.md) explains the live dashboard, automatic outcome
checks and offline audit. The local suite passed 732 tests with optional
packages installed. Browser checks covered 320 to 1,320 pixels, switching
views, inspecting individual entries and exporting the CSV. A separate
temporary account verified the chart and pause controls. No test positions
were inserted in the live paper account.
