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
