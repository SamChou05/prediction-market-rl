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
