# Can an improved PPO policy beat the inventory rule on fresh runs?

Written on December 27, 2026 at 11:08 UTC, after the [reward study](reward-protocol.md)
and before training the replication. We selected PPO with the innovation
adjustment because it produced the highest mean reward among the nine
long-budget combinations on the earlier 2,000 markets. That observation
motivates a fresh comparison. It does not establish the policy's advantage.

## Frozen design

- Fit twelve matched pairs of PPO models at **1,048,576 steps**. Use seeds
  101 through 112 inclusive, one ordinary binary and one innovation-adjusted
  fit each. Use the same default simulator, PPO settings, and binary test
  settlement as in the previous experiments. Retain all 24 models.
- Freeze each policy. Evaluate on scenarios 800000–809999 under the default
  settings. Include idle and the inventory rule. The **primary difference**
  is mean undiscounted reward for innovation-trained PPO minus inventory,
  equally weighting fits and markets. Reward includes the inventory penalty.
- Compare innovation and binary training using the same seed pairs. Report
  net profit, mean penalty, absolute position at expiry, fills, and mean
  P&L in the worst 5% of individual policy episodes. Report each training
  seed's mean. Combining rows here describes random choice among fits.
  We will never average the policies' actions into an ensemble.
- For secondary stress checks, reuse scenarios 800000–802499 under the
  default settings and four changes. These are adverse selection 0.80,
  fee 0.005, signal volatility 0.20, then all three together. Evaluate the
  same policies without retraining. This checks differences under matched
  random draws. A strategy can still see very different paths and fills.
- For mean differences report a paired bootstrap resampling markets and
  another resampling both markets and training seeds. The latter draws one
  set of seed indices and one set of market indices independently per
  replicate, retaining their Cartesian product and matching across policies.
  Use 2,000 replicates and random seed 8441. Report percentile intervals
  from 2.5% to 97.5%. The first conditions on these fits. The second is an
  approximate sensitivity to training variability with only twelve pairs.
  Do not treat 120,000 rows as independent. Stress results and secondary
  endpoints are descriptive, with no adjustment for multiple comparisons.

This comparison concerns only the simulator at the specified settings.
Binary settlement still includes outcome noise. No production pricing,
execution or profitability conclusion follows from a higher score.
