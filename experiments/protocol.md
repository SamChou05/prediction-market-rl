# First comparison protocol

Recorded on 2026-12-27 before the large training and test runs. Development
checks so far used small training smoke tests and 200 baseline-only episodes
with seeds 100000–100199. They are excluded below.

## Question

Does a learned market maker improve the default simulator's mean undiscounted
risk-adjusted reward over the inventory rule? Net P&L is a separate outcome.
We also want to know whether gains depend on the assumed fill and price laws.

## Frozen design

- Use the simulator and agent settings in commit `802e2c9`. Start from zero
  cash and inventory. Each episode lasts 60 decisions, including settlement.
- Train each of Q-learning, DQN and PPO from scratch on the default config.
  Use training seeds 11, 29, 47, 71 and 97 for each, with matched budgets
  of 8,192, 131,072 and 1,048,576 transitions. Each budget is a fresh fit,
  so exploration schedules cover the correct horizon.
- Compare all budgets on validation episodes 200000–201999. Use **only the
  1,048,576-step models for the main test** regardless of validation scores.
  Keep all five fits. Do not pick a favorable seed. No updates during evaluation.
- Test the main models on 5000 paired default episodes (300000–304999).
  Compare with idle, random (private action seed 314), fixed and inventory.
- Run three separate stress checks with 2000 paired episodes each. High
  adverse selection uses 0.80 instead of 0.35 (400000–401999). A cost shock
  uses a fee of $0.005 per filled share (500000–501999). Fast news uses
  volatility 0.20 instead of 0.10 (600000–601999). Change one parameter at a time.
- Report mean reward, net P&L, lower-tail P&L, exposure, fill count and actions.
  For the mean reward and P&L differences versus inventory, average the five
  fits within each paired scenario, then bootstrap the scenario differences.
  Show variation between fits separately. Intervals condition on these trained
  policies. They neither capture all training uncertainty nor correct for multiple
  comparisons. Treat the study as descriptive.
- Historical and live tapes are separate diagnostics of the execution model.
  Their P&L is not comparable with a synthetic episode. Do not infer real
  profitability or treat unobserved fills as facts.

## Reproduction

Install with `uv sync --locked --extra deep`. From the repository root, run
`.venv/bin/python experiments/fit.py --out runs/study --workers 2`.
The training script resumes only when a saved model matches that job.
