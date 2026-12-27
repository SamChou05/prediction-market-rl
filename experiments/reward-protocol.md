# Training reward experiment

**Question.** Does reducing the randomness of the training signal help a
market maker learn with fewer samples? Design fixed 2026-12-27 at 09:03 UTC,
before the main synthetic or archive scores were computed.

A large jump at binary settlement can dominate a short episode. The simulator
knows the exact conditional probability after the last signal. It also knows
the small changes in that probability while the agent held inventory. These
quantities let us investigate two control variates in training.

## Three matched treatments

1. **Binary** uses the standard reward, including the binary payout.
2. **Posterior** replaces just the terminal payout in the *training target*
   by its exact conditional expectation given the synthetic signals.
3. **Innovation** also subtracts the change in the exact probability times
   inventory held **before** the current fill. The exposure before the trade
   cannot anticipate the next signal. A new fill can, because takers may be
   informed. Subtracting the new position would remove real adverse selection.

All treatments retain the same public features and fees, action space,
training schedules, price path distribution, inventory penalties and learning
algorithms. The adjustments preserve the expected return of a fixed policy
under the toy model. This does not guarantee better learning. The extra
information is available inside the simulator only. At evaluation every
policy receives the same ordinary observation, and **every episode settles
at 0 or 1** with no control variates.

## Analysis

- Reuse all 45 ordinary fits from the [first study](protocol.md), including
  corrected DQN exploration. Train both additional treatments separately on
  all the same budgets, five seeds and three algorithms. No early stopping.
- Test on 2,000 new paired default scenarios (700000–701999) at each budget.
  The main sample efficiency comparison is at 131,072 transitions. The shorter
  and longer runs show the shape of the learning curve. There is no model
  selection. Report mean reward and net P&L for each method, the paired gain
  against binary training within the same algorithm and budget, worst 5% P&L
  and across-fit variation. Average the five fits inside each market before
  bootstrapping market differences. Report the worst tail on individual fits.
- These comparisons are exploratory. Intervals describe the specific trained
  policies and simulated scenarios. Five seeds give limited evidence about
  training variability. The exercise does not test a live trading edge.

## Reproduction

Finish the [base study](../docs/study-method.md) first. With the deep extra
installed, run the following commands from the root directory.

```bash
for mode in posterior innovation; do
  .venv/bin/python experiments/fit.py --reward-mode "$mode" --workers 1 --out "runs/rewards/$mode"
done
.venv/bin/python experiments/reward_score.py --root runs/primary --out runs/rewards
```

Scores go to `runs/rewards/scores/<steps>/`. To run only a missing comparison
after an interruption, add `--budget 131072` or the relevant budget. The
[derivation and worked example](../docs/rewards.md) explain why controlling
the pre-fill position matters.
