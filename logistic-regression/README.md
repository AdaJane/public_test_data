# logistic-regression test data

**Circuit:** `logistic-regression` · training · `v1` ·
id `0x61f985ae8c6378159054ef265a7009e820174c65bd95357dba4f3ea143e0bf36`

Collaborative binary classification by unrolled mini-batch gradient descent with the
SecureML 3-piece piecewise-linear sigmoid, entirely in MPC; only the final
coefficient vector β is opened. Hyperparameters are **fixed protocol constants**:
`T = 8` iterations, batch `B = 32`, learning rate `0.5`. You supply numeric
predictors (the agent min-max-normalizes) and an outcome that must be exactly
`{0, 1}`.

---

## `canonical_clinic_risk.csv` — pooled complication-risk model

**Use case.** Clinics fit a shared post-procedure **complication** risk model across
their combined patients without sharing any individual record.

**Files.** `canonical_clinic_risk.csv` — 120 rows, 5 predictors + binary outcome.

| Column | Role | Range |
|---|---|---|
| `age` | predictor | 30–80 |
| `bmi` | predictor | 18.0–40.0 |
| `systolic_bp` | predictor | 100–170 |
| `glucose` | predictor | 80–145 |
| `prior_events` | predictor | 0–5 |
| `complication` | **outcome** | `{0, 1}` |

**Conformance.**
- ✅ **Strictly binary outcome** — `complication` ∈ `{0, 1}` only (the agent rejects
  any non-`{0,1}` or missing label up front; silent imputation would poison the fit).
- ✅ **120 rows ≥ the `B = 32` batch floor** — a solo run clears the minimum.
- ✅ **Roughly balanced** — 68 positives / 120 (~57%), so neither class dominates.
- ✅ **Numeric predictors** in a sensible range for min-max normalization.
- ✅ **Separable signal** — there is a real logistic boundary, so the fixed 8-step
  GD schedule converges to a useful fit rather than noise.

**Ground truth.** Labels drawn from a logistic latent
`z = −5.6 + 0.05·age + 0.12·(bmi−25) + 0.03·(bp−120) + 0.04·(glu−90) + 0.6·prior`.
The v1 schedule (8 steps, batch 32, lr 0.5) reproduced in `generate.py` yields
**local accuracy ≈ 0.72** on this data — comfortably above the 0.6 floor the bench
asserts. Expect a *rough* fit: 8 GD steps is the v1 preprocessing-tier budget.

---

## `edge_below_batch_floor.csv` — below the batch-row floor

**Use case.** The same clinic model, but a single small clinic brings only 20 rows —
fewer than one gradient-descent batch.

**Files.** `edge_below_batch_floor.csv` — **20 rows** (same schema, binary outcome,
13 positives).

**What boundary it exercises.** The v1 batch schedule needs at least
`B = 32` **combined** rows. This dataset is intentionally **below the floor**:

- **Solo run → rejected.** With one participant and 20 < 32 rows the agent blocks the
  run up front. In the dashboard, `logisticPreflight` returns `level: "block"`
  ("needs at least 32 rows; this dataset has 20").
- **Multi-party participant → warns.** As one of several participants, 20 rows only
  **warns** — the pooled total across participants may still clear 32, so the run can
  proceed. `logisticPreflight` returns `level: "warn"`.

It is otherwise fully in-contract (strictly binary outcome, numeric predictors) — the
*only* thing that makes it special is the row count, which is the point.

---

## How to run

`/execute` request shape (training):

```json
{
  "circuit_name": "logistic-regression",
  "predictor_columns": ["age", "bmi", "systolic_bp", "glucose", "prior_events"],
  "outcome_column": "complication"
}
```

Result: `weights` (per predictor, raw units) + `intercept`, plus `local_accuracy` /
`local_log_loss` — the pooled model scored on **this agent's own rows**, computed
locally at zero MPC cost.

Live harness: `matter-ml/bench/orchestrate.py --circuit logistic-regression`
(it binarizes its income dataset at the median for a built-in demo). To drive
`canonical_clinic_risk.csv`, point `--csv` at it and set the predictors/outcome above;
`edge_below_batch_floor.csv` is best run as the smaller share of a 2-agent split to
demonstrate the warn-vs-block behaviour.
