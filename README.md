# matter-ml circuit test data

A curated corpus for exercising each of the four ML MPC circuits end-to-end.
Every dataset is shaped to **conform to its circuit's input contract**, and each
per-circuit folder has a `README.md` that states the use case and maps each
requirement to how the data satisfies it.

`linear-regression` runs under the P4L protocol (`Z_2^64` ring, **Q16** fixed
point, dealer-based preprocessing with identifiable abort). The
logistic/forest/MLP circuits are live on the SPDZ2k (v1) engine — restored by
`feat/v1-circuits-restore` — alongside `linear-regression-v1`, the SPDZ2k
linear regression. Raw data never leaves a participant — the agent
secret-shares it; only the stated outputs are opened. Authoritative circuit reference:
[`matter-ml/docs/circuit-use-cases.md`](../../../matter-ml/docs/circuit-use-cases.md).

## Layout

| Circuit | Kind | Folder | Canonical | Edge case |
|---|---|---|---|---|
| `linear-regression` | training | [`linear-regression/`](linear-regression/) | `canonical_salary` | `edge_signed_fractional` |
| `logistic-regression` | training | [`logistic-regression/`](logistic-regression/) | `canonical_clinic_risk` | `edge_below_batch_floor` |
| `random-forest` | inference | [`random-forest/`](random-forest/) | `canonical_fraud_screening` | `edge_regression_forest` |
| `neural-network` | inference | [`neural-network/`](neural-network/) | `canonical_churn` | `edge_regression_head` |

The canonical dataset is a realistic, well-behaved use case; the edge case stays
fully in-contract but exercises a documented boundary (signed/fractional encoding,
the logistic batch-row floor, regression forests, single-output regression heads).

`linear_regression_income.csv` and `patient_health_outcomes.csv` at the top level
are the pre-existing samples (the bench default and a mixed-type fixture) — left
in place, not part of this corpus.

## Shared conventions

- **CSV:** header row, **numeric-only** cells, no nulls. **Training** datasets put
  predictors first and the outcome last; **inference** datasets carry feature
  columns *only* (no outcome) and ship a paired `*.model.json`.
- **Fixed point:** the agent encodes every value at **16 fractional bits** (`v × 2^16`)
  and min-max-normalizes predictors on the *training* path. The *inference* path
  applies **no normalization** — model params and feature data must share units, and
  every value must satisfy **`|v| < 2^40`** (Q16 comparison headroom).
- **Models (inference):** each `*.model.json` is a `ModelDescriptor`
  (`{ "public": {...}, "params": [...] }`) — the exact format the dashboard's
  `ModelBuilder` **Import** accepts and **Export** emits. See the inference READMEs
  for the param flattening order and how to load one into the collaborate flow.

## Regenerating

Everything here is produced by [`generate.py`](generate.py) (pure stdlib, seeded —
no numpy):

```bash
python3 generate.py
```

It is **deterministic** (re-running yields byte-identical files) and
**self-validating**: it re-checks binary logistic labels, model param counts,
feature-index ranges, and the `|v| < 2^40` window against the same rules the agent
and dashboard enforce, then prints the ground-truth relationships and expected
inference outputs the per-circuit READMEs cite.
