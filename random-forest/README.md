# random-forest test data

**Circuit:** `random-forest` · inference · `v1` ·
id `0x1314980f3f0ca6f2163330f416d63e02dda2729f0daefd50f1a92b6e4fe6b61e`

Per-row evaluation of a decision-tree ensemble where **both sides stay private**: the
feature rows are secret-shared by the data owner(s) and the model parameters (node
thresholds, leaf scores) are secret-shared by the host. Only the **topology** (tree
count, depth, classes, which feature each node tests) and the final per-row class
scores are public.

Each dataset is a **feature-only CSV** (no outcome column) plus a `*.model.json`
holding the secret-shared model.

**Param flattening (canonical, `circuits-spec param_count`):** all node thresholds
first (tree-major, level-order within a tree), then all leaf scores (tree-major /
leaf-major / class-minor). **Tree semantics:** strict `feature < threshold` goes
**left**; a leaf-index bit (MSB = root level) of `1` means the path went **right**.
**Units contract:** no normalization — thresholds and feature data share units and
every value must satisfy `|v| < 2^40`.

---

## `canonical_fraud_screening.{csv,model.json}` — fraud-screening bureau

**Use case.** A fraud-screening bureau scores a bank's transactions against its
proprietary model. The bank never sees the bureau's thresholds; the bureau never sees
the transactions.

**Files.** `canonical_fraud_screening.csv` — 40 feature rows, 5 columns (no outcome);
`canonical_fraud_screening.model.json` — 2 trees, depth 2, **3 classes** (0 = low,
1 = medium, 2 = high risk), one-hot leaves ⇒ vote counts.

| Feature column (index) | Range |
|---|---|
| `amount` (0) | 5–4,000 |
| `hour_of_day` (1) | 0–23 |
| `num_prior_txns` (2) | 0–60 |
| `account_age_days` (3) | 1–3,000 |
| `merchant_risk` (4) | 0–100 |

The model's `feature_indices` are `[0,4,4, 0,4,4]`: both trees split on `amount`
(root) then `merchant_risk` (children) at staggered thresholds, so low amount + low
risk ⇒ class 0, high amount + high risk ⇒ class 2, mixed ⇒ class 1.

**Conformance.**
- ✅ **Inference shape** — feature columns only; **no outcome** in the CSV.
- ✅ **Model supplied separately** as a `ModelDescriptor`; topology is public, the
  `params` are the secret payload.
- ✅ **`feature_indices` ∈ [0, 5)** — every node addresses a real feature column.
- ✅ **`params.length == 30`** = `trees·(nodes + leaves·classes)` = `2·(3 + 4·3)` —
  6 thresholds + 24 leaf scores, in canonical order.
- ✅ **Units shared, `|v| < 2^40`** — thresholds (e.g. `amount < 2000`) are in the
  same units as the feature data.
- ✅ **Varied predictions** — outputs span all three classes (not a degenerate model).

**Ground truth** (from the reference walk in `generate.py`): expected predictions for
the first six rows are `[0, 1, 1, 1, 1, 1]`; the class histogram over all 40 rows is
**7 low / 23 medium / 10 high**. With one-hot leaves the per-row `scores` are vote
counts (sum = 2) and `class_probabilities` are vote shares.

---

## `edge_regression_forest.{csv,model.json}` — insurance expected-loss

**Use case.** An insurer estimates the **expected loss amount** for incoming claims
using a regression forest — a continuous prediction, not a class.

**Files.** `edge_regression_forest.csv` — 40 feature rows, 4 columns;
`edge_regression_forest.model.json` — 2 trees, depth 2, **`classes: 1`** with
**real-valued leaves**.

| Feature column (index) | Range |
|---|---|
| `claim_amount` (0) | 200–18,000 |
| `vehicle_age` (1) | 0–20 |
| `driver_age` (2) | 18–80 |
| `prior_claims` (3) | 0–6 |

**What boundary it exercises.** This is the documented **regression-forest** mode:
set `classes: 1` with real-valued leaf scores. The per-row `scores` then carry the
tree-summed ensemble output (here, an expected-loss figure), and **`predictions` is
omitted** (there is no class to argmax).

**Conformance.** Same inference checklist as the canonical, with `classes: 1` and
real leaves; `params.length == 14` = `2·(3 + 4·1)` (6 thresholds + 8 leaves).

**Ground truth.** Expected `scores` for the first six rows:
`[3000, 3000, 4100, 2400, 4100, 2600]` (sum of the two selected leaf values per row).

---

## How to run

`/execute` request (the host, as model supplier):

```json
{
  "circuit_name": "random-forest",
  "predictor_columns": ["amount", "hour_of_day", "num_prior_txns", "account_age_days", "merchant_risk"],
  "outcome_column": "",
  "model": { "public": { "Forest": { /* … */ } }, "params": [ /* … */ ] }
}
```

Other participants send only `model_public` (the topology) and contribute feature
rows. Result: `scores` (per-row class scores / regression output), `predictions`
(argmax class; omitted for `classes: 1`), `class_probabilities` (vote share, when the
scores form a distribution).

### Load into the dashboard (ModelBuilder Import)

`*.model.json` is exactly what `ModelBuilder`'s **Export** emits and **Import**
accepts, so a host can load a ready-made model instead of hand-building it:

1. Create a collaboration with circuit **Random Forest** and upload the feature CSV.
2. Select the predictor columns **in the CSV's column order** — for the canonical
   set: `amount, hour_of_day, num_prior_txns, account_age_days, merchant_risk`. The
   model's `feature_indices` are resolved against this selection order, so the order
   must match for the nodes to test the intended columns.
3. In **ModelBuilder**, click **Import** and choose the dataset's `*.model.json`. The
   UI validates it (`validateModelDescriptor`) and shows the param count and the
   shape-aware row cap.

The turnkey live harness is `matter-ml/bench/orchestrate.py --circuit random-forest`
(it secret-shares a built-in 2-tree forest over its income features).
