# neural-network test data

**Circuit:** `neural-network` · inference · `v1` ·
id `0xce7acaa15507816d0efb08bae03e29127cfa49c9ada15308a3f0c5ed274385c9`

A two-layer MLP forward pass per row (`features → hidden (ReLU) → outputs`, **no
biases** in v1), ported from the zk-mpc `neural_network` example. The weight matrices
are secret-shared by the host; only the layer sizes are public.

Each dataset is a **feature-only CSV** (no outcome) plus a `*.model.json` holding the
secret-shared weights.

**Param flattening:** `W1` row-major `[feature][hidden]`, then `W2` row-major
`[hidden][output]`. **Units contract:** no normalization — weights and feature data
share units and every value must satisfy `|v| < 2^40`.

---

## `canonical_churn.{csv,model.json}` — vendor churn-risk MLP

**Use case.** A vendor applies its learned churn-risk MLP to a partner's confidential
customer features. The partner never sees the weights; the vendor never sees the
customers.

**Files.** `canonical_churn.csv` — 40 feature rows, 4 columns (no outcome);
`canonical_churn.model.json` — MLP `4 → 4 hidden (ReLU) → 2 outputs` (0 = stay,
1 = churn), **signed** weights.

| Feature column (index) | Range |
|---|---|
| `tenure_months` (0) | 1–72 |
| `monthly_spend` (1) | 10–500 |
| `support_tickets` (2) | 0–20 |
| `logins_last_month` (3) | 0–60 |

**Conformance.**
- ✅ **Inference shape** — feature columns only; **no outcome** in the CSV.
- ✅ **Model supplied separately** as a `ModelDescriptor`; `hidden`/`outputs` public,
  weights secret.
- ✅ **`params.length == 24`** = `features·hidden + hidden·outputs` = `4·4 + 4·2` —
  16 `W1` then 8 `W2`, row-major.
- ✅ **Signed weights** exercise the ReLU branch (`msb → b2a → select`) on both sides
  of zero.
- ✅ **No biases** (v1) — outputs are pure linear combinations of hidden activations.
- ✅ **Units shared, `|v| < 2^40`** — weights are small signed reals; un-normalized
  features stay well within the Q16 window.

**Ground truth** (reference forward pass in `generate.py`): expected `scores` for the
first four rows (each `[stay, churn]`):

```
[ 0.0837,  0.8817]   → churn
[ 0.8541,  0.0841]   → stay
[ 2.0466, -1.0974]   → stay
[-1.6292,  2.9448]   → churn
```

Over all 40 rows the argmax split is **20 stay / 20 churn**. `predictions` is the
per-row argmax.

---

## `edge_regression_head.{csv,model.json}` — predicted lifetime value

**Use case.** Predict a customer's **lifetime value (LTV)** — a single continuous
number — from engagement features, using an MLP regression head.

**Files.** `edge_regression_head.csv` — 40 feature rows, 4 columns;
`edge_regression_head.model.json` — MLP `4 → 4 hidden (ReLU) → **1 output**`.

| Feature column (index) | Range |
|---|---|
| `tenure_months` (0) | 1–72 |
| `monthly_spend` (1) | 10–500 |
| `num_purchases` (2) | 0–40 |
| `avg_order_value` (3) | 15–250 |

**What boundary it exercises.** With **`outputs: 1`** the network is a regression
head: the per-row `scores` are read **directly** as the predicted value and
**`predictions` is omitted** (argmax only applies when `outputs > 1`).

**Conformance.** Same inference checklist as the canonical, with `outputs: 1`;
`params.length == 20` = `4·4 + 4·1`.

**Ground truth.** Expected `scores` for the first six rows:
`[11.64, 13.21, 12.53, 12.93, 10.89, 12.48]`.

---

## How to run

`/execute` request (the host, as model supplier):

```json
{
  "circuit_name": "neural-network",
  "predictor_columns": ["tenure_months", "monthly_spend", "support_tickets", "logins_last_month"],
  "outcome_column": "",
  "model": { "public": { "Mlp": { "hidden": 4, "outputs": 2 } }, "params": [ /* … */ ] }
}
```

Other participants send only `model_public`. Result: `scores` (per-row output-layer
values — apply softmax client-side for probabilities, or read directly as a
regression head when `outputs: 1`), `predictions` (argmax class when `outputs > 1`).

### Load into the dashboard (ModelBuilder Import)

`*.model.json` is exactly what `ModelBuilder`'s **Export** emits and **Import**
accepts:

1. Create a collaboration with circuit **Neural Network (MLP)** and upload the
   feature CSV.
2. Select the predictor columns **in the CSV's column order** — for the canonical
   set: `tenure_months, monthly_spend, support_tickets, logins_last_month`. `W1`'s
   rows align with this selected-feature order, so the order must match.
3. In **ModelBuilder**, click **Import** and choose the dataset's `*.model.json`. The
   UI validates it and shows the param count (`4·4 + 4·2 = 24`) and the shape-aware
   row cap (`≈ 783 / hidden`).

The turnkey live harness is `matter-ml/bench/orchestrate.py --circuit neural-network`
(it secret-shares a built-in `4→4→2` signed-weight MLP over its income features).
