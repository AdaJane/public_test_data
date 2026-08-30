# linear-regression test data

**Circuit:** `linear-regression` · training · `v2` ·
id `0x229174c4f5395de1e05a09e935b191b2938a540ef51e65e751b31012e5732454`

Collaborative OLS: participants pool secret-shared rows; the committee computes the
normal-equation moments (`XᵀX`, `Xᵀy`, `yᵀy`) in MPC; the agent solves for the
coefficients and derives `r_squared` / `rmse` over the *joined* dataset. You supply
numeric predictors + a **numeric** outcome; the agent min-max-normalizes predictors,
so raw units are fine.

---

## `canonical_salary.csv` — cross-firm salary modelling

**Use case.** Several firms estimate how experience, education, certifications, and
hours drive salary across their combined workforce — without any firm revealing a
single employee record.

**Files.** `canonical_salary.csv` — 120 rows, 4 predictors + outcome.

| Column | Role | Range |
|---|---|---|
| `years_experience` | predictor | 0–40 |
| `education_years` | predictor | 12–20 |
| `certifications` | predictor | 0–6 |
| `hours_per_week` | predictor | 35–55 |
| `annual_salary` | **outcome** | ~28k–160k |

**Conformance.**
- ✅ **Continuous numeric outcome** (`annual_salary`) — OLS regresses a real-valued
  target, not a class label.
- ✅ **≥ 1 numeric predictor** (4 here); predictors-first / outcome-last column order.
- ✅ **120 rows ≪** the `quick` preset cap (1,000/agent) — fits any preset.
- ✅ **No nulls**; all cells numeric.
- ✅ **Well-conditioned `XᵀX`** — the four predictors are not collinear, so the
  normal equations are non-degenerate and β is stable.
- ✅ **Magnitudes within the proven envelope** — same order as the bench's
  `linear_regression_income.csv`, so the Q16 moment accumulation stays well under the
  64-bit value ceiling.

**Ground truth.** Generated from
`salary = 25000 + 2200·exp + 3500·(edu−12) + 4200·cert + 280·(hours−35) + 𝒩(0, 3500)`.
A correct fit recovers these coefficients (intercept ≈ 25k after the education
offset) within the noise; `r_squared` should be high (strong signal).

---

## `edge_signed_fractional.csv` — business-unit profit margin

**Use case.** Business units jointly model how R&D, marketing, market share, and
pricing relate to **profit margin (%)** — a figure that is frequently **negative**
and always fractional.

**Files.** `edge_signed_fractional.csv` — 60 rows, 4 decimal predictors + signed outcome.

| Column | Role | Range |
|---|---|---|
| `rd_spend_ratio` | predictor | 0.00–0.30 |
| `marketing_ratio` | predictor | 0.00–0.40 |
| `market_share` | predictor | 0.02–0.60 |
| `price_index` | predictor | 0.80–1.50 |
| `profit_margin_pct` | **outcome** | ~ −22 … +38 (many negative) |

**What boundary it exercises.** Every value is **fractional**, and the outcome is
**genuinely signed** (≈⅓ of rows are negative). This stresses the fixed-point
contract specifically: negatives encode via two's-complement in the 64-bit value
slot, and small decimals round at the Q16 ulp (`2^-16`). It is otherwise a textbook
OLS problem — numeric predictors, numeric outcome — so it must fit cleanly.

**Conformance.** Same checklist as canonical, plus: ✅ signed outcome and ✅
sub-unit fractional predictors are valid OLS inputs (the agent normalizes predictors
and the ring handles signed Q16), demonstrating the encoding survives the round trip.

**Ground truth.**
`margin = −8.0 + 60·rd − 25·marketing + 30·share + 20·(price−1) + 𝒩(0, 2.0)`.

---

## How to run

`/execute` request shape (training):

```json
{
  "circuit_name": "linear-regression",
  "predictor_columns": ["years_experience", "education_years", "certifications", "hours_per_week"],
  "outcome_column": "annual_salary"
}
```

Result: `weights` (one per predictor, raw units), `intercept`, `r_squared`, `rmse`.

The turnkey live harness is `matter-ml/bench/orchestrate.py` (its built-in income
dataset runs against the 5-node mesh out of the box). To drive one of these CSVs,
point it at the file and match its `PREDICTORS` / `OUTCOME` to the columns above.
