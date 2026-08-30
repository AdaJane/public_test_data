#!/usr/bin/env python3
"""Deterministically generate the matter-ml circuit test-data corpus.

Emits one canonical + one edge-case dataset for each of the four ML MPC
circuits (linear-regression, logistic-regression, random-forest,
neural-network), plus the secret-shared model descriptors the two inference
circuits need. Every dataset is shaped to conform to its circuit's input
contract (see the per-circuit README.md next to the data).

Pure standard library (no numpy): seeded `random.Random` makes the output
byte-stable across runs and Python versions, so `git diff` after a
regenerate is empty. Run from anywhere:

    python3 generate.py

The generator is self-validating: it re-checks every artifact against the
same rules the agent and the dashboard enforce (binary logistic labels,
canonical model param counts, feature-index ranges, the Q16 |v| < 2^40
window) and aborts loudly on any violation. It then prints the ground-truth
relationships and expected inference outputs that the READMEs cite.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

BASE = Path(__file__).resolve().parent

# --- fixed-point / circuit constants (mirror circuits-spec & inferenceModel.ts) ---
Q16_MAX_ABS = 2 ** 40            # agent validate_q16_range / dashboard Q16_MAX_ABS
LOGISTIC_BATCH_ROWS = 32         # circuits-spec LOGISTIC_BATCH_ROWS
LOGISTIC_ITERATIONS = 8          # circuits-spec LOGISTIC_ITERATIONS
LOGISTIC_LR = 0.5                # circuits-spec LOGISTIC_LEARNING_RATE
LINEAR_QUICK_CAP = 1_000         # circuits-spec preset row cap (quick) — training
INFERENCE_QUICK_CAP = 64         # inferenceModel.ts PRESET_ROW_CAPS.quick


# ============================== IO helpers ===============================

def write_csv(rel: str, header: list[str], rows: list[list]) -> Path:
    """Write a header + numeric rows; ints render without a decimal point."""
    path = BASE / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    cells = lambda r: ",".join(
        str(int(v)) if isinstance(v, int) else str(v) for v in r
    )
    path.write_text(header_line(header) + "".join(cells(r) + "\n" for r in rows))
    return path


def header_line(header: list[str]) -> str:
    return ",".join(header) + "\n"


def write_model(rel: str, model: dict) -> Path:
    """Write a ModelDescriptor exactly as the dashboard's ModelBuilder Export
    emits it: `{public, params}`, 2-space pretty-printed, trailing newline.
    Whole-valued params render without a trailing `.0` to match JS
    `JSON.stringify` number formatting byte-for-byte."""
    out = {**model, "params": [int(v) if float(v).is_integer() else v for v in model["params"]]}
    path = BASE / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    return path


def r2(x: float) -> float: return round(x, 2)
def r3(x: float) -> float: return round(x, 3)
def r4(x: float) -> float: return round(x, 4)


# ===================== model validation (mirror TS) ======================
# Mirrors datavisor_v2 src/lib/collaborate/inferenceModel.ts so the artifacts
# we emit are exactly what validateModelDescriptor() accepts on Import.

def nodes_per_tree(depth: int) -> int: return 2 ** depth - 1
def leaves_per_tree(depth: int) -> int: return 2 ** depth


def param_count(public: dict, n_features: int) -> int:
    if "Forest" in public:
        f = public["Forest"]
        return f["trees"] * (nodes_per_tree(f["depth"]) + leaves_per_tree(f["depth"]) * f["classes"])
    m = public["Mlp"]
    return n_features * m["hidden"] + m["hidden"] * m["outputs"]


def validate_descriptor(model: dict, n_features: int) -> None:
    public, params = model["public"], model["params"]
    if "Forest" in public:
        f = public["Forest"]
        assert f["trees"] >= 1 and f["depth"] >= 1 and f["classes"] >= 1, "forest dims ≥ 1"
        want_nodes = f["trees"] * nodes_per_tree(f["depth"])
        idx = f["feature_indices"]
        assert len(idx) == want_nodes, f"feature_indices {len(idx)} != {want_nodes}"
        assert all(0 <= i < n_features for i in idx), "feature index out of range"
    else:
        m = public["Mlp"]
        assert m["hidden"] >= 1 and m["outputs"] >= 1, "mlp dims ≥ 1"
    want = param_count(public, n_features)
    assert len(params) == want, f"params {len(params)} != param_count {want}"
    assert all(math.isfinite(v) for v in params), "params must be finite"
    assert all(abs(v) < Q16_MAX_ABS for v in params), "param exceeds Q16 |v| < 2^40"


def assert_q16_features(rows: list[list[float]]) -> None:
    assert all(abs(v) < Q16_MAX_ABS for row in rows for v in row), "feature exceeds Q16 window"


# ========================= reference evaluators ==========================
# Pure-python mirrors of the circuit semantics (see bench/orchestrate.py and
# compute-node/src/circuits/inference.rs) used to publish expected outputs.

def forest_walk(rows, public, params):
    """Per-row class scores: strict `feature < threshold` ⇒ left; leaf bit
    (MSB = root level) 1 ⇒ right. Params: thresholds (tree-major level-order)
    then leaf scores (tree-major / leaf-major / class-minor)."""
    f = public["Forest"]
    trees, depth, classes = f["trees"], f["depth"], f["classes"]
    fidx, nodes, leaves = f["feature_indices"], nodes_per_tree(depth), leaves_per_tree(depth)
    thresholds = params[: trees * nodes]
    leaf_scores = params[trees * nodes:]
    out = []
    for row in rows:
        scores = [0.0] * classes
        for t in range(trees):
            node, leaf = 0, 0
            for _ in range(depth):
                i = t * nodes + node
                left = row[fidx[i]] < thresholds[i]
                leaf = (leaf << 1) | (0 if left else 1)
                node = 2 * node + (1 if left else 2)
            for c in range(classes):
                scores[c] += leaf_scores[(t * leaves + leaf) * classes + c]
        out.append(scores)
    return out


def mlp_forward(rows, public, params, n_features):
    """W1 [feature][hidden] then W2 [hidden][output], row-major; ReLU hidden,
    no biases (v1)."""
    m = public["Mlp"]
    h, o = m["hidden"], m["outputs"]
    w1, w2 = params[: n_features * h], params[n_features * h:]
    out = []
    for row in rows:
        hid = [max(0.0, sum(row[ft] * w1[ft * h + j] for ft in range(n_features))) for j in range(h)]
        out.append([sum(hid[j] * w2[j * o + k] for j in range(h)) for k in range(o)])
    return out


def argmax(v: list[float]) -> int:
    return max(range(len(v)), key=lambda i: v[i])


def logistic_fit(rows, y):
    """Mirror of the v1 circuit + agent pipeline: min-max-normalize predictors,
    run the fixed mini-batch PL-sigmoid GD schedule, unnormalize β. Returns
    (weights, intercept, accuracy)."""
    cols = list(zip(*rows))
    mins = [min(c) for c in cols]
    rngs = [(max(c) - min(c)) or 1.0 for c in cols]
    norm = [[(v - m) / r for v, m, r in zip(row, mins, rngs)] for row in rows]
    d, n = len(cols) + 1, len(norm)
    beta = [0.0] * d
    for t in range(LOGISTIC_ITERATIONS):
        grad = [0.0] * d
        for i in range(LOGISTIC_BATCH_ROWS):
            row = norm[(t * LOGISTIC_BATCH_ROWS + i) % n]
            x = [1.0] + row
            z = sum(a * w for a, w in zip(x, beta))
            err = min(max(z + 0.5, 0.0), 1.0) - y[(t * LOGISTIC_BATCH_ROWS + i) % n]
            for j in range(d):
                grad[j] += x[j] * err
        beta = [beta[j] - LOGISTIC_LR * grad[j] / LOGISTIC_BATCH_ROWS for j in range(d)]
    weights = [beta[1 + j] / rngs[j] for j in range(len(cols))]
    intercept = beta[0] - sum(w * m for w, m in zip(weights, mins))
    preds = [1 if (intercept + sum(w * v for w, v in zip(weights, row))) > 0 else 0 for row in rows]
    acc = sum(int(p == t) for p, t in zip(preds, y)) / len(y)
    return weights, intercept, acc


# ============================ training data ==============================

def gen_linear_salary() -> dict:
    """Canonical OLS: cross-firm salary modelling. Continuous numeric outcome,
    well-conditioned, magnitudes within the proven income-CSV envelope."""
    rng = random.Random("linear-salary")
    b = dict(intercept=25_000, exp=2_200, edu=3_500, cert=4_200, hours=280)
    header = ["years_experience", "education_years", "certifications", "hours_per_week", "annual_salary"]
    rows = []
    for _ in range(120):
        exp = rng.randint(0, 40)
        edu = rng.choice([12, 14, 16, 18, 20])
        cert = rng.randint(0, 6)
        hours = rng.randint(35, 55)
        salary = (b["intercept"] + b["exp"] * exp + b["edu"] * (edu - 12)
                  + b["cert"] * cert + b["hours"] * (hours - 35) + rng.gauss(0, 3_500))
        salary = max(20_000, int(round(salary / 100.0)) * 100)
        rows.append([exp, edu, cert, hours, salary])
    assert len(rows) <= LINEAR_QUICK_CAP
    assert all(0 <= v < Q16_MAX_ABS for r in rows for v in r)
    write_csv("linear-regression/canonical_salary.csv", header, rows)
    return {"name": "canonical_salary", "rows": len(rows), "truth": b,
            "predictors": header[:-1], "outcome": header[-1]}


def gen_linear_signed() -> dict:
    """Edge OLS: business-unit profit margin (%) — decimal predictors and a
    genuinely signed outcome, exercising two's-complement + Q16 rounding."""
    rng = random.Random("linear-signed")
    header = ["rd_spend_ratio", "marketing_ratio", "market_share", "price_index", "profit_margin_pct"]
    b = dict(intercept=-8.0, rd=60.0, marketing=-25.0, share=30.0, price=20.0)
    rows, n_neg = [], 0
    for _ in range(60):
        rd = r3(rng.uniform(0.0, 0.30))
        mkt = r3(rng.uniform(0.0, 0.40))
        share = r3(rng.uniform(0.02, 0.60))
        price = r3(rng.uniform(0.80, 1.50))
        margin = (b["intercept"] + b["rd"] * rd + b["marketing"] * mkt
                  + b["share"] * share + b["price"] * (price - 1.0) + rng.gauss(0, 2.0))
        n_neg += margin < 0
        rows.append([rd, mkt, share, price, r2(margin)])
    assert n_neg >= 10, "edge dataset should contain clearly negative outcomes"
    write_csv("linear-regression/edge_signed_fractional.csv", header, rows)
    return {"name": "edge_signed_fractional", "rows": len(rows), "truth": b,
            "predictors": header[:-1], "outcome": header[-1], "negatives": n_neg}


def gen_logistic(name: str, n: int) -> dict:
    """Clinic complication-risk. Strictly binary outcome, separable signal.
    `n` rows: 120 (canonical, ≥ batch floor) or 20 (edge, below floor)."""
    rng = random.Random(f"logistic-{name}")
    header = ["age", "bmi", "systolic_bp", "glucose", "prior_events", "complication"]
    coef = dict(intercept=-5.6, age=0.05, bmi=0.12, systolic=0.03, glucose=0.04, prior=0.6)
    rows, y = [], []
    for _ in range(n):
        age = rng.randint(30, 80)
        bmi = round(rng.uniform(18.0, 40.0), 1)
        sys = rng.randint(100, 170)
        glu = rng.randint(80, 145)
        prior = rng.randint(0, 5)
        z = (coef["intercept"] + coef["age"] * age + coef["bmi"] * (bmi - 25)
             + coef["systolic"] * (sys - 120) + coef["glucose"] * (glu - 90)
             + coef["prior"] * prior + rng.gauss(0, 0.4))
        label = int(z > 0)
        rows.append([age, bmi, sys, glu, prior, label])
        y.append(label)
    assert set(y) == {0, 1}, "both classes must be present"
    assert all(v in (0, 1) for v in y), "outcome must be strictly {0,1}"
    rel = f"logistic-regression/{name}.csv"
    write_csv(rel, header, rows)
    info = {"name": name, "rows": n, "truth": coef, "predictors": header[:-1],
            "outcome": header[-1], "positives": sum(y)}
    if n >= LOGISTIC_BATCH_ROWS:
        feats = [r[:-1] for r in rows]
        w, b0, acc = logistic_fit(feats, y)
        info |= {"fit_weights": [r4(x) for x in w], "fit_intercept": r4(b0), "accuracy": r4(acc)}
        assert acc >= 0.6, f"GD accuracy {acc} below 0.6"
    return info


# =========================== inference data ==============================

def gen_forest_fraud() -> dict:
    """Canonical forest: fraud-screening bureau, 2 trees × depth 2 × 3 classes,
    one-hot leaves ⇒ vote counts. Feature columns only; model secret-shared."""
    rng = random.Random("forest-fraud")
    header = ["amount", "hour_of_day", "num_prior_txns", "account_age_days", "merchant_risk"]
    rows = []
    for _ in range(40):
        rows.append([
            r2(rng.uniform(5.0, 4_000.0)), rng.randint(0, 23), rng.randint(0, 60),
            rng.randint(1, 3_000), rng.randint(0, 100),
        ])
    # Both trees split on amount (root) then merchant_risk (children) at
    # staggered thresholds so they reinforce — low amount+risk ⇒ class 0 (low),
    # high amount+risk ⇒ class 2 (high), mixed ⇒ class 1 (medium). Independent
    # trees with one-hot leaves would tie constantly (ties resolve to the
    # lowest class), collapsing the spread. feature_indices: tree-major
    # level-order [root, child-left, child-right].
    public = {"Forest": {"trees": 2, "depth": 2, "classes": 3,
                         "feature_indices": [0, 4, 4, 0, 4, 4]}}
    thresholds = [2_000.0, 50.0, 50.0, 1_000.0, 30.0, 70.0]
    leaves = [  # tree-major / leaf-major / class-minor, one-hot votes
        1, 0, 0,  0, 1, 0,  0, 1, 0,  0, 0, 1,   # tree 0: low / med / med / high
        1, 0, 0,  0, 1, 0,  0, 1, 0,  0, 0, 1,   # tree 1: low / med / med / high
    ]
    model = {"public": public, "params": [*map(float, thresholds), *map(float, leaves)]}
    validate_descriptor(model, len(header))
    assert_q16_features(rows)
    write_csv("random-forest/canonical_fraud_screening.csv", header, rows)
    write_model("random-forest/canonical_fraud_screening.model.json", model)
    scores = forest_walk(rows, public, model["params"])
    preds = [argmax(s) for s in scores]
    assert len(set(preds)) >= 2, "predictions should vary across rows"
    return {"name": "canonical_fraud_screening", "rows": len(rows), "predictors": header,
            "public": public, "preds_head": preds[:6], "class_hist": _hist(preds, 3)}


def gen_forest_regression() -> dict:
    """Edge forest: insurance expected-loss regression forest (classes:1, real
    leaves). `scores` = ensemble output per row; predictions omitted."""
    rng = random.Random("forest-loss")
    header = ["claim_amount", "vehicle_age", "driver_age", "prior_claims"]
    rows = []
    for _ in range(40):
        rows.append([
            r2(rng.uniform(200.0, 18_000.0)), rng.randint(0, 20),
            rng.randint(18, 80), rng.randint(0, 6),
        ])
    public = {"Forest": {"trees": 2, "depth": 2, "classes": 1,
                         "feature_indices": [0, 1, 2, 3, 0, 2]}}
    thresholds = [5_000.0, 8.0, 30.0, 2.0, 10_000.0, 50.0]
    leaves = [800.0, 1_500.0, 3_200.0, 1_200.0,   # tree 0
              600.0, 2_400.0, 900.0, 1_800.0]      # tree 1
    model = {"public": public, "params": [*thresholds, *leaves]}
    validate_descriptor(model, len(header))
    assert_q16_features(rows)
    write_csv("random-forest/edge_regression_forest.csv", header, rows)
    write_model("random-forest/edge_regression_forest.model.json", model)
    scores = [s[0] for s in forest_walk(rows, public, model["params"])]
    return {"name": "edge_regression_forest", "rows": len(rows), "predictors": header,
            "public": public, "scores_head": [r2(s) for s in scores[:6]]}


def gen_mlp_churn() -> dict:
    """Canonical MLP: vendor churn-risk, 4 → 4 hidden (ReLU) → 2 outputs,
    signed weights. Feature columns only; weights secret-shared."""
    rng = random.Random("mlp-churn")
    header = ["tenure_months", "monthly_spend", "support_tickets", "logins_last_month"]
    rows = []
    for _ in range(40):
        rows.append([
            rng.randint(1, 72), r2(rng.uniform(10.0, 500.0)),
            rng.randint(0, 20), rng.randint(0, 60),
        ])
    public = {"Mlp": {"hidden": 4, "outputs": 2}}
    # Hidden 0 ≈ churn driver (many tickets, short tenure), hidden 1 ≈ loyalty
    # driver; spend feeds a low-gain shared unit so it stays in-contract without
    # dominating the un-normalized forward pass.
    w1 = [  # [feature][hidden], row-major
        -0.050, 0.040, 0.000, 0.010,    # tenure_months
        0.000, 0.000, 0.001, 0.000,     # monthly_spend
        0.300, -0.100, 0.000, 0.050,    # support_tickets
        -0.020, 0.030, 0.000, -0.010,   # logins_last_month
    ]
    w2 = [  # [hidden][output] -> (stay, churn)
        -0.5, 0.8,  0.7, -0.4,  0.1, 0.1,  0.2, -0.1,
    ]
    model = {"public": public, "params": [*w1, *w2]}
    validate_descriptor(model, len(header))
    assert_q16_features(rows)
    write_csv("neural-network/canonical_churn.csv", header, rows)
    write_model("neural-network/canonical_churn.model.json", model)
    out = mlp_forward(rows, public, model["params"], len(header))
    preds = [argmax(o) for o in out]
    assert len(set(preds)) >= 2, "argmax should vary across rows"
    return {"name": "canonical_churn", "rows": len(rows), "predictors": header,
            "public": public, "scores_head": [[r4(x) for x in o] for o in out[:4]],
            "class_hist": _hist(preds, 2)}


def gen_mlp_regression() -> dict:
    """Edge MLP: predicted customer lifetime value (outputs:1 regression head).
    `scores` read directly; predictions omitted."""
    rng = random.Random("mlp-ltv")
    header = ["tenure_months", "monthly_spend", "num_purchases", "avg_order_value"]
    rows = []
    for _ in range(40):
        rows.append([
            rng.randint(1, 72), r2(rng.uniform(10.0, 500.0)),
            rng.randint(0, 40), r2(rng.uniform(15.0, 250.0)),
        ])
    public = {"Mlp": {"hidden": 4, "outputs": 1}}
    w1 = [
        0.030, 0.010, -0.015, 0.020,
        0.006, 0.004, 0.002, -0.003,
        0.090, 0.040, -0.020, 0.060,
        0.005, 0.008, 0.003, -0.004,
    ]
    w2 = [1.2, 0.8, 0.5, 0.9]
    model = {"public": public, "params": [*w1, *w2]}
    validate_descriptor(model, len(header))
    assert_q16_features(rows)
    write_csv("neural-network/edge_regression_head.csv", header, rows)
    write_model("neural-network/edge_regression_head.model.json", model)
    out = [o[0] for o in mlp_forward(rows, public, model["params"], len(header))]
    return {"name": "edge_regression_head", "rows": len(rows), "predictors": header,
            "public": public, "scores_head": [r2(s) for s in out[:6]]}


def _hist(labels: list[int], k: int) -> list[int]:
    return [sum(int(v == c) for v in labels) for c in range(k)]


# ================================ main ===================================

def main() -> None:
    linear = [gen_linear_salary(), gen_linear_signed()]
    logistic = [gen_logistic("canonical_clinic_risk", 120),
                gen_logistic("edge_below_batch_floor", 20)]
    forest = [gen_forest_fraud(), gen_forest_regression()]
    mlp = [gen_mlp_churn(), gen_mlp_regression()]

    print("=== matter-ml test-data corpus generated (all checks passed) ===\n")
    for title, group in [("linear-regression", linear), ("logistic-regression", logistic),
                         ("random-forest", forest), ("neural-network", mlp)]:
        print(f"## {title}")
        for d in group:
            print(f"  {d['name']}: {d['rows']} rows")
            if "truth" in d:
                print(f"    ground-truth coefficients: {d['truth']}")
            if "fit_weights" in d:
                print(f"    GD β weights={d['fit_weights']} intercept={d['fit_intercept']} "
                      f"accuracy={d['accuracy']}")
            if "positives" in d:
                print(f"    positives={d['positives']}/{d['rows']} "
                      f"(below floor: {d['rows'] < LOGISTIC_BATCH_ROWS})")
            if "preds_head" in d:
                print(f"    expected predictions[:6]={d['preds_head']} class_hist={d['class_hist']}")
            if "class_hist" in d and "scores_head" in d:
                print(f"    expected scores[:4]={d['scores_head']} argmax_hist={d['class_hist']}")
            elif "scores_head" in d:
                print(f"    expected scores[:6]={d['scores_head']}")
        print()


if __name__ == "__main__":
    main()
