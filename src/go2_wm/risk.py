"""Train and calibrate pre-decision high-regret recognition from simulator-oracle labels.

Oracle outcomes are used only to construct targets and evaluation metrics. The
feature function reads planner outputs available before candidate execution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .splits import validate_manifest

FEATURES = (
    "predicted_margin",
    "best_predicted_cost",
    "candidate_cost_proxy_std",
    "mean_candidate_uncertainty",
    "max_candidate_uncertainty",
    "state_l2_norm",
    "state_max_abs",
)
FORBIDDEN = (
    "oracle", "regret", "residual", "actual", "future", "ground_truth",
    "simulator_cost", "label", "target",
)


def _features(row):
    """Build a fixed pre-decision feature vector; never inspect oracle fields."""
    scores = np.asarray(row["candidate_scores"], dtype=float)
    if scores.ndim != 1 or len(scores) < 2 or not np.isfinite(scores).all():
        raise ValueError("candidate_scores must contain at least two finite scores")
    info = row["candidate_info"]
    if len(info) != len(scores):
        raise ValueError("candidate_info and candidate_scores lengths differ")
    unc = np.asarray([x.get("uncertainty_proxy", 0.0) for x in info], dtype=float)
    if not np.isfinite(unc).all():
        raise ValueError("candidate uncertainty contains NaN or Inf")
    state = np.asarray(row["obs"], dtype=float)
    if state.ndim != 1 or not np.isfinite(state).all():
        raise ValueError("obs must be a finite one-dimensional pre-decision state")
    values = np.asarray([
        float(row.get("predicted_margin", 0.0)),
        float(np.min(scores)),
        float(np.std(scores)),
        float(np.mean(unc)),
        float(np.max(unc)),
        float(np.linalg.norm(state)),
        float(np.max(np.abs(state))) if state.size else 0.0,
    ], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("pre-decision feature vector contains NaN or Inf")
    return values


def load_labeled(path, epsilon=None):
    """Load decision rows and compute finite-set regret targets from oracle costs."""
    rows = []
    seen=set()
    with open(path) as stream:
        for line_number,line in enumerate(stream,1):
            if not line.strip():
                continue
            record = json.loads(line)
            did=record.get("decision_id")
            if not did or did in seen:
                raise ValueError(f"Missing or duplicate decision_id at line {line_number}")
            seen.add(did)
            oracle = record.get("oracle")
            if not isinstance(oracle, dict) or "candidate_costs" not in oracle:
                continue
            costs = np.asarray(oracle["candidate_costs"], dtype=float)
            scores = np.asarray(record["candidate_scores"], dtype=float)
            if (costs.ndim != 1 or costs.shape != scores.shape
                    or not np.isfinite(costs).all()):
                raise ValueError(f"Malformed oracle costs for {did}")
            selected = int(record["selected_candidate"])
            if selected < 0 or selected >= len(costs):
                raise ValueError(f"Invalid selected_candidate for {record['decision_id']}")
            regret = float(costs[selected] - np.min(costs))
            rows.append({
                "episode_id": record["episode_id"],
                "model_type": record.get("model_type"),
                "ood_profile": (record.get("source_metadata", {}).get("collection_spec", {}).get("profile")
                                or record.get("source_metadata", {}).get("randomization_profile", "id")),
                "features": _features(record).tolist(),
                "regret": regret,
                "label": None if epsilon is None else int(regret > epsilon),
                "decision_id": record["decision_id"],
            })
    if not rows:
        raise ValueError("No valid oracle-labeled decisions; check Phase 8 output and candidate_costs")
    return rows


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def predict_risk_probability(row, checkpoint_or_payload):
    """Predict high-regret probability using pre-decision features only."""
    payload = (
        json.loads(Path(checkpoint_or_payload).read_text(encoding="utf-8"))
        if isinstance(checkpoint_or_payload, (str, Path))
        else dict(checkpoint_or_payload)
    )
    if payload.get("model_type") != "linear_logistic_predecision_regret":
        raise ValueError("Unsupported risk checkpoint model_type")
    if payload.get("feature_names") != list(FEATURES):
        raise ValueError("Risk checkpoint feature schema does not match this code")
    features = _features(row)
    mean = np.asarray(payload.get("mean"), dtype=np.float64)
    std = np.asarray(payload.get("std"), dtype=np.float64)
    weights = np.asarray(payload.get("weights"), dtype=np.float64)
    bias = float(payload.get("bias"))
    if (mean.shape != features.shape or std.shape != features.shape
            or weights.shape != features.shape or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or np.any(std <= 0)
            or not np.isfinite(weights).all() or not np.isfinite(bias)):
        raise ValueError("Risk checkpoint has invalid feature normalization or weights")
    probability = float(_sigmoid(((features - mean) / std) @ weights + bias))
    if not np.isfinite(probability):
        raise ValueError("Risk checkpoint produced a non-finite probability")
    return probability


def _fit(X, y, steps=5000, lr=0.03, l2=1e-3):
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(steps):
        p = _sigmoid(X @ w + b)
        error = p - y
        w -= lr * ((X.T @ error) / len(y) + l2 * w)
        b -= lr * error.mean()
    return w, b


def _rank_metrics(y, prob):
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    auroc = None
    auprc = None
    if positives and negatives:
        pos, neg = prob[y == 1], prob[y == 0]
        auroc = float(
            ((pos[:, None] > neg[None, :]).sum()
             + 0.5 * (pos[:, None] == neg[None, :]).sum())
            / (len(pos) * len(neg))
        )
    if positives:
        order = np.argsort(-prob, kind="stable")
        ranked = y[order]
        precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
        auprc = float(np.sum(precision * ranked) / positives)
    return auroc, auprc


def _calibration_bins(y, prob, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = []
    for index in range(bins):
        mask = ((prob >= edges[index]) &
                ((prob < edges[index + 1]) if index < bins - 1 else (prob <= 1.0)))
        if mask.any():
            result.append({
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": int(mask.sum()),
                "mean_predicted_probability": float(prob[mask].mean()),
                "observed_positive_rate": float(y[mask].mean()),
            })
    return result


def _threshold_metrics(y, pred, score):
    """Classification/ranking metrics for raw-score baselines (not probabilities)."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    score = np.asarray(score, dtype=np.float64)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    auroc, auprc = _rank_metrics(y, score)
    return {
        "n": len(y), "positives": int(y.sum()),
        "prevalence": float(np.mean(y)),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "false_positive_rate": fp / max(fp + tn, 1),
        "false_negative_rate": fn / max(fn + tp, 1),
        "auroc": auroc, "auprc": auprc,
    }


def _best_f1_threshold(y, score):
    """Select a raw-score threshold using validation labels only."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=np.float64)
    if y.ndim != 1 or score.shape != y.shape or not np.isfinite(score).all():
        raise ValueError("threshold selection expects finite, same-shaped 1-D arrays")
    candidates = np.unique(np.concatenate((score, [
        np.nextafter(score.min(), -np.inf), np.nextafter(score.max(), np.inf)
    ])))
    best = (-1.0, float(candidates[-1]))
    for threshold in candidates:
        pred = score >= threshold
        tp = int(np.sum((y == 1) & pred))
        fp = int(np.sum((y == 0) & pred))
        fn = int(np.sum((y == 1) & ~pred))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        candidate = (float(f1), float(threshold))
        best = max(best, candidate)
    return best[1]


def _metrics(y, pred, prob):
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    auroc, auprc = _rank_metrics(y, prob)
    bins=_calibration_bins(y,prob)
    ece=float(sum(row["count"]/len(y)*abs(row["mean_predicted_probability"]-
                                            row["observed_positive_rate"]) for row in bins))
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "prevalence": float(np.mean(y)),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "false_positive_rate": fp / max(fp + tn, 1),
        "false_negative_rate": fn / max(fn + tp, 1),
        "brier": float(np.mean((prob - y) ** 2)),
        "log_loss": float(-np.mean(y*np.log(np.clip(prob,1e-12,1.0))
                                   +(1-y)*np.log(np.clip(1-prob,1e-12,1.0)))),
        "ece": ece,
        "auroc": auroc,
        "auprc": auprc,
        "calibration_bins": bins,
    }


def _risk_coverage(regret, probability, points=20):
    order=np.argsort(probability,kind="stable")
    result=[]
    for fraction in np.linspace(0.05,1.0,points):
        count=max(1,int(np.ceil(len(order)*fraction)))
        kept=order[:count]
        result.append({"coverage":float(count/len(order)),"mean_regret":float(np.mean(regret[kept]))})
    return result


def _episode_bootstrap(rows, y, prob, samples=1000, seed=2026):
    episodes=sorted({r["episode_id"] for r in rows})
    if len(episodes)<2: return {"episodes":len(episodes),"samples":0,"intervals":{}}
    by_episode={eid:np.asarray([i for i,r in enumerate(rows) if r["episode_id"]==eid],dtype=int)
                for eid in episodes}
    rng=np.random.default_rng(seed); values={"brier":[],"log_loss":[],"ece":[],
                                            "auroc":[],"auprc":[]}
    for _ in range(samples):
        chosen=rng.choice(episodes,size=len(episodes),replace=True)
        idx=np.concatenate([by_episode[eid] for eid in chosen])
        yy=y[idx]; pp=np.clip(prob[idx],1e-12,1-1e-12)
        values["brier"].append(float(np.mean((pp-yy)**2)))
        values["log_loss"].append(float(-np.mean(yy*np.log(pp)+(1-yy)*np.log(1-pp))))
        bins=_calibration_bins(yy,pp)
        values["ece"].append(float(sum(b["count"]/len(yy)*abs(b["mean_predicted_probability"]-
                                                               b["observed_positive_rate"]) for b in bins)))
        auroc,auprc=_rank_metrics(yy,pp)
        if auroc is not None: values["auroc"].append(auroc)
        if auprc is not None: values["auprc"].append(auprc)
    return {"episodes":len(episodes),"samples":samples,
            "intervals":{key:{"lower_2_5":float(np.quantile(v,.025)),
                              "upper_97_5":float(np.quantile(v,.975))}
                         for key,v in values.items() if v}}


def train_risk(decisions, split_file, output, epsilon=None, epsilon_quantile=0.90):
    """Fit on train episodes; choose epsilon and probability threshold on validation."""
    explicit_epsilon_was_set = epsilon is not None
    if epsilon is not None and (not np.isfinite(epsilon) or epsilon < 0):
        raise ValueError("epsilon must be finite and non-negative")
    if not 0.0 < epsilon_quantile < 1.0:
        raise ValueError("epsilon_quantile must be between zero and one")
    split_manifest=json.loads(Path(split_file).read_text())
    validate_manifest(split_manifest)
    split = split_manifest["splits"]
    rows = load_labeled(decisions, epsilon=None)
    known=set().union(*(set(ids) for ids in split.values()))
    unknown=sorted({row["episode_id"] for row in rows}-known)
    if unknown:
        raise ValueError(f"Decision rows reference episodes outside the split manifest: {unknown[:10]}")
    source_model_types = {row.get("model_type") for row in rows}
    if len(source_model_types) > 1:
        raise ValueError(
            "Train separate risk estimators per world-model architecture; "
            f"found {sorted(str(value) for value in source_model_types)}"
        )
    source_model_type = next(iter(source_model_types)) if source_model_types else None

    def group(name):
        allowed = set(split.get(name, []))
        return [row for row in rows if row["episode_id"] in allowed]

    train_rows, val_rows = group("train"), group("validation")
    if not train_rows or not val_rows:
        raise ValueError("Need oracle-labeled train and validation episodes")
    # Default epsilon is selected from validation regret only. The explicit
    # epsilon option is for a pre-registered cost threshold fixed before test.
    if epsilon is None:
        epsilon = float(np.quantile([r["regret"] for r in val_rows], epsilon_quantile))
    for row in rows:
        row["label"] = int(row["regret"] > epsilon)
    train_rows, val_rows = group("train"), group("validation")
    X = np.asarray([r["features"] for r in train_rows])
    y = np.asarray([r["label"] for r in train_rows], dtype=float)
    if len(np.unique(y)) < 2:
        raise ValueError("Training labels contain only one class; collect more diverse oracle decisions")
    mean, std = X.mean(0), X.std(0).clip(1e-6)
    weights, bias = _fit((X - mean) / std, y)
    xv = np.asarray([r["features"] for r in val_rows])
    yv = np.asarray([r["label"] for r in val_rows], dtype=int)
    pv = _sigmoid(((xv - mean) / std) @ weights + bias)
    thresholds = np.linspace(0.05, 0.95, 91)
    scored = [
        (2 * ((pv >= threshold) * yv).sum()
         / max((pv >= threshold).sum() + yv.sum(), 1), threshold)
        for threshold in thresholds
    ]
    _, probability_threshold = max(scored, key=lambda item: (item[0], item[1]))
    uncertainty_score = xv[:, FEATURES.index("max_candidate_uncertainty")]
    margin_risk_score = -xv[:, FEATURES.index("predicted_margin")]
    baseline_thresholds = {
        "uncertainty_only": float(_best_f1_threshold(yv, uncertainty_score)),
        "decision_margin_only": float(_best_f1_threshold(yv, margin_risk_score)),
    }
    baseline_validation = {
        "uncertainty_only": _threshold_metrics(
            yv, (uncertainty_score >= baseline_thresholds["uncertainty_only"]).astype(int),
            uncertainty_score,
        ),
        "decision_margin_only": _threshold_metrics(
            yv, (margin_risk_score >= baseline_thresholds["decision_margin_only"]).astype(int),
            margin_risk_score,
        ),
    }
    payload = {
        "model_type": "linear_logistic_predecision_regret",
        "source_model_type": source_model_type,
        "feature_names": list(FEATURES),
        "weights": weights.tolist(),
        "bias": float(bias),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "probability_threshold": float(probability_threshold),
        "baseline_thresholds": baseline_thresholds,
        "validation_baselines": baseline_validation,
        "regret_epsilon": float(epsilon),
        "epsilon_selection": (
            {"method": "validation_regret_quantile", "quantile": epsilon_quantile}
            if epsilon_quantile is not None and not explicit_epsilon_was_set else
            {"method": "pre_registered_fixed_value"}
        ),
        "split_file": str(split_file),
        "training_decisions": len(train_rows),
        "validation_decisions": len(val_rows),
        "validation_metrics": _metrics(yv, (pv >= probability_threshold).astype(int), pv),
        "feature_policy": "Pre-decision candidate/model diagnostics and current observation only.",
    }
    out = Path(output)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing risk checkpoint: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2))
    return payload


def evaluate_risk(decisions, split_file, checkpoint, split_name="test_id"):
    payload = json.loads(Path(checkpoint).read_text())
    split_manifest=json.loads(Path(split_file).read_text())
    validate_manifest(split_manifest)
    ids = set(split_manifest["splits"].get(split_name, []))
    rows = [row for row in load_labeled(decisions, payload["regret_epsilon"])
            if row["episode_id"] in ids]
    expected_source = payload.get("source_model_type")
    actual_sources = {row.get("model_type") for row in rows}
    if expected_source is not None and actual_sources and actual_sources != {expected_source}:
        raise ValueError(
            f"Risk checkpoint was trained for {expected_source!r}, not {actual_sources!r}"
        )
    if not rows:
        raise ValueError(f"No labeled decisions for {split_name}")
    X = np.asarray([row["features"] for row in rows])
    y = np.asarray([row["label"] for row in rows], dtype=int)
    prob = _sigmoid(
        ((X - np.asarray(payload["mean"])) / np.asarray(payload["std"]))
        @ np.asarray(payload["weights"]) + payload["bias"]
    )
    threshold = float(payload["probability_threshold"])
    report = _metrics(y, (prob >= threshold).astype(int), prob)
    regrets=np.asarray([row["regret"] for row in rows],dtype=float)
    report["risk_coverage_curve"]=_risk_coverage(regrets,prob)
    report["episode_bootstrap_95pct"]=_episode_bootstrap(rows,y,prob)
    profiles={}
    for profile in sorted({str(row["ood_profile"]) for row in rows}):
        indices=np.asarray([i for i,row in enumerate(rows) if str(row["ood_profile"])==profile])
        if len(indices):
            profiles[profile]={**_metrics(y[indices],(prob[indices]>=threshold).astype(int),prob[indices]),
                               "episodes":len({rows[i]["episode_id"] for i in indices})}
    report["per_profile"]=profiles
    baseline_thresholds = payload.get("baseline_thresholds", {})
    baseline_reports = {}
    if "uncertainty_only" in baseline_thresholds:
        score = X[:, FEATURES.index("max_candidate_uncertainty")]
        cutoff = float(baseline_thresholds["uncertainty_only"])
        baseline_reports["uncertainty_only"] = {
            "threshold": cutoff,
            **_threshold_metrics(y, (score >= cutoff).astype(int), score),
        }
    if "decision_margin_only" in baseline_thresholds:
        score = -X[:, FEATURES.index("predicted_margin")]
        cutoff = float(baseline_thresholds["decision_margin_only"])
        baseline_reports["decision_margin_only"] = {
            "threshold": cutoff,
            **_threshold_metrics(y, (score >= cutoff).astype(int), score),
        }
    report.update({
        "split": split_name,
        "regret_epsilon": payload["regret_epsilon"],
        "threshold": threshold,
        "decision_aware_model": dict(report),
        "baselines": baseline_reports,
        "note": "Oracle outcomes construct labels only; no oracle costs, future outcomes, residuals or regret are model inputs.",
    })
    return report


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--decisions", required=True)
    train_parser.add_argument("--split", required=True)
    train_parser.add_argument("--output", default="checkpoints/risk.json")
    train_parser.add_argument("--epsilon", type=float, default=None,
                              help="Optional pre-registered fixed regret threshold; default selects validation quantile.")
    train_parser.add_argument("--epsilon-quantile", type=float, default=0.90)
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("--decisions", required=True)
    eval_parser.add_argument("--split", required=True)
    eval_parser.add_argument("--checkpoint", required=True)
    eval_parser.add_argument("--split-name", default="test_id")
    eval_parser.add_argument("--output", default="outputs/risk_metrics.json")
    args = parser.parse_args()
    if args.cmd == "train":
        result = train_risk(args.decisions, args.split, args.output,
                            args.epsilon, args.epsilon_quantile)
    else:
        result = evaluate_risk(args.decisions, args.split, args.checkpoint, args.split_name)
        output = Path(args.output)
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing risk report: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
