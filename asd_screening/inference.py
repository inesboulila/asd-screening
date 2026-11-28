import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

from .preprocessing import clean_frame

TIER_LOW = "LOW_LIKELIHOOD"
TIER_MID = "INCONCLUSIVE"
TIER_HIGH = "REFER_FOR_ASSESSMENT"


def triage(p, lo, hi):
    p = np.asarray(p)
    return np.where(p < lo, TIER_LOW, np.where(p >= hi, TIER_HIGH, TIER_MID))


def build_shap_explainer(estimator, background):
    if isinstance(estimator, LogisticRegression):
        masker = shap.maskers.Independent(background, max_samples=len(background))
        return shap.LinearExplainer(estimator, masker)
    return shap.TreeExplainer(estimator)


def positive_class_shap(values):
    if isinstance(values, list):
        return np.asarray(values[1])
    values = np.asarray(values)
    return values[..., 1] if values.ndim == 3 else values


def validate_record(rec, art):
    missing = [f for f in art["features"] if f not in rec]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    for a in art["items"]:
        if rec[a] not in (0, 1):
            raise ValueError(f"{a} must be 0 or 1")
    lo, hi = art["age_range"]
    if not lo <= float(rec["age"]) <= hi:
        raise ValueError(f"age outside training range [{lo:.0f}, {hi:.0f}]")
    for c in art["categorical"]:
        if str(rec[c]).strip().lower() not in art["category_levels"][c]:
            raise ValueError(f"{c}: unseen level {rec[c]!r}; allowed {art['category_levels'][c]}")


def screen(rec, art, top_k=3):
    normalised = {k: (str(v).strip().lower() if k in art["categorical"] else v) for k, v in rec.items()}
    validate_record(normalised, art)
    row = clean_frame(pd.DataFrame([rec]))[art["features"]]
    p = float(art["calibrated"].predict_proba(row)[0, 1])
    t = art["thresholds"]

    base_pipe = art["base"]
    pre = base_pipe.named_steps["pre"]
    names = list(pre.get_feature_names_out())
    if "_explainer" not in art:
        bg = pd.DataFrame(pre.transform(art["shap_background"]), columns=names)
        art["_explainer"] = build_shap_explainer(base_pipe.named_steps["clf"], bg)
    row_p = pd.DataFrame(pre.transform(row), columns=names)
    contrib = positive_class_shap(art["_explainer"].shap_values(row_p))[0]
    order = np.argsort(-np.abs(contrib))[:top_k]
    return {
        "probability": round(p, 4),
        "tier": str(triage([p], t["t_lo"], t["t_hi"])[0]),
        "top_contributors": {names[j]: round(float(contrib[j]), 4) for j in order},
        "scope": "screening aid; not a diagnosis",
    }
