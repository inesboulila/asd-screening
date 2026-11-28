import numpy as np
import pandas as pd
import pytest

from asd_screening import ITEMS, clean_frame, triage, validate_record

ART = {
    "features": ITEMS + ["age", "gender", "jaundice", "austim"],
    "items": ITEMS,
    "categorical": ["gender", "jaundice", "austim"],
    "category_levels": {"gender": ["f", "m"], "jaundice": ["no", "yes"], "austim": ["no", "yes"]},
    "age_range": (17.0, 90.0),
}


def valid_record(**over):
    rec = {a: 0 for a in ITEMS}
    rec.update(age=30, gender="m", jaundice="no", austim="no")
    rec.update(over)
    return rec


def test_clean_frame_maps_placeholders_and_case():
    df = pd.DataFrame({
        " ethnicity ": ["Others", "others", "?", " Middle Eastern "],
        "A1_Score": ["1", "0", "1", "0"],
    })
    out = clean_frame(df)
    assert list(out.columns) == ["ethnicity", "A1_Score"]
    assert out["ethnicity"].tolist()[:2] == ["others", "others"]
    assert pd.isna(out["ethnicity"].iloc[2])
    assert out["ethnicity"].iloc[3] == "middle eastern"
    assert out["A1_Score"].dtype.kind in "if"


def test_triage_tiers():
    tiers = triage([0.05, 0.3, 0.9], lo=0.2, hi=0.5)
    assert tiers.tolist() == ["LOW_LIKELIHOOD", "INCONCLUSIVE", "REFER_FOR_ASSESSMENT"]


def test_triage_collapsed_band_has_no_inconclusive():
    tiers = triage(np.linspace(0, 1, 101), lo=0.4, hi=0.4)
    assert "INCONCLUSIVE" not in set(tiers)


def test_validate_accepts_normalised_record():
    validate_record(valid_record(), ART)


@pytest.mark.parametrize("override", [
    {"A3_Score": 2},
    {"age": 5},
    {"age": 120},
    {"gender": "x"},
])
def test_validate_rejects_bad_input(override):
    with pytest.raises(ValueError):
        validate_record(valid_record(**override), ART)


def test_validate_rejects_missing_field():
    rec = valid_record()
    del rec["A1_Score"]
    with pytest.raises(ValueError):
        validate_record(rec, ART)
