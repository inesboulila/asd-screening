import numpy as np
import pandas as pd

from .config import ITEMS, NUMERIC


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names and string values; map '?' / blanks to NaN."""
    out = df.copy()
    out.columns = out.columns.str.strip()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = (
                out[c].astype("string").str.strip().str.lower()
                .replace({"?": pd.NA, "": pd.NA, "nan": pd.NA})
                .astype(object)
                .where(lambda s: s.notna(), np.nan)
            )
    for c in ITEMS + NUMERIC:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out
