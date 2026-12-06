from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MODEL_PATH = Path("../models/bundle_modeles_soh.joblib")


def load_model(path: str | Path = MODEL_PATH):
    return joblib.load(path)





def _preparer_derniere_ligne(
    df_hist: pd.DataFrame,
    features: list[str],
    cat_cols: list[str],
) -> pd.DataFrame:
    """Extrait la dernière observation et applique les types catégoriels attendus."""
    last_row = df_hist.iloc[[-1]][features].copy()
    for col in cat_cols:
        if col in last_row.columns:
            last_row[col] = last_row[col].astype("category")
    return last_row


def predict(model, history_df: pd.DataFrame, target_efc) -> np.ndarray:
    """
    Prédit le SoH (%) pour chaque valeur cible dans `target_efc`, dans le même ordre.
    Retourne un tableau numpy 1D.
    """
    if history_df is None or len(history_df) == 0:
        raise ValueError("history_df ne peut pas être vide.")

    targets = list(target_efc)
    if len(targets) == 0:
        return np.array([], dtype=float)

    modeles = model["models"]
    features = model["features"]
    horizons = sorted(model["horizons"]) 
    cat_cols = model.get("cat_cols") or []
    df_hist = history_df.copy()
    if "EFC" in df_hist.columns:
        df_hist = df_hist.sort_values("EFC").reset_index(drop=True)
    elif "age_days" in df_hist.columns:
        df_hist = df_hist.sort_values("age_days").reset_index(drop=True)

    last_row = _preparer_derniere_ligne(df_hist, features, cat_cols)

    horizons_arr = np.array(horizons, dtype=float)
    preds_horizons = np.array(
        [float(modeles[h].predict(last_row)[0]) for h in horizons],
        dtype=float,
    )

    # EFC courant (priorité à EFC courant, repli sur EFC_last_cu)
    if "EFC" in df_hist.columns and df_hist["EFC"].notna().any():
        current_efc = float(df_hist["EFC"].dropna().iloc[-1])
    elif "EFC_last_cu" in last_row.columns and pd.notna(last_row["EFC_last_cu"].iloc[0]):
        current_efc = float(last_row["EFC_last_cu"].iloc[0])
    else:
        current_efc = 0.0

    # SoH courant (priorité à soh_pct courant, repli sur soh_last_cu)
    if "soh_pct" in df_hist.columns and df_hist["soh_pct"].notna().any():
        soh_courant = float(df_hist["soh_pct"].dropna().iloc[-1])
    elif "soh_last_cu" in last_row.columns and pd.notna(last_row["soh_last_cu"].iloc[0]):
        soh_courant = float(last_row["soh_last_cu"].iloc[0])
    else:
        soh_courant = np.nan

    sorties = []
    for efc_cible in targets:
        delta_efc = max(0.0, float(efc_cible) - current_efc)

        if delta_efc <= horizons_arr[0]:
            if horizons_arr[0] > 0 and np.isfinite(soh_courant):
                poids = delta_efc / horizons_arr[0]
                val = (1.0 - poids) * soh_courant + poids * preds_horizons[0]
            else:
                val = preds_horizons[0]
        elif delta_efc >= horizons_arr[-1]:
            val = preds_horizons[-1]
        else:
            val = float(np.interp(delta_efc, horizons_arr, preds_horizons))

        sorties.append(val)

    return np.asarray(sorties, dtype=float).ravel()