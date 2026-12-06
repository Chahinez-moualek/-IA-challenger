import numpy as np
import pandas as pd
from mod_f import load_model, predict

# 1. Chargement du bundle sauvegardé
model = load_model()
assert isinstance(model, dict) and "models" in model, "Bundle invalide."
print("Horizons chargés :", model["horizons"])
print("Features attendues :", model["features"])

# 2. Chargement des données préparées
df_t = pd.read_parquet("../data/df_t_prepare.parquet")

# Choisit une batterie de test
bat_test_id = df_t["id_batterie"].dropna().unique()[-1]
hist_bat = (
    df_t[df_t["id_batterie"] == bat_test_id]
    .sort_values("age_days")
    .reset_index(drop=True)
)

# Coupe l'historique à 80 % pour simuler l'instant présent
cut_idx = max(2, int(len(hist_bat) * 0.8))
history_df = hist_bat.iloc[:cut_idx].copy()
future_df = hist_bat.iloc[cut_idx:].copy()

efc_actuel = float(history_df["EFC"].dropna().iloc[-1])
cibles_efc = [efc_actuel + 10.0, efc_actuel + 25.0, efc_actuel + 50.0]

preds = predict(model, history_df, cibles_efc)



print(f"\nBatterie {bat_test_id} | EFC courant : {efc_actuel:.1f}")
for efc_c, soh_p in zip(cibles_efc, preds):
    print(f"  Cible EFC = {efc_c:.1f} -> SoH prédit = {soh_p:.2f} %")

if len(future_df) > 0 and "soh_pct" in future_df.columns:
    print("\nAperçu des valeurs réelles suivantes :")
    print(future_df[["age_days", "EFC", "soh_pct"]].head(5))