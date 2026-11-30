"""Genera barca_partidos.csv: dataset SIMULADO de 60 partidos del FC Barcelona,
con problemas de calidad diseñados a propósito (nulos y valores atípicos)."""
import numpy as np, pandas as pd

rng = np.random.default_rng(11)
n = 60
comp = rng.choice(["LaLiga", "Champions", "Copa del Rey"], n, p=[0.6, 0.3, 0.1])
sede = rng.choice(["Local", "Visitante"], n)
rival = rng.choice(["Top 6", "Resto"], n, p=[0.35, 0.65])
descanso = rng.integers(2, 9, n)

# Tipo de partido latente: 0 trabado, 1 equilibrado, 2 arrollador
tipo = rng.choice([0, 1, 2], n, p=[0.3, 0.4, 0.3])
# Menos descanso y rival fuerte empujan hacia partidos trabados
tipo = np.where((descanso <= 3) & (rng.random(n) < 0.6), 0, tipo)
tipo = np.where((rival == "Top 6") & (tipo == 2) & (rng.random(n) < 0.5), 1, tipo)

posesion = np.array([54, 61, 69])[tipo] + rng.normal(0, 2.5, n)
tiros = np.clip(np.array([9, 15, 22])[tipo] + rng.normal(0, 2, n), 4, None).round()
xg = np.clip(0.09 * tiros + 0.12 * (np.minimum(descanso, 6) - 4)
             + np.where(sede == "Local", 0.15, 0) + rng.normal(0, 0.25, n), 0.3, None).round(2)
tiros_puerta = np.clip((0.4 * tiros + rng.normal(0, 1.2, n)).round(), 1, None)
goles_favor = rng.poisson(np.clip(0.30 * tiros_puerta + 0.35 * xg - 0.3, 0.2, None))
goles_contra = rng.poisson(np.where(rival == "Top 6", 1.3, 0.7))
pases_pct = np.clip(np.array([83, 88, 92])[tipo] + rng.normal(0, 1.5, n), 75, 96).round(1)
km = np.clip(np.array([108, 111, 113])[tipo] + rng.normal(0, 2, n)
             - 0.8 * np.clip(4 - descanso, 0, None), 100, None).round(1)

df = pd.DataFrame(dict(
    partido=np.arange(1, n + 1), competicion=comp, sede=sede, rival_tipo=rival,
    dias_descanso=descanso, posesion=posesion.round(1), tiros=tiros,
    tiros_puerta=tiros_puerta, xg=xg, pases_pct=pases_pct, km_recorridos=km,
    goles_favor=goles_favor, goles_contra=goles_contra))

# --- Problemas de calidad diseñados ---
for col, k in [("posesion", 6), ("tiros_puerta", 5), ("pases_pct", 4), ("km_recorridos", 3)]:
    df.loc[rng.choice(n, k, replace=False), col] = np.nan      # nulos
df.loc[11, "tiros"] = 48            # error de captura
df.loc[27, "km_recorridos"] = 152.0 # sensor defectuoso
df.loc[40, ["goles_favor", "xg", "tiros", "tiros_puerta"]] = [8, 4.9, 30, 14]  # goleada real

df.to_csv("barca_partidos.csv", index=False)
