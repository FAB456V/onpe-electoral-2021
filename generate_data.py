import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

departamentos = [
    ("010000", "AMAZONAS", "norte"),
    ("020000", "ANCASH", "centro"),
    ("030000", "APURIMAC", "sur"),
    ("040000", "AREQUIPA", "sur"),
    ("050000", "AYACUCHO", "sur"),
    ("060000", "CAJAMARCA", "norte"),
    ("070000", "CALLAO", "lima"),
    ("080000", "CUSCO", "sur"),
    ("090000", "HUANCAVELICA", "centro"),
    ("100000", "HUANUCO", "centro"),
    ("110000", "ICA", "costa"),
    ("120000", "JUNIN", "centro"),
    ("130000", "LA LIBERTAD", "norte"),
    ("140000", "LAMBAYEQUE", "norte"),
    ("150000", "LIMA", "lima"),
    ("160000", "LORETO", "oriente"),
    ("170000", "MADRE DE DIOS", "oriente"),
    ("180000", "MOQUEGUA", "sur"),
    ("190000", "PASCO", "centro"),
    ("200000", "PIURA", "norte"),
    ("210000", "PUNO", "sur"),
    ("220000", "SAN MARTIN", "norte"),
    ("230000", "TACNA", "sur"),
    ("240000", "TUMBES", "norte"),
    ("250000", "UCAYALI", "oriente"),
]

tendencias = {
    "norte":   (0.58, 0.42),
    "sur":     (0.72, 0.28),
    "centro":  (0.65, 0.35),
    "lima":    (0.42, 0.58),
    "costa":   (0.45, 0.55),
    "oriente": (0.62, 0.38),
}

records = []
mesa_id = 1

for ubigeo, departamento, region in departamentos:
    n_mesas = random.randint(80, 400)
    castillo_base, fujimori_base = tendencias[region]

    for _ in range(n_mesas):
        electores = random.randint(150, 300)
        ausentismo = random.uniform(0.10, 0.25)
        votantes = int(electores * (1 - ausentismo))

        nulos   = int(votantes * random.uniform(0.01, 0.04))
        blancos = int(votantes * random.uniform(0.005, 0.02))
        validos = votantes - nulos - blancos

        variacion = random.uniform(-0.08, 0.08)
        castillo_prop = min(max(castillo_base + variacion, 0.05), 0.95)

        castillo  = int(validos * castillo_prop)
        fujimori  = validos - castillo

        records.append({
            "COD_UBIGEO":        ubigeo,
            "DEPARTAMENTO":      departamento,
            "REGION":            region.upper(),
            "NRO_MESA":          f"M{mesa_id:06d}",
            "ELECTORES_HABILES": electores,
            "TOTAL_VOTANTES":    votantes,
            "PEDRO_CASTILLO":    castillo,
            "KEIKO_FUJIMORI":    fujimori,
            "VOTOS_VALIDOS":     validos,
            "VOTOS_NULOS":       nulos,
            "VOTOS_BLANCOS":     blancos,
            "AUSENTISMO":        round(ausentismo * 100, 2),
        })
        mesa_id += 1

df = pd.DataFrame(records)

# Introducir valores nulos para practicar limpieza
idx_nulls = np.random.choice(df.index, size=50, replace=False)
df.loc[idx_nulls[:25], "AUSENTISMO"]        = None
df.loc[idx_nulls[25:], "ELECTORES_HABILES"] = None

df.to_csv("data/resultados_segunda_vuelta_2021.csv", index=False)
print(f"✅ Dataset generado: {len(df)} mesas de votación")
print(df.head())