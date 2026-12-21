"""Reajusta os estimadores originais não treinados, sem alterar o CART.

Execute a partir do back-end: python -m scripts.treinar_modelos
"""
import hashlib
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from schemas.analise import FEATURES

BASE = Path(__file__).resolve().parents[1]
CSV = BASE / "tests/data/maternal_health_risk.csv"
ML = BASE / "ML"
MAPA = {"low risk": 0, "mid risk": 1, "high risk": 2}
MODELOS = ("modelo_knn", "modelo_nb", "modelo_svm")
SEED = 7


def treinar():
    df = pd.read_csv(CSV)
    X, y = df[FEATURES], df["RiskLevel"].map(MAPA)
    # Registros com os mesmos seis atributos ficam juntos, evitando
    # vazamento por observações idênticas entre treino e teste.
    grupos = X.groupby(FEATURES, sort=False).ngroup()
    divisao = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    treino, teste = next(divisao.split(X, y, groups=grupos))
    assert set(grupos.iloc[treino]).isdisjoint(grupos.iloc[teste])
    for nome in MODELOS:
        # Os originais são pickles de confiança fornecidos pelo usuário.
        with (ML / "originais" / f"{nome}.pkl").open("rb") as arquivo:
            estimador = clone(pickle.load(arquivo))
        # KNN e SVM são sensíveis à escala. O scaler aprende somente no treino.
        # GaussianNB também recebe as variáveis na mesma escala padronizada.
        pipeline = make_pipeline(StandardScaler(), estimador)
        pipeline.fit(X.iloc[treino], y.iloc[treino])
        with (ML / f"{nome}.pkl").open("wb") as arquivo:
            pickle.dump(pipeline, arquivo, protocol=4)
    metadados = {
        "dataset_sha256": hashlib.sha256(CSV.read_bytes()).hexdigest(),
        "metodo": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=7), primeiro fold",
        "agrupamento": FEATURES,
        "treino": treino.tolist(),
        "teste": teste.tolist(),
        "modelos": list(MODELOS),
        "preprocessamento": "StandardScaler ajustado apenas no treino",
    }
    (BASE / "tests/data/divisao.json").write_text(
        json.dumps(metadados, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Treino: {len(treino)} registros; teste: {len(teste)} registros.")


if __name__ == "__main__":
    treinar()
