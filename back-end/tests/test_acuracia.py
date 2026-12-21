"""Regressão de acurácia sobre a UCI (não representa validação clínica)."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import accuracy_score

from schemas.analise import FEATURES
from services.predicao import arquivos_modelos, prever_lote

DATA = Path(__file__).resolve().parent / "data"
REFERENCIAS = json.loads((DATA / "referencias_acuracia.json").read_text())
DIVISAO = json.loads((DATA / "divisao.json").read_text())
MODELOS = sorted(REFERENCIAS["resultados"])
MAPA = {"low risk": 0, "mid risk": 1, "high risk": 2}


@pytest.fixture(scope="module")
def base_uci():
    csv = DATA / "maternal_health_risk.csv"
    assert hashlib.sha256(csv.read_bytes()).hexdigest() == REFERENCIAS["dataset_sha256"]
    df = pd.read_csv(csv)
    X, y = df[FEATURES], df.RiskLevel.map(MAPA)
    assert len(X) == 1014 and not y.isna().any() and not X.isna().any().any()
    return X, y


def verificar_acuracia(nome, X, y, conjunto, record_property):
    modelo = arquivos_modelos()[nome]
    y_pred = prever_lote(X, modelo)
    acuracia = accuracy_score(y, y_pred)
    ref = REFERENCIAS["resultados"][nome][conjunto]
    tolerancia = REFERENCIAS["tolerancia_absoluta"]
    print(f"\n{nome:16s} | {conjunto:15s} | n={len(y):4d} | acurácia={acuracia:.2%}")
    record_property("modelo", nome)
    record_property("conjunto", conjunto)
    record_property("acuracia", acuracia)
    assert len(y) == ref["n"]
    # Limite de regressão: 1 ponto percentual abaixo da referência medida.
    # Não é um limite de qualidade clínica ou aprovação de desempenho.
    assert acuracia >= ref["acuracia"] - tolerancia, (
        f"{nome}: {acuracia:.2%} abaixo da referência {ref['acuracia']:.2%}"
    )


@pytest.mark.acuracia
@pytest.mark.parametrize("nome", MODELOS)
def test_acuracia_base_completa(nome, base_uci, record_property):
    X, y = base_uci
    verificar_acuracia(nome, X, y, "base_completa", record_property)


@pytest.mark.acuracia
@pytest.mark.parametrize("nome", DIVISAO["modelos"])
def test_acuracia_holdout(nome, base_uci, record_property):
    X, y = base_uci
    treino, teste = DIVISAO["treino"], DIVISAO["teste"]
    grupos = X.groupby(FEATURES, sort=False).ngroup()
    assert DIVISAO["dataset_sha256"] == REFERENCIAS["dataset_sha256"]
    assert not set(treino).intersection(teste)
    assert sorted(treino + teste) == list(range(len(X)))
    assert set(grupos.iloc[treino]).isdisjoint(grupos.iloc[teste])
    verificar_acuracia(nome, X.iloc[teste], y.iloc[teste], "holdout", record_property)
