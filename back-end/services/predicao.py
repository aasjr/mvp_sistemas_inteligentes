"""Carregamento sob demanda de modelos locais confiáveis e inferência."""
import pickle
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.utils.validation import check_is_fitted

from schemas.analise import FEATURES
from services.unidades import uci_para_api

PASTA_ML = Path(__file__).resolve().parents[1] / "ML"
RISCOS = {0: "Baixo risco", 1: "Médio risco", 2: "Alto risco"}
NOMES = {
    "modelo_cart": "CART — Árvore de decisão",
    "modelo_knn": "KNN",
    "modelo_naive_bayes": "Naive Bayes",
    "modelo_nb": "Naive Bayes (GaussianNB)",
    "modelo_svm": "SVM",
    "modelo_lmt": "Logistic Model Tree",
}


def arquivos_modelos():
    return {p.stem: p for p in sorted(PASTA_ML.glob("*.pkl")) if p.is_file()}


def listar_modelos():
    return [{"id": k, "nome": NOMES.get(k, k)} for k in arquivos_modelos()]


@lru_cache(maxsize=16)
def carregar_modelo(caminho):
    # Pickle pode executar código. Nunca carregue arquivos de fontes desconhecidas.
    with caminho.open("rb") as arquivo:
        modelo = pickle.load(arquivo)
    if not callable(getattr(modelo, "predict", None)):
        raise ValueError("O objeto não possui método predict.")
    check_is_fitted(modelo)
    nomes = getattr(modelo, "feature_names_in_", None)
    if nomes is not None and (len(nomes) != len(FEATURES) or set(nomes) != set(FEATURES)):
        raise ValueError("Atributos do modelo incompatíveis.")
    if getattr(modelo, "n_features_in_", len(FEATURES)) != len(FEATURES):
        raise ValueError("Quantidade de atributos incompatível.")
    classes = getattr(modelo, "classes_", None)
    if classes is not None and set(classes) != set(RISCOS):
        raise ValueError("Classes incompatíveis: esperado 0, 1 e 2.")
    return modelo


def prever_lote(dados, caminho):
    """Predição na unidade da UCI, com a mesma preparação usada na API."""
    modelo = carregar_modelo(caminho)
    colunas = list(getattr(modelo, "feature_names_in_", FEATURES))
    entrada = dados.loc[:, colunas].astype(float).copy()
    if caminho.stem == "modelo_cart":
        # Hipótese inferida dos limiares da árvore original (BS ~116–306,
        # BodyTemp ~36–39). Confirmar com o notebook de treinamento.
        entrada = uci_para_api(entrada)
    resultados = modelo.predict(entrada)
    if not set(resultados).issubset(RISCOS):
        raise ValueError("Classe prevista fora do mapeamento permitido.")
    return resultados


def prever(dados, caminho):
    entrada = pd.DataFrame([{k: dados[k] for k in FEATURES}], columns=FEATURES)
    resultado = prever_lote(entrada, caminho)[0]
    if isinstance(resultado, (str, bytes, bool)) or resultado not in RISCOS:
        raise ValueError("Classe prevista fora do mapeamento permitido.")
    classe = int(resultado)
    return classe, RISCOS[classe]
