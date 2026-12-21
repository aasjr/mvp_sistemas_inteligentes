"""Contrato público métrico e compatibilidade com dados históricos/modelos."""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from models.analise import Analise, db
from schemas.analise import FEATURES
from services.predicao import arquivos_modelos, prever_lote
from services.unidades import api_para_uci, uci_para_api


def test_conversao_ida_e_volta():
    uci = {"BS": 7.5, "BodyTemp": 98.6}
    metrico = uci_para_api(uci)
    assert metrico == pytest.approx({"BS": 135, "BodyTemp": 37})
    assert api_para_uci(metrico) == pytest.approx(uci)
    assert uci == {"BS": 7.5, "BodyTemp": 98.6}


def test_api_armazena_em_unidades_uci(client, app, dados):
    resposta = client.post("/api/analises", json=dados)
    assert resposta.status_code == 201
    assert resposta.json["BS"] == pytest.approx(135)
    assert resposta.json["BodyTemp"] == pytest.approx(37)
    with app.app_context():
        registro = db.session.get(Analise, resposta.json["id"])
        assert registro.BS == pytest.approx(7.5)
        assert registro.BodyTemp == pytest.approx(98.6)
    assert client.get("/api/analises").json == [resposta.json]


def test_historico_anterior_sem_migracao(client, app):
    with app.app_context():
        db.session.add(Analise(Age=28, SystolicBP=120, DiastolicBP=80,
                              BS=7.5, BodyTemp=98.6, HeartRate=78,
                              modelo="modelo_cart", classe=0, risco="Baixo risco"))
        db.session.commit()
    registro = client.get("/api/analises").json[0]
    assert registro["BS"] == pytest.approx(135)
    assert registro["BodyTemp"] == pytest.approx(37)


def test_documentacao_e_formulario_metricos(client):
    html = client.get("/").get_data(as_text=True)
    assert "Glicemia (mg/dL)" in html and "Temperatura corporal (°C)" in html
    schemas = client.get("/openapi.json").json["components"]["schemas"]
    for nome in ("AnaliseEntrada", "AnaliseSaida"):
        assert "mg/dL" in schemas[nome]["properties"]["BS"]["description"]
        assert "°C" in schemas[nome]["properties"]["BodyTemp"]["description"]


@pytest.mark.parametrize("nome", ["modelo_cart", "modelo_knn", "modelo_nb", "modelo_svm"])
def test_predicoes_equivalentes_toda_uci(nome):
    arquivo = Path(__file__).parent / "data" / "maternal_health_risk.csv"
    X = pd.read_csv(arquivo)[FEATURES]
    caminho = arquivos_modelos()[nome]
    original = prever_lote(X, caminho)
    # A entrada pública é convertida de volta antes da inferência.
    convertido = prever_lote(api_para_uci(uci_para_api(X)), caminho)
    np.testing.assert_array_equal(original, convertido)
