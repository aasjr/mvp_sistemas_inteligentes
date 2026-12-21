"""Testes de integração da API Flask com SQLite em memória e CART original."""
import pytest


def test_ciclo_crud(client, dados):
    assert client.get("/api/analises").json == []

    resposta = client.post("/api/analises", json=dados)
    assert resposta.status_code == 201, resposta.json
    registro = resposta.json
    assert registro["classe"] in (0, 1, 2)
    assert registro["risco"] == {
        0: "Baixo risco", 1: "Médio risco", 2: "Alto risco"
    }[registro["classe"]]
    assert registro["modelo"] == "modelo_cart"
    assert client.get("/api/analises").json == [registro]

    url = f"/api/analises/{registro['id']}"
    assert client.delete(url).status_code == 204
    assert client.delete(url).status_code == 404
    assert client.get("/api/analises").json == []


def test_formulario_vazio(client):
    assert client.post("/api/analises", json={}).status_code == 422
    assert client.get("/api/analises").json == []


@pytest.mark.parametrize(
    "campo, valor",
    [("Age", -1), ("BS", True), ("SystolicBP", 70), ("Age", "28")],
    ids=["idade-negativa", "glicemia-booleana", "pressao-invalida", "idade-texto"],
)
def test_validacao_entrada(client, dados, campo, valor):
    dados[campo] = valor
    assert client.post("/api/analises", json=dados).status_code == 422
    assert client.get("/api/analises").json == []


def test_modelo_inexistente(client, dados):
    dados["modelo"] = "nao_existe"
    assert client.post("/api/analises", json=dados).status_code == 404
    assert client.get("/api/analises").json == []


@pytest.mark.parametrize("url", [
    "/", "/static/app.js", "/static/style.css", "/apidocs",
    "/swagger-assets/swagger-ui-bundle.js",
])
def test_frontend_e_swagger(client, url):
    with client.get(url) as resposta:
        assert resposta.status_code == 200, url


def test_openapi(client):
    resposta = client.get("/openapi.json")
    assert resposta.status_code == 200
    spec = resposta.json
    assert spec["openapi"] == "3.0.3"
    assert set(spec["paths"]["/api/analises"]) == {"get", "post"}
    assert "delete" in spec["paths"]["/api/analises/{id}"]
    assert "get" in spec["paths"]["/api/modelos"]


def test_listagem_modelos(client):
    resposta = client.get("/api/modelos")
    assert resposta.status_code == 200
    assert "modelo_cart" in [modelo["id"] for modelo in resposta.json]


@pytest.mark.parametrize("modelo", [
    "modelo_cart", "modelo_knn", "modelo_nb", "modelo_svm",
])
def test_predicao_por_modelo(client, dados, modelo):
    dados["modelo"] = modelo
    resposta = client.post("/api/analises", json=dados)
    assert resposta.status_code == 201, resposta.json
    assert resposta.json["modelo"] == modelo
    assert resposta.json["classe"] in (0, 1, 2)
    assert client.get("/api/analises").json == [resposta.json]
