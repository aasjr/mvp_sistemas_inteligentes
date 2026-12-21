"""Fixtures compartilhadas: uma aplicação e um banco isolados por teste."""
import pytest

from app import criar_app
from models.analise import db


@pytest.fixture
def app():
    aplicacao = criar_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
    })
    yield aplicacao
    with aplicacao.app_context():
        db.session.remove()
        db.engine.dispose()


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def dados():
    """Dados fictícios para testar o funcionamento técnico do modelo."""
    return {
        "Age": 28,
        "SystolicBP": 120,
        "DiastolicBP": 80,
        "BS": 135.0,
        "BodyTemp": 37.0,
        "HeartRate": 78,
    }
