"""Ponto de entrada Flask: configuração, rotas e documentação OpenAPI."""
import os
from pathlib import Path

from flask import Flask, send_from_directory
from flask_smorest import Api, Blueprint, abort
from sqlalchemy.exc import SQLAlchemyError
from swagger_ui_bundle import swagger_ui_path

from models.analise import Analise, db
from schemas.analise import AnaliseEntradaSchema, AnaliseSaidaSchema, ModeloSchema
from services.predicao import arquivos_modelos, listar_modelos, prever
from services.unidades import api_para_uci

BASE = Path(__file__).resolve().parent
FRONTEND = BASE.parent / "front-end"


def criar_app(config=None):
    app = Flask(__name__, static_folder=None)
    banco = Path(os.environ.get("DB_PATH", BASE / "risco_materno.db")).resolve()
    app.config.update(
        SQLALCHEMY_DATABASE_URI="sqlite:///" + banco.as_posix(),
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        API_TITLE="API de Risco Materno",
        API_VERSION="2.3.0",
        OPENAPI_VERSION="3.0.3",
        OPENAPI_URL_PREFIX="/",
        OPENAPI_JSON_PATH="openapi.json",
        OPENAPI_SWAGGER_UI_PATH="/apidocs",
        OPENAPI_SWAGGER_UI_URL="/swagger-assets/",
        OPENAPI_SWAGGER_UI_CONFIG={"validatorUrl": None},
        MAX_CONTENT_LENGTH=32 * 1024,
    )
    if config:
        app.config.update(config)

    db.init_app(app)
    api = Api(app)
    analises = Blueprint("Análises", __name__, url_prefix="/api",
                         description="Classificação e histórico SQLite.")
    modelos = Blueprint("Modelos", __name__, url_prefix="/api",
                        description="Modelos de machine learning disponíveis.")

    @app.get("/")
    def index():
        return send_from_directory(FRONTEND, "index.html")

    @app.get("/static/<path:arquivo>")
    def frontend_assets(arquivo):
        return send_from_directory(FRONTEND, arquivo)

    @app.get("/swagger-assets/<path:arquivo>")
    def swagger_assets(arquivo):
        return send_from_directory(swagger_ui_path, arquivo)

    @app.get("/apidocs/")
    def docs_redirect():
        from flask import redirect
        return redirect("/apidocs")

    @analises.route("/analises", methods=["POST"])
    @analises.arguments(AnaliseEntradaSchema)
    @analises.response(201, AnaliseSaidaSchema)
    @analises.alt_response(400, description="JSON malformado.")
    @analises.alt_response(404, description="Modelo não encontrado.")
    @analises.alt_response(422, description="Dados de entrada inválidos.")
    @analises.alt_response(500, description="Falha na inferência ou persistência.")
    def criar_analise(dados):
        """Classificar e salvar uma análise.

        Uso acadêmico, com dados fictícios. A classe retornada pelo modelo
        é interpretada conforme o mapeamento confirmado (0, 1, 2).
        Glicemia em mg/dL e temperatura em °C na entrada e na resposta.
        """
        caminho = arquivos_modelos().get(dados["modelo"])
        if caminho is None:
            abort(404, message="Modelo não encontrado na pasta ML.")
        try:
            dados_uci = api_para_uci(dados)
            classe, risco = prever(dados_uci, caminho)
        except Exception:
            app.logger.exception("Falha ao executar o modelo.")
            abort(500, message="Não foi possível executar o modelo selecionado.")
        registro = Analise(**dados_uci, classe=classe, risco=risco)
        db.session.add(registro)
        db.session.commit()
        return registro

    @analises.route("/analises", methods=["GET"])
    @analises.response(200, AnaliseSaidaSchema(many=True))
    @analises.alt_response(500, description="Falha na consulta.")
    def listar_analises():
        """Listar análises da mais recente para a mais antiga."""
        consulta = db.select(Analise).order_by(Analise.id.desc())
        return db.session.scalars(consulta).all()

    @analises.route("/analises/<int:id>", methods=["DELETE"])
    @analises.response(204)
    @analises.alt_response(404, description="Análise não encontrada.")
    @analises.alt_response(500, description="Falha na exclusão.")
    def excluir_analise(id):
        """Excluir definitivamente uma análise pelo ID."""
        registro = db.session.get(Analise, id)
        if registro is None:
            abort(404, message="Análise não encontrada.")
        db.session.delete(registro)
        db.session.commit()

    @modelos.route("/modelos", methods=["GET"])
    @modelos.response(200, ModeloSchema(many=True))
    def consultar_modelos():
        """Listar arquivos .pkl disponíveis na pasta ML."""
        return listar_modelos()

    @app.errorhandler(SQLAlchemyError)
    def falha_banco(erro):
        db.session.rollback()
        app.logger.exception("Falha no banco de dados.")
        return {"code": 500, "status": "Internal Server Error",
                "message": "Falha no banco de dados."}, 500

    api.register_blueprint(analises)
    api.register_blueprint(modelos)
    with app.app_context():
        db.create_all()
    return app


if __name__ == "__main__":
    criar_app().run(host="127.0.0.1", port=5000, debug=False)
