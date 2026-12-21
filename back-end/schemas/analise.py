"""Contratos de entrada, resposta e documentação OpenAPI."""
from marshmallow import Schema, ValidationError, fields, post_dump, validate, validates_schema

from services.unidades import uci_para_api

FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
MODELO_PADRAO = "modelo_cart"


class NumeroPositivo(fields.Float):
    def _deserialize(self, value, attr, data, **kwargs):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError("Informe um número (JSON).")
        return super()._deserialize(value, attr, data, **kwargs)


def numero(descricao, exemplo):
    return NumeroPositivo(
        required=True, allow_nan=False,
        validate=validate.Range(min=0, min_inclusive=False),
        metadata={"description": descricao, "example": exemplo, "exclusiveMinimum": True},
    )


class AnaliseEntradaSchema(Schema):
    Age = numero("Idade (anos)", 28)
    SystolicBP = numero("Pressão sistólica (mmHg)", 120)
    DiastolicBP = numero("Pressão diastólica (mmHg)", 80)
    BS = numero("Glicemia (mg/dL)", 135)
    BodyTemp = numero("Temperatura corporal (°C)", 37.0)
    HeartRate = numero("Frequência cardíaca (bpm)", 78)
    modelo = fields.String(
        load_default=MODELO_PADRAO,
        validate=validate.Length(min=1, max=200),
        metadata={"description": "Nome do arquivo sem extensão .pkl",
                  "example": MODELO_PADRAO},
    )

    @validates_schema
    def validar_pressao(self, data, **kwargs):
        if data["SystolicBP"] <= data["DiastolicBP"]:
            raise ValidationError({"SystolicBP": ["Deve superar a pressão diastólica."]})


class AnaliseSaidaSchema(AnaliseEntradaSchema):
    id = fields.Integer(dump_only=True)
    criado_em = fields.String(dump_only=True, metadata={"format": "date-time"})
    classe = fields.Integer(
        dump_only=True, validate=validate.OneOf([0, 1, 2]),
        metadata={"description": "0: baixo; 1: médio; 2: alto"},
    )
    risco = fields.String(dump_only=True)

    @post_dump
    def converter_unidades(self, dados, **kwargs):
        # O ORM mantém a representação original; toda saída pública é métrica.
        convertido = uci_para_api(dados)
        # Limpa ruído de ponto flutuante só na apresentação.
        for campo in ("BS", "BodyTemp"):
            convertido[campo] = round(convertido[campo], 10)
        return convertido


class ModeloSchema(Schema):
    id = fields.String(required=True)
    nome = fields.String(required=True)
