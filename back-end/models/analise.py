"""Definição da tabela persistida no SQLite."""
from datetime import datetime, timezone

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class Analise(db.Model):
    __tablename__ = "analises"

    id = db.Column(db.Integer, primary_key=True)
    criado_em = db.Column(
        db.String(40), nullable=False,
        default=lambda: datetime.now(timezone.utc).isoformat()
    )
    Age = db.Column(db.Float, nullable=False)
    SystolicBP = db.Column(db.Float, nullable=False)
    DiastolicBP = db.Column(db.Float, nullable=False)
    # Unidades internas UCI: preservam o banco das versões anteriores.
    BS = db.Column(db.Float, nullable=False)  # mmol/L
    BodyTemp = db.Column(db.Float, nullable=False)  # °F
    HeartRate = db.Column(db.Float, nullable=False)
    modelo = db.Column(db.String(200), nullable=False)
    classe = db.Column(db.Integer, nullable=False)
    risco = db.Column(db.String(30), nullable=False)

    __table_args__ = (
        db.CheckConstraint("classe IN (0, 1, 2)", name="ck_analises_classe"),
        {"sqlite_autoincrement": True},
    )
