"""Conversões entre o contrato público e a representação original da UCI.

A base original e o SQLite preservam mmol/L e °F. A API pública usa
mg/dL e °C; o fator 18.0 de glicose é aproximado e foi mantido para
compatibilidade com a preparação do CART da versão anterior.
"""
FATOR_GLICOSE = 18.0


def api_para_uci(dados):
    """Copia um dicionário ou DataFrame, convertendo mg/dL e °C para a UCI."""
    convertido = dados.copy()
    convertido["BS"] = convertido["BS"] / FATOR_GLICOSE
    convertido["BodyTemp"] = convertido["BodyTemp"] * 9 / 5 + 32
    return convertido


def uci_para_api(dados):
    """Copia um dicionário ou DataFrame, convertendo mmol/L e °F para a API."""
    convertido = dados.copy()
    convertido["BS"] = convertido["BS"] * FATOR_GLICOSE
    convertido["BodyTemp"] = (convertido["BodyTemp"] - 32) * 5 / 9
    return convertido
