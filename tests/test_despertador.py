from datetime import datetime, timezone

import pytest

from scripts.despertador import ESPERA_MAX_MIN, decidir


def utc(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


@pytest.mark.parametrize("agora, acao", [
    ("2026-12-01T17:11", "sair"),      # terça 17:11, sem atraso: cedo demais para quarta 02:50
    ("2026-12-01T23:11", "esperar"),   # dorme até quarta 02:50
    ("2026-12-02T02:11", "esperar"),   # madrugada, antes do alvo
    ("2026-12-02T06:11", "disparar"),  # atraso grande: já passou do alvo, dispara na hora
    ("2026-12-02T14:59", "disparar"),  # ainda conta como o dia de hoje
    ("2026-12-05T23:11", "sair"),      # sábado à noite: domingo não tem execução
    ("2026-12-06T23:11", "sair"),      # domingo à noite: segunda não tem execução
    ("2026-12-07T23:11", "esperar"),   # segunda à noite: terça processa o pregão de segunda
    ("2026-12-07T03:00", "sair"),      # segunda de manhã: não há execução
    ("2026-12-05T08:00", "disparar"),  # sábado atrasado: ainda gera o semanal
])
def test_decisao(agora, acao):
    assert decidir(utc(agora))[0] == acao


def test_espera_cai_no_alvo_e_cabe_no_job():
    acao, s = decidir(utc("2026-12-01T21:11"))
    assert acao == "esperar"
    assert s == (5 * 60 + 39) * 60
    assert s <= ESPERA_MAX_MIN * 60 < 360 * 60
