"""
Despertador da execução diária.

O agendador do GitHub atrasa os crons deste repositório em horas, não minutos:
cerca de 3h em setembro e outubro, 5 a 6h em meados de novembro e 8 a 9h
depois de 24/11 (03:07 UTC disparando às 12:00). Em 01/12 descartou os quatro
agendamentos do dia.

Este script roda num workflow separado com vários crons espalhados pela tarde
e pela noite. O atraso que o GitHub impuser só muda a hora em que cada um
acorda: o primeiro que acordar dentro da janela de espera dorme até o horário
alvo e dispara a execução diária na hora certa (um workflow_dispatch começa na
hora, sem passar pela fila dos agendamentos). Os que acordam cedo demais saem
em segundos; os que acordam depois do alvo disparam na hora, se o dia ainda
não rodou.

Uso: python scripts/despertador.py  -> imprime "acao=..." e "segundos=..."
para o $GITHUB_OUTPUT.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone

# 02:50 UTC = 03:50 em Barcelona no inverno (CET). A execução leva ~100 min,
# então os emails chegam perto das 5h30.
ALVO_UTC = time(2, 50)
# Um job do GitHub pode durar no máximo 360 min; deixamos margem.
ESPERA_MAX_MIN = 340
# Antes desta hora UTC, o despertador está "atrasado" para o alvo de hoje;
# a partir dela, mira o alvo da madrugada seguinte.
VIRADA_HORA_UTC = 15
# Dias com execução: terça a sábado (a madrugada de terça processa segunda).
DIAS_EXECUCAO = {1, 2, 3, 4, 5}  # weekday(): seg=0 ... dom=6


def decidir(agora: datetime) -> tuple[str, int]:
    """Devolve ("disparar"|"esperar"|"sair", segundos_de_espera)."""
    agora = agora.astimezone(timezone.utc)
    if agora.hour < VIRADA_HORA_UTC:
        alvo = datetime.combine(agora.date(), ALVO_UTC, tzinfo=timezone.utc)
    else:
        alvo = datetime.combine(agora.date() + timedelta(days=1), ALVO_UTC, tzinfo=timezone.utc)

    if alvo.weekday() not in DIAS_EXECUCAO:
        return "sair", 0
    falta = (alvo - agora).total_seconds()
    if falta <= 0:
        return "disparar", 0
    if falta > ESPERA_MAX_MIN * 60:
        return "sair", 0
    return "esperar", int(falta)


if __name__ == "__main__":
    acao, segundos = decidir(datetime.now(timezone.utc))
    print(f"acao={acao}")
    print(f"segundos={segundos}")
