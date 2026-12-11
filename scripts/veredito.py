"""
Veredito do plano pré-registrado (evaluation/preregistro.py).

Antes de H1 e H4 completarem DIAS_VEREDITO dias com dados, mostra só o
andamento (N e média), sem valor-p: o plano não tem parada antecipada, então
olhar o p no meio do caminho não serve para decidir nada.

Uso:
  python scripts/veredito.py            andamento, ou o veredito se já chegou a hora
  python scripts/veredito.py --json     o mesmo em JSON (para emails e site)
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.storage import load_privados  # noqa: E402
from evaluation.preregistro import (DIAS_VEREDITO, INICIO, brier_diario, decidir, equivalencia_h1,  # noqa: E402
                                    excesso_direcao_diario, holm, teste_unilateral)

LOG_DIRECAO = Path("output/predictions_log.csv")
LOG_VOL = Path("output/predictions_volatilidade_log.csv")
REPLICACAO = Path("output/replicacao_volatilidade.json")


def calcular() -> dict:
    priv = set(load_privados())
    h1 = teste_unilateral(excesso_direcao_diario(pd.read_csv(LOG_DIRECAO, low_memory=False), 1, priv), sinal=+1) \
        if LOG_DIRECAO.exists() else {"n_dias": 0}
    h4 = teste_unilateral(brier_diario(pd.read_csv(LOG_VOL, low_memory=False), priv), sinal=-1) \
        if LOG_VOL.exists() else {"n_dias": 0}
    rep = json.loads(REPLICACAO.read_text()) if REPLICACAO.exists() else {}
    h2, h3 = rep.get("H2_qlike_ewma_vs_media", {}), rep.get("H3_brier_logit_vs_base", {})

    pronto = h1.get("n_dias", 0) >= DIAS_VEREDITO and h4.get("n_dias", 0) >= DIAS_VEREDITO and rep
    res = {"inicio": INICIO, "dias_veredito": DIAS_VEREDITO, "pronto": bool(pronto),
           "H1": h1, "H2": h2, "H3": h3, "H4": h4}
    if not pronto:
        for k in ("H1", "H4"):  # sem p nem IC antes da hora
            res[k] = {"n_dias": res[k].get("n_dias", 0), "media": res[k].get("media")}
        return res
    ph = holm({k: res[k].get("p") for k in ("H1", "H2", "H3", "H4")})
    for k in ("H1", "H2", "H3", "H4"):
        res[k]["p_holm"] = ph[k]
        res[k]["decisao"] = decidir(res[k], ph[k])
    if res["H1"]["decisao"] != "aprovada":
        res["H1"]["equivalencia"] = equivalencia_h1(res["H1"])
    return res


def main():
    r = calcular()
    if "--json" in sys.argv:
        print(json.dumps(r, indent=2, ensure_ascii=False, default=str))
        return
    print(f"Plano pré-registrado: início {r['inicio']}, veredito com {r['dias_veredito']} dias")
    for k, nome in [("H1", "Direção D+1, excesso de acerto"), ("H2", "Replicação: QLIKE EWMA vs média"),
                    ("H3", "Replicação: Brier movimento grande"), ("H4", "Ao vivo: Brier movimento grande")]:
        x = r[k]
        media = f"{x['media']:+.5f}" if x.get("media") is not None else "n/d"
        linha = f"  {k} {nome}: {x.get('n_dias', 0)} dias, média {media}"
        if r["pronto"]:
            linha += f", p Holm {x['p_holm']:.4f}, {x['decisao']}" if x.get("p_holm") is not None else ", sem p"
            if x.get("equivalencia"):
                linha += f" ({x['equivalencia']})"
        print(linha)
    if not r["pronto"]:
        print("Ainda sem veredito: valores-p só quando H1 e H4 tiverem", r["dias_veredito"], "dias e a replicação existir.")


if __name__ == "__main__":
    main()
