"""
teste_lancamento.py — o lançamento de um mês do princípio ao fim, com uma ficha e números inventados
====================================================================================================
Corre sem rede nem Streamlit:  python scripts/teste_lancamento.py
Tem de acabar com «0 falha(s)».
"""
from __future__ import annotations

import copy
import datetime as dt
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dados_de_ensaio as E  # noqa: E402
import ficha_xlsx as FX  # noqa: E402
import lancamento as LA  # noqa: E402
import tarifas as TF  # noqa: E402

FALHAS: list[str] = []
D = dt.date
HOJE = D(2026, 12, 30)


def confere(nome: str, ok: bool, detalhe="") -> None:
    print(("  ok    " if ok else "  FALHA ") + nome + ("" if ok else f" — {detalhe}"))
    if not ok:
        FALHAS.append(nome)


def para(nome: str, f, texto: str = "") -> None:
    try:
        f()
    except (LA.ErroDoLancamento, TF.ErroDeTarifa, FX.ErroDaFicha) as e:
        confere(nome, texto in str(e), str(e))
    else:
        confere(nome, False, "não parou")


print("Começar")
q, cot = E.dados(), E.cotacoes(100.0)
FICHA = E.ficha()
lida = FX.ler(FICHA)
confere("a 30 de dezembro prepara-se janeiro; a 10, dezembro", LA.mes_por_omissao(HOJE) == D(2027, 1, 1)
        and LA.mes_por_omissao(D(2026, 12, 10)) == D(2026, 12, 1))
w = LA.novo(q, cot, D(2027, 1, 1), HOJE, lida, "Ficha.xlsx")
confere("início em fevereiro, TRUST em Q2 e Q3, TAR de 2027", w["par"]["inicio"] == "2027-02-01"
        and w["par"]["trust"] == ["2027-04-01", "2027-07-01"] and w["par"]["ano_regulado"] == 2027)
confere("as datas da ficha são as do mês", w["datas"]["oferta_fim"] == "2027-01-31" and w["datas"]["campanha_contratacao"] == "2027-01-15")
para("sem pressupostos nos dados, di-lo", lambda: LA.novo({"lancamento": {}}, cot, D(2027, 1, 1), HOJE, lida, "x"), "pressupostos")
calc = TF.Calculo(q, w["par"])

print("Comparar com a ficha de partida")
comp = LA.comparar(w, calc, lida, q)
confere("uma linha por cartão com energia", len(comp) == 6 and list(comp["titulo"][:2]) == ["PowerFLEX Fixo · 12 meses", "PowerFLEX Fixo · 24 meses"])
l = comp[comp["titulo"] == "PowerMAX · 12 meses"].iloc[0]
confere("BTN simples: 0,118 + K 8", abs(l["simples"] - 0.126) < 1e-12)
confere("MT: 0,120 + K 9, com os pesos do perfil", abs(l["mt"] - 0.129) < 1e-12)
p0 = E.precos_inventados(2)
confere("o preço de antes é o da ficha", abs(l["simples_antes"] - (p0["btn"][6.9]["simples"] + 0.008)) < 1e-12
        and abs(l["mt_antes"] - (sum(x * p0["nbtn"][("MT", "semanal")][p] for x, p in zip((0.2, 0.5, 0.2, 0.1), "P C VN SV".split())) + 0.009)) < 1e-12)
confere("e a mudança em percentagem", abs(l["simples_muda"] - (l["simples"] / l["simples_antes"] - 1)) < 1e-12)
t = comp[comp["titulo"].str.startswith("PowerTrust")]
confere("a TRUST de Q2 compara-se com a de Q2; a de Q3, com a mais perto", list(t["com"]) == ["", "início em Q2 2027"], list(t["com"]))
maus, avisos = LA.problemas(w, calc, comp, cot, HOJE)
confere("os preços que mudam muito pedem confirmação, numa linha só", not maus and len(avisos) == 1 and "mudam mais de 15%" in avisos[0], avisos)
kf = LA.k_da_ficha(calc, lida)
LA.aplicar_k(w, LA.tabela_dos_k(w, kf), da_ficha=True)
c1 = LA.comparar(w, TF.Calculo(q, w["par"]), lida, q)
confere("com os K da ficha de partida, os preços ficam perto dos dela", c1["simples_muda"].abs().max() < 0.25 and
        c1["simples_muda"].abs().mean() < comp["simples_muda"].abs().mean(), list(c1["simples_muda"]))

print("Catálogo")
w = LA.novo(q, cot, D(2027, 1, 1), HOJE, lida, "Ficha.xlsx")
t = LA.tabela_do_catalogo(w)
t.loc[t["titulo"] == "PowerMAX · 24 meses", "fica"] = False
t.loc[t["titulo"] == "PowerMAX · 12 meses", "k_btn"] = 9.5
LA.aplicar_tabela(w, t)
confere("tirar um cartão e mudar um K na tabela", [(c["prazo"], c["k"]) for e in LA.ativo(w) if e["folha"] == "PowerMAX" for c in e["cartoes"]]
        == [(12, [9.5, 9.0])])
w["catalogo"][0]["fora"] = True
confere("tirar um tarifário inteiro", [e["folha"] for e in LA.ativo(w)] == ["PowerMAX", "TRUST 12m"])
confere("entra um prazo novo, com o K dele", LA.acrescentar(w, 1, 0, 18, k_btn=3, k_mt=4) == "PowerMAX · 18 meses"
        and [(c["prazo"], c["k"]) for c in LA.ativo(w)[0]["cartoes"]] == [(12, [9.5, 9.0]), (18, [3.0, 4.0])])
confere("voltar a pôr o que se tirou", LA.acrescentar(w, 1, 0, 24) == "PowerMAX · 24 meses" and [c["prazo"] for c in LA.ativo(w)[0]["cartoes"]] == [12, 18, 24])
confere("um tarifário novo com K interno próprio", LA.acrescentar(w, 1, 0, 15, nome="PowerNOVO", k_interno=(50, 60)) == "PowerNOVO · 15 meses"
        and w["par"]["k_proprio"]["PowerNOVO"] == {"omissao": [50.0, 60.0]})
confere("uma TRUST a 18 meses vai para a folha dela", LA.acrescentar(w, 3, 0, 18) == "PowerTrust 18 meses · início em Q2 2027"
        and any(e["folha"] == "TRUST 18m" for e in w["catalogo"]), [e["folha"] for e in w["catalogo"]])
para("o que já lá está não entra outra vez", lambda: LA.acrescentar(w, 1, 0, 18), "já tem")
para("um prazo sem margem", lambda: LA.acrescentar(w, 1, 0, 20), "margem")
para("um nome repetido", lambda: LA.acrescentar(w, 1, 0, 12, nome="powermax"), "já há")
para("um nome que não cabe no Excel", lambda: LA.acrescentar(w, 1, 0, 12, nome="A" * 32), "31 letras")

print("Exportar")
calc = TF.Calculo(q, w["par"])
nova = LA.exportar_ficha(w, calc, FICHA)
l2 = FX.ler(nova)
confere("a ficha leva o catálogo como ficou", [(e["folha"], [c["prazo"] for c in e["cartoes"]]) for e in l2["catalogo"]] == [
    ("PowerMAX", [12, 18, 24]), ("PowerNOVO", [15]), ("TRUST 12m", [12, 12]), ("TRUST 18m", [18])], [(e["folha"], [c["prazo"] for c in e["cartoes"]]) for e in l2["catalogo"]])
sk = FX.sem_k(l2)
confere("PowerNOVO com o K próprio: (110 + 3 + 50) / 1000", abs(sk[("MAX", 15, None, "PowerNOVO")]["btn"][6.9]["simples"] - 0.163) < 1e-12)
confere("a PowerMAX com o K dela: (110 + 3 + 5) / 1000", abs(sk[("MAX", 12, None, None)]["btn"][6.9]["simples"] - 0.118) < 1e-12)
wb = load_workbook(io.BytesIO(nova))
confere("nem margens nem K internos no ficheiro que sai", not any("K interno" in str(c.value) or "Margem" in str(c.value)
                                                                 for s in wb for r in s.iter_rows() for c in r))
confere("o nome do ficheiro", LA.nome_do_ficheiro(w) == "Ficha de Produtos Janeiro 27")
i = next(i for i, e in enumerate(w["catalogo"]) if e["folha"] == "PowerMAX")
erse = load_workbook(io.BytesIO(LA.exportar_erse(w, calc, i, 0, 9.5))).active
confere("o quadro da ERSE tem o preço da ficha", abs(erse["C2"].value - 0.1275) < 1e-12 and "PowerMAX · 12 meses" in erse["I18"].value)
cont = load_workbook(io.BytesIO(LA.folha_de_calculo(w, calc, LA.comparar(w, calc, lida, q))))
confere("o ficheiro das contas tem as seis folhas", cont.sheetnames == ["Pressupostos", "Cotações OMIP", "Previsão mensal", "Custos", "Preços", "Comparação"])
confere("com os 24 meses da previsão", cont["Previsão mensal"].max_row == 25)

print("Guardar, abrir e o mês seguinte")
b = LA.para_ficheiro(w, FICHA)
w2, f2 = LA.de_ficheiro(b)
confere("abre como se guardou", w2 == json.loads(json.dumps(w)) and f2 == FICHA)
confere("e dá a mesma ficha", LA.exportar_ficha(w2, TF.Calculo(q, w2["par"]), f2) == nova)
para("outro ficheiro qualquer é recusado", lambda: LA.de_ficheiro(b'{"a": 1}'), "não é um lançamento")
para("um excel é recusado", lambda: LA.de_ficheiro(FICHA), "não é um lançamento")
est = json.loads(b); est["catalogo"][1]["cartoes"][0]["modelo"] = 9
para("um guardado estragado é recusado", lambda: LA.de_ficheiro(json.dumps(est).encode()), "não é um lançamento")
w["par"]["regulado"] = TF.regulado_para_json(TF.REGULADOS[2027])
LA.mudar_mes(w, D(2027, 2, 1), cot, D(2027, 1, 28))
confere("fevereiro: o catálogo fica e as datas mudam", w["par"]["inicio"] == "2027-03-01" and w["datas"]["oferta_fim"] == "2027-02-28"
        and [e["folha"] for e in LA.ativo(w)][:2] == ["PowerMAX", "PowerNOVO"] and "regulado" in w["par"])
LA.mudar_mes(w, D(2027, 12, 1), cot, D(2027, 11, 28))
confere("num ano novo, as TAR escritas à mão saem, e avisa que faltam", "regulado" not in w["par"] and w["par"]["ano_regulado"] == 2028
        and any("Ainda não há TAR de 2028" in a for a in LA.problemas(w, TF.Calculo(q, w["par"]), comp, cot, D(2027, 1, 2))[1]))
w3 = LA.novo(q, cot, D(2027, 2, 1), D(2027, 1, 28), l2, "a de janeiro.xlsx")
confere("da ficha exportada parte-se para o mês seguinte; o K próprio pede confirmação", w3["k_por_confirmar"] == ["PowerNOVO"]
        and any("PowerNOVO" in a for a in LA.problemas(w3, TF.Calculo(q, w3["par"]), LA.comparar(w3, TF.Calculo(q, w3["par"]), l2, q), cot, D(2027, 1, 28))[1]))

print("O que impede exportar")
w4 = LA.novo(q, cot, D(2027, 1, 1), HOJE, lida, "Ficha.xlsx")
calc4 = TF.Calculo(q, w4["par"])
c4 = LA.comparar(w4, calc4, lida, q)
x = copy.deepcopy(w4); x["datas"]["oferta_fim"] = "2026-12-01"
confere("uma oferta que acaba antes de começar", any("acaba antes" in m for m in LA.problemas(x, calc4, c4, cot, HOJE)[0]))
x = copy.deepcopy(w4); [e.update(fora=True) for e in x["catalogo"]]
confere("um catálogo vazio", any("vazio" in m for m in LA.problemas(x, calc4, LA.comparar(x, calc4, lida, q), cot, HOJE)[0]))
x = copy.deepcopy(w4); x["par"]["k_interno"]["MAX"]["omissao"] = [-500.0, 0.0]
cx = TF.Calculo(q, x["par"])
confere("preços negativos", any("negativos" in m for m in LA.problemas(x, cx, LA.comparar(x, cx, lida, q), cot, HOJE)[0]))
confere("cotações velhas avisam", any("há 40 dias" in a for a in LA.problemas(w4, calc4, c4, cot, D(2027, 2, 7))[1]))
x = copy.deepcopy(w4); x["par"]["cotacoes"]["ano"] = {"2027": 100.0}
para("sem cotação para os meses todos, não há preço", lambda: LA.comparar(x, TF.Calculo(q, x["par"]), lida, q), "sem cotação OMIP")

print(f"\n{len(FALHAS)} falha(s)")
sys.exit(1 if FALHAS else 0)
