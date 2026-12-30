"""
teste_tarifas.py — as contas dos tarifários com números feitos à mão
====================================================================
Corre sem rede nem Streamlit:  python scripts/teste_tarifas.py
Tem de acabar com «0 falha(s)». Os preços, margens e K são inventados.
"""
from __future__ import annotations

import calendar
import datetime as dt
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dados_de_ensaio as E  # noqa: E402
import pricing_dados as PD  # noqa: E402
import tarifas as TF  # noqa: E402

FALHAS: list[str] = []
D = dt.date


def confere(nome: str, ok: bool, detalhe="") -> None:
    print(("  ok    " if ok else "  FALHA ") + nome + ("" if ok else f" — {detalhe}"))
    if not ok:
        FALHAS.append(nome)


def perto(a, b, tol=1e-9) -> bool:
    return abs(a - b) <= tol


def para(nome: str, f, texto: str = "") -> None:
    try:
        f()
    except TF.ErroDeTarifa as e:
        confere(nome, texto in str(e), str(e))
    else:
        confere(nome, False, "não parou")


print("Com um OMIE igual a toda a hora")
q = E.dados()
par = TF.pressupostos_de_partida(E.pressupostos(), E.cotacoes(100.0), D(2027, 1, 1))
calc = TF.Calculo(q, par)
c = calc.custo(D(2027, 2, 1), 12)
confere("o custo é 100 em todos os períodos e opções", all(perto(v, 100) for x in c["nbtn"].values() for v in x.values())
        and all(perto(v, 100) for f in c["btn"].values() for s in f.values() for v in s.values()))
mx = calc.precos("MAX", 12)
confere("MAX BTN = (100 × 1,10 + 1 + 2 + 5) / 1000", perto(mx["btn"][6.9]["simples"], 0.118))
confere("MAX MT = (100 × 1,10 + 1 + 2 + 7) / 1000", perto(mx["nbtn"][("MT", "semanal")]["P"], 0.120))
confere("a margem é a do prazo: a 24 meses, 1,20", perto(calc.precos("MAX", 24)["btn"][6.9]["simples"], 0.128))
fx, reg = calc.precos("FLEX", 12), TF.REGULADOS[2027]
per = reg["perdas"]["MT"]["semanal"]
confere("FLEX MT ponta = ((110 + 40) × perdas + 3 + 7) / 1000", perto(
    fx["nbtn"][("MT", "semanal")]["P"], (150 * per["P"] + 10) / 1000))
bt, w = reg["perdas"]["BT"]["semanal"], c["pesos"]["BTN"]["ponta"]
confere("FLEX BTN ponta = ((110 + 30) × perdas + 3 + 5 − 10 ÷ 2) / 1000 + TAR", perto(
    fx["btn"][6.9]["ponta"], (140 * bt["P"] + 3) / 1000 + reg["tar"]["BTN"]["ponta"]), fx["btn"][6.9]["ponta"])
confere("acima de 20,7 kVA vale a outra TAR, e só há tri-horário", perto(
    fx["btn"][41.4]["ponta"] - fx["btn"][6.9]["ponta"], reg["tar"]["BTN>"]["ponta"] - reg["tar"]["BTN"]["ponta"])
        and list(fx["btn"][27.6]) == ["ponta", "cheias", "vazio"])
confere("1,15 e 2,3 kVA só têm simples", list(fx["btn"][1.15]) == list(fx["btn"][2.3]) == ["simples"])

print("Potência")
pot = par["potencia"]
confere("1,15 kVA recupera 36,5/365 + 10/365 + 0,02 €/dia", perto(TF.potencia_recupera(1.15, pot), 0.12 + 10 / 365))
confere("6,9 kVA, com seis vezes o consumo, seis vezes a parte variável", perto(TF.potencia_recupera(6.9, pot), 0.12 + 60 / 365))
confere("FLEX: mais a TAR da potência", perto(fx["potencia"][6.9], reg["pot"]["BTN"][6.9] + 0.12 + 60 / 365))
baixo = TF.precos("MAX", c, reg, {**par, "potencia": {**pot, "minimo_max": 0.3}}, 12, 5, 7)["potencia"]
confere("MAX: nunca menos do que o mínimo", perto(mx["potencia"][41.4], 0.5) and perto(baixo[1.15], 0.3)
        and perto(baixo[41.4], 0.12 + 130 / 365))
confere("TRUST: sem mínimo", perto(calc.precos("TRUST", 12)["potencia"][1.15], 0.12 + 10 / 365))
go = calc.potencia_go()
confere("PowerGO II = comissão ÷ 365 + 0,01 + TAR", perto(go["II"][3.45], 73 / 365 + 0.01 + reg["pot"]["BTN"][3.45]) and len(go) == 4)

print("A previsão do OMIP cobre os meses todos do contrato")
for n in TF.PRAZOS:
    p = calc.custo(D(2027, 2, 1), n)["prev"]
    confere(f"{n} meses: {n} preços, de 02/2027 a {TF.mais_meses(D(2027, 2, 1), n - 1):%m/%Y}", len(p) == n
            and list(p["mes"]) == [TF.mais_meses(D(2027, 2, 1), i) for i in range(n)] and p["preco"].notna().all())
cot = E.cotacoes(100.0, mes={D(2027, 1, 1): 160.0}, tri={(2027, 1): 130.0, (2027, 2): 80.0})
meses = PD.meses_do_contrato(D(2027, 1, 1), 12)
livro, _ = TF.previsao(cot, q["sazonal"], meses, conciliar=False)
confere("como no livro: o mês cotado, depois o trimestre e o ano, cada um por si",
        list(livro["preco"][:7]) == [160.0, 130.0, 130.0, 80.0, 80.0, 80.0, 100.0], list(livro["preco"]))
conc, _ = TF.previsao(cot, q["sazonal"], meses)
h = [calendar.monthrange(2027, m)[1] for m in range(1, 13)]
v = list(conc["preco"])
confere("conciliada: janeiro fica nos 160 e o 1.º trimestre dá os 130", perto(v[0], 160) and perto(
    sum(a * b for a, b in zip(v[:3], h[:3])) / sum(h[:3]), 130, 1e-9), v[:3])
confere("conciliada: o ano dá os 100", perto(sum(a * b for a, b in zip(v, h)) / 365, 100, 1e-9), v)
para("sem cotação do ano, pára e diz os meses", lambda: TF.previsao(
    {**E.cotacoes(), "ano": {2027: 100.0}}, q["sazonal"], PD.meses_do_contrato(D(2027, 12, 1), 3)), "01/2028, 02/2028")

print("As horas: a mesma conta feita de outra maneira")
pico = E.dados(forma=lambda m, t, i: 5.0 if 76 <= i < 80 else 1.0)             # caro das 19:00 às 20:00 de Lisboa


def a_mao(nivel: str, ciclo: str, inicio: dt.date, n: int, novos: dt.date, perfil: str, preco=100.0, periodos=True) -> dict:
    """Quarto de hora a quarto de hora, sem matrizes."""
    fer = set().union(*(PD.feriados_nacionais(a) for a in (2026, 2027, 2028, 2029, 2030)))
    peso = {"util": 1.0, "sab": 0.8, "dom": 0.6}
    e, cu = dict.fromkeys(PD.PERIODOS, 0.0), dict.fromkeys(PD.PERIODOS, 0.0)
    for d in PD.meses_do_contrato(inicio, n):
        dias = [d + dt.timedelta(days=k) for k in range(calendar.monthrange(d.year, d.month)[1])]
        media = (92 * 1.0 + 4 * 5.0) / 96
        tudo = [(PD.tipo_de_dia(x, fer), PD.periodos_do_dia(x, nivel, ciclo, novos if periodos else None, fer)) for x in dias]
        w = [[peso[t] * (2.0 if perfil == "A" and 32 <= i < 72 else 3.0 if perfil == "C" and 72 <= i < 92 else 1.0)
              for i in range(96)] for t, _ in tudo]
        tot = sum(map(sum, w))
        for (t, pp), ww in zip(tudo, w):
            for i in range(96):
                x = ww[i] / tot / 12
                e[pp[i]] += x
                cu[pp[i]] += x * preco * (5.0 if 76 <= i < 80 else 1.0) / media
    return {p: cu[p] / e[p] for p in PD.PERIODOS}


novos = D(2027, 4, 1)
cp = TF.custos(pico, TF.previsao(E.cotacoes(), pico["sazonal"], PD.meses_do_contrato(D(2027, 2, 1), 6))[0], TF.METODO,
               par["novos_periodos"])
for ln in (("MT", "semanal"), ("MT", "opcional"), ("BTE", "diario")):
    m = a_mao(*ln, D(2027, 2, 1), 6, novos, "A")
    confere(f"{TF.NOME_LINHA[ln]}: seis meses com a mudança de períodos a meio", all(perto(cp["nbtn"][ln][p], m[p], 1e-9)
                                                                                  for p in PD.PERIODOS), (cp["nbtn"][ln], m))
prev6 = TF.previsao(E.cotacoes(), pico["sazonal"], PD.meses_do_contrato(D(2027, 2, 1), 6))[0]
hoje_ = TF.custos(pico, prev6, {"periodos_novos": False}, par["novos_periodos"])["nbtn"][("MT", "semanal")]
m = a_mao("MT", "semanal", D(2027, 2, 1), 6, novos, "A", periodos=False)
confere("só com os períodos de hoje: outra conta, também certa", all(perto(hoje_[p], m[p], 1e-9) for p in PD.PERIODOS)
        and not perto(hoje_["P"], cp["nbtn"][("MT", "semanal")]["P"], 0.1))
desl = TF.custos(pico, prev6, {"hora_lisboa": False}, par["novos_periodos"])["nbtn"][("MT", "semanal")]
confere("lida uma hora ao lado (como no livro), a ponta muda", not perto(desl["P"], cp["nbtn"][("MT", "semanal")]["P"], 0.1))
b = cp["btn"]["MAX"]["BTN"]
pw = cp["pesos"]["BTN"]
tot = {o: sum(x.values()) for o, x in pw.items()}
confere("o simples é a média das opções, pesada pelo consumo",
        perto(b["simples"], (b["fv"] * tot["fv"] + b["v"] * tot["v"]) / tot["simples"], 1e-9)
        and perto(b["fv"], (b["ponta"] * tot["ponta"] + b["cheias"] * tot["cheias"]) / tot["fv"], 1e-9)
        and perto(b["v"], b["vazio"], 1e-9))
passos = TF.passos(pico, {**par, "cotacoes": TF.cotacoes_para_json(E.cotacoes())}, 12)
confere("do livro ao método de agora: seis linhas, e a última é o método de agora", len(passos) == 6 and perto(
    passos.iloc[-1]["P"], TF.Calculo(pico, par).custo(D(2027, 2, 1), 12)["nbtn"][("MT", "semanal")]["P"], 1e-9))

print("As médias do livro")
F = {"diario": TF._p(40, 30, 20, 10), "semanal": TF._p(44, 32, 21, 12), "opcional": TF._p(45, 33, 22, 13)}
lv = TF.custos_do_livro(F)
fl, ma = lv["btn"]["FLEX"]["BTN"], lv["btn"]["MAX"]["BTN"]
confere("FLEX: simples do semanal, fora de vazio do semanal, vazio do diário", (fl["simples"], fl["fv"], fl["v"], fl["ponta"],
                                                                               fl["cheias"]) == (27.25, 38.0, 15.0, 42.0, 32.0))
confere("MAX: fora de vazio e vazio com os dois ciclos", (ma["fv"], ma["v"], ma["cheias"]) == (36.5, 15.75, 31.0))

print("Valores da ERSE")
confere("perdas de MT em 2027: os três níveis multiplicados", perto(per["P"], 1.0259 * 1.0157 * 1.0440, 1e-12))
confere("um ano sem valores usa os do último", TF.regulados(2031) is TF.REGULADOS[2027])
para("antes do primeiro ano, pára", lambda: TF.regulados(2020))
j = TF.regulado_para_json(TF.REGULADOS[2027])
r = TF.regulado_de_json(j)
confere("ida e volta pelo ficheiro", r["pot"] == TF.REGULADOS[2027]["pot"] and r["tar"] == TF.REGULADOS[2027]["tar"])
mau = TF.regulado_para_json(TF.REGULADOS[2027]); mau["tar"]["MT"]["P"] = 16.8
para("uma TAR em €/MWh em vez de €/kWh é recusada", lambda: TF.regulado_de_json(mau), "TAR MT")
mau = TF.regulado_para_json(TF.REGULADOS[2027]); mau["perdas"]["MT"]["semanal"]["P"] = 0.08
para("umas perdas em percentagem são recusadas", lambda: TF.regulado_de_json(mau), "perdas MT")
mau = TF.regulado_para_json(TF.REGULADOS[2027]); del mau["pot"]["BTN"]["6.9"]
para("uma potência em falta é recusada", lambda: TF.regulado_de_json(mau), "potências")
novo = TF.regulado_para_json(TF.REGULADOS[2027]); novo["tar"]["BTN"]["simples"] += 0.01
confere("uma TAR escrita à mão entra no preço", perto(TF.Calculo(q, {**par, "regulado": novo}).precos("FLEX", 12)["btn"][6.9]["simples"]
                                                    - fx["btn"][6.9]["simples"], 0.01))
tar, tpot, fonte = TF.tar_do_simulador(2027)
confere("o simulador recebe as mesmas TAR", tar["MT"]["P"] == 0.0168 and tar["BTN"]["TRI>20.7"]["C"] == 0.0433
        and tar["BTN"]["BI"]["SV"] == 0.0150 and tpot["BTN"]["6.9"] == 0.3236 and tpot["MT"]["ponta"] == 0.2124 and "7/2026" in fonte)

print("Meses, trimestres e K")
confere("lançamento de janeiro: TRUST em Q2 e Q3", TF.trimestres_trust(D(2027, 1, 1)) == [D(2027, 4, 1), D(2027, 7, 1)])
confere("lançamento de dezembro: TRUST em Q1 e Q2 do ano seguinte", TF.trimestres_trust(D(2026, 12, 1)) == [D(2027, 1, 1), D(2027, 4, 1)])
confere("o início é o mês seguinte, com as TAR desse ano", par["inicio"] == "2027-02-01" and par["ano_regulado"] == 2027
        and TF.pressupostos_de_partida(E.pressupostos(), E.cotacoes(), D(2026, 12, 1))["ano_regulado"] == 2027)
confere("as cotações vão e voltam iguais", TF.cotacoes_de_json(TF.cotacoes_para_json(cot)) == cot)
reg_, cu_ = calc.reg, calc.custo(D(2027, 2, 1), 12)
for prod in TF.PRODUTOS:
    pr = TF.precos(prod, cu_, reg_, par, 12, 37.0, 21.0)
    k = TF.k_implicito(prod, cu_, reg_, par, 12, pr)
    confere(f"{prod}: o K que uns preços deixam é o que lá se pôs", perto(k["BTN"], 37, 1e-9) and perto(k["NBTN"], 21, 1e-9), k)
p2 = {**par, "k_proprio": {"PowerNOVO": {"omissao": [50.0, 60.0], "24": [51.0, 61.0]}}}
c2 = TF.Calculo(q, p2)
confere("um tarifário com K próprio usa o dele, prazo a prazo", c2.k("MAX", 12, "PowerNOVO") == (50.0, 60.0)
        and c2.k("MAX", 24, "PowerNOVO") == (51.0, 61.0) and perto(c2.da_chave(("MAX", 12, None, "PowerNOVO"))["btn"][6.9]["simples"], 0.163))
para("sem K, pára", lambda: c2.k("MAX", 12, "Outro"), "falta o K interno")
confere("as TRUST calculam-se a partir do trimestre delas", TF.Calculo(pico, par).da_chave(("TRUST", 12, 1, None))["nbtn"][("MT", "semanal")]
        == TF.Calculo(pico, par).precos("TRUST", 12, D(2027, 7, 1))["nbtn"][("MT", "semanal")])
guardados = []
g = TF.Calculo(q, par, lambda i, n: guardados.append((i, n)) or calc.custo(i, n))
g.precos("MAX", 12), g.precos("FLEX", 12)
confere("os custos guardados pedem-se uma vez", guardados == [(D(2027, 2, 1), 12)])

print(f"\n{len(FALHAS)} falha(s)")
sys.exit(1 if FALHAS else 0)
