"""
teste_ficha_xlsx.py — ler e escrever a Ficha de Produtos, com uma ficha inventada
=================================================================================
Corre sem rede nem Excel:  python scripts/teste_ficha_xlsx.py
Tem de acabar com «0 falha(s)».
"""
from __future__ import annotations

import copy
import datetime as dt
import io
import sys
from pathlib import Path

from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dados_de_ensaio as E  # noqa: E402
import ficha_xlsx as FX  # noqa: E402

FALHAS: list[str] = []
D = dt.date


def confere(nome: str, ok: bool, detalhe="") -> None:
    print(("  ok    " if ok else "  FALHA ") + nome + ("" if ok else f" — {detalhe}"))
    if not ok:
        FALHAS.append(nome)


def para(nome: str, f, texto: str = "") -> None:
    try:
        f()
    except FX.ErroDaFicha as e:
        confere(nome, texto in str(e), str(e))
    else:
        confere(nome, False, "não parou")


print("Ler")
ORIGINAL = E.ficha()
lida = FX.ler(ORIGINAL)
cat = lida["catalogo"]
confere("três folhas e seis cartões", [e["folha"] for e in cat] == ["PowerFLEX Fixo", "PowerMAX", "TRUST 12m"]
        and [len(e["cartoes"]) for e in cat] == [2, 2, 2])
confere("o produto, o prazo e o K de cada um", [(c["produto"], c["prazo"], c["k"]) for e in cat for c in e["cartoes"]][2:4]
        == [("MAX", 12, [8.0, 9.0]), ("MAX", 24, [10.0, 11.0])])
confere("os trimestres das TRUST", lida["trimestres"] == [(2027, 1), (2027, 2)] and [c["trimestre"] for c in cat[2]["cartoes"]] == [0, 1])
antes = FX.sem_k(lida)
confere("os preços da AUX, sem o K", all(antes[ch] == {**E.precos_inventados(n)} for n, ch in enumerate(E.BLOCOS)))
pub = FX.precos_da_ficha(lida)[2]["precos"]
p0 = E.precos_inventados(2)
confere("os preços à vista: simples com K 8, nas três modalidades", all(abs(pub["btn"][(m, "≤20,7", "simples")] - (
    p0["btn"][6.9]["simples"] + 0.008) * f) < 1e-12 for m, f in FX.FATORES.items()))

OPCOES = {"atualizacao": D(2026, 12, 30), "oferta_inicio": D(2027, 1, 1), "oferta_fim": D(2027, 1, 31),
          "oferta_contratacao": D(2027, 1, 31), "campanha_inicio": D(2027, 1, 1), "campanha_contratacao": D(2027, 1, 15),
          "campanha_fornecimento": D(2027, 1, 31), "trust": [D(2027, 4, 1), D(2027, 7, 1)], "go": {},
          "tar_potencia": {"MT": (0.22, 0.05), "BTE": (0.52, 0.06)}}
VISTOS: list = []


def precos(ch):
    if ch not in VISTOS:
        VISTOS.append(ch)
    return E.precos_inventados(100 + VISTOS.index(ch))


print("Escrever a do mês seguinte")
nova = FX.escrever(ORIGINAL, copy.deepcopy(cat), precos, OPCOES)
l2 = FX.ler(nova)
confere("lê-se outra vez, com o mesmo catálogo", [(e["folha"], len(e["cartoes"])) for e in l2["catalogo"]]
        == [(e["folha"], len(e["cartoes"])) for e in cat])
confere("com os preços novos", FX.sem_k(l2)[("MAX", 24, None, None)] == precos(("MAX", 24, None, None)))
confere("as TRUST passam para Q2 e Q3", l2["trimestres"] == [(2027, 2), (2027, 3)]
        and "Q2 2027" in l2["catalogo"][2]["cartoes"][0]["titulo"] and "Q3 2027" in l2["catalogo"][2]["cartoes"][1]["titulo"])
wb = load_workbook(io.BytesIO(nova), data_only=True)
ws = wb["TRUST 12m"]
textos = [str(c.value) for r in ws.iter_rows() for c in r if c.value]
confere("a campanha tem as datas novas, com o fornecimento do trimestre", any("01/01/2027" in t and "15/01/2027" in t and "01/04/2027" in t
                                                                          for t in textos), [t for t in textos if "Campanha" in t])
confere("as datas do formulário", ws["C6"].value.date() == D(2026, 12, 30) and ws["C11"].value.date() == D(2027, 1, 31), ws["C6"].value)
confere("as TAR de potência", ws["O34"].value == 0.05 and ws["P36"].value == 0.52, (ws["O34"].value, ws["P36"].value))
wf = load_workbook(io.BytesIO(nova))
confere("os preços dos cartões continuam em fórmula", str(wf["PowerMAX"]["T8"].value).startswith("=AUX!"), wf["PowerMAX"]["T8"].value)
confere("escrever outra vez dá o mesmo ficheiro", FX.escrever(ORIGINAL, copy.deepcopy(cat), precos, OPCOES) == nova)

print("Tirar e acrescentar")
c = copy.deepcopy(cat)
sem = FX.escrever(ORIGINAL, c[1:], precos, OPCOES)
wb = load_workbook(io.BytesIO(sem))
tudo = " ".join(str(x.value) for s in wb for r in s.iter_rows() for x in r if x.value is not None)
confere("tirar a PowerFLEX: sai a folha, o cartão e os preços da AUX", wb.sheetnames == ["AUX", "PowerMAX", "TRUST 12m"]
        and "FLEX" not in tudo.upper(), wb.sheetnames)
c = copy.deepcopy(cat)
c[1]["cartoes"] = c[1]["cartoes"][1:]
so24 = FX.ler(FX.escrever(ORIGINAL, c, precos, OPCOES))
confere("tirar só os 12 meses da PowerMAX: fica o de 24, e o formulário di-lo",
        [x["prazo"] for x in so24["catalogo"][1]["cartoes"]] == [24]
        and so24["livro"].valor(so24["livro"].folha("PowerMAX").cel[(13, 3)]) == "24 meses")
c = copy.deepcopy(cat)
c[1]["cartoes"].insert(1, {**c[1]["cartoes"][0], "prazo": 18, "k": [6.5, 7.5]})
com18 = FX.ler(FX.escrever(ORIGINAL, c, precos, OPCOES))
confere("acrescentar 18 meses à PowerMAX, com o K dele", [(x["prazo"], x["k"]) for x in com18["catalogo"][1]["cartoes"]]
        == [(12, [8.0, 9.0]), (18, [6.5, 7.5]), (24, [10.0, 11.0])] and ("MAX", 18, None, None) in com18["blocos"])
c = copy.deepcopy(cat)
c.append({"folha": "PowerNOVO", "modelo": "PowerMAX", "nome": "PowerNOVO", "proprio": "PowerNOVO",
          "cartoes": [{**c[1]["cartoes"][0], "prazo": 15}]})
dados_novo = FX.escrever(ORIGINAL, c, precos, OPCOES)
novo = FX.ler(dados_novo)
confere("um tarifário novo: a folha, o nome, e o K próprio lido de volta", novo["catalogo"][3]["folha"] == "PowerNOVO"
        and novo["catalogo"][3]["cartoes"][0]["titulo"] == "Tarifa PowerNOVO | 15 meses" and novo["catalogo"][3]["proprio"] == "PowerNOVO"
        and ("MAX", 15, None, "PowerNOVO") in novo["blocos"], novo["catalogo"][3])
mais_um = FX.ler(FX.escrever(dados_novo, [novo["catalogo"][3]], precos, OPCOES))
confere("no mês a seguir parte-se da ficha que saiu daqui", [e["folha"] for e in mais_um["catalogo"]] == ["PowerNOVO"])

print("O que tem de parar")
para("um ficheiro que não é do Excel", lambda: FX.ler(b"isto nao e um excel"), "não é um ficheiro do Excel")
para("catálogo vazio", lambda: FX.escrever(ORIGINAL, [], precos, OPCOES), "vazio")
para("dois tarifários com o mesmo nome", lambda: FX.escrever(ORIGINAL, [cat[0], copy.deepcopy(cat[0])], precos, OPCOES), "mesmo nome")
para("um nome que o Excel não aceita", lambda: FX.escrever(ORIGINAL, [{**cat[0], "folha": "Power/X"}], precos, OPCOES), "não serve")
para("falta um trimestre", lambda: FX.escrever(ORIGINAL, copy.deepcopy(cat), precos, {**OPCOES, "trust": [D(2027, 4, 1)]}), "trimestre")


def sem_numero(ch):
    p = E.precos_inventados(1)
    p["nbtn"][("MT", "semanal")]["P"] = float("nan")
    return p


para("um preço que não é um número", lambda: FX.escrever(ORIGINAL, copy.deepcopy(cat), sem_numero, OPCOES), "não é um número")


def mexer(folha, celula, valor):
    return lambda: FX.ler(E.ficha(mexer=lambda wb: wb[folha].__setitem__(celula, valor)))


para("a AUX com outra coluna no lugar do simples", mexer("AUX", "D5", "Outra €/kWh"), "não tem as potências ou as colunas")
para("a AUX com outra potência", mexer("AUX", "B9", 5.0), "não tem as potências ou as colunas")
para("um cartão a ler um sítio que não é de preços", mexer("PowerMAX", "N10", "=AUX!B40"), "não é de nenhum bloco")
para("um cartão de 12 meses a ler os preços de 24", mexer("PowerMAX", "L3", "   Tarifa PowerMAX | 18 meses"), "lê os preços de 12 meses")
para("um cartão que mistura dois produtos", mexer("PowerMAX", "T8", "=AUX!D8+X5/1000"), "dois blocos")
velho = FX.Livro(ORIGINAL)
velho.folha("PowerMAX").cel[(8, 20)].v = "0.5"
para("um valor gravado que não é o da fórmula", lambda: FX.ler(velho.bytes()), "não dão o valor gravado")

print("A conferência apanha o que se estragar")
g = {ch: precos(ch) for ch in VISTOS if ch[3] is None and ch[1] != 18}
estragada = FX.Livro(nova)
aux = estragada.folha("AUX")
x = next(aux.cel[k] for k in sorted(aux.cel) if aux.cel[k].v and estragada.valor(aux.cel[k]) == g[("MAX", 12, None, None)]["btn"][3.45]["fv"])
x.v = "0.9"
estragada.recalcular()
maus = FX.conferir(estragada.bytes(), cat, g, OPCOES)
confere("um preço trocado", any("fv ≤20,7" in m for m in maus), maus[:2])
confere("nada a dizer da boa", FX.conferir(nova, cat, g, OPCOES) == [])

guardada, FX._valores_regulados = FX._valores_regulados, lambda *a: None
para("e nada sai sem passar por ela", lambda: FX.escrever(ORIGINAL, copy.deepcopy(cat), precos, OPCOES), "não bate com os preços")
FX._valores_regulados = guardada

print("Quadro da ERSE")
p = E.precos_inventados(0)
ws = load_workbook(io.BytesIO(FX.tabela_erse(p, 8.0, "PowerX"))).active
confere("simples com débito direto e fatura eletrónica", abs(ws["C2"].value - (p["btn"][6.9]["simples"] + 0.008)) < 1e-12)
confere("a tarifa base, sem descontos", abs(ws["C23"].value - (p["btn"][6.9]["simples"] + 0.008) / 0.75) < 1e-12, ws["C23"].value)
confere("ponta acima de 20,7 kVA", abs(ws["C7"].value - (p["btn"][41.4]["ponta"] + 0.008)) < 1e-12)
confere("a potência nas três formas de pagamento", ws["J3"].value == p["potencia"][1.15]
        and abs(ws["L15"].value - p["potencia"][41.4] * 0.8 / 0.75) < 1e-12)

print(f"\n{len(FALHAS)} falha(s)")
sys.exit(1 if FALHAS else 0)
