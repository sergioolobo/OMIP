"""
dados_de_ensaio.py — dados inventados para os testes dos tarifários
===================================================================
Uma Ficha de Produtos pequena, com a forma da verdadeira (a folha AUX com os blocos de preços e os cartões que a leem), e os
dados do pricing que o motor usa. Este repositório é público: aqui não há preços, margens nem K verdadeiros.
"""
from __future__ import annotations

import datetime as dt
import io
import re
import zipfile

import numpy as np
import pandas as pd

import ficha_xlsx as FX
import pricing_dados as PD
import tarifas as TF

CAMPANHA = ("Campanha com entrada em vigor a partir de dia 01/11/2026, data limite de contratação até dia 15/11/2026, e com data "
            "de início de fornecimento até dia 01/01/2027")


# ------------------------------------------------------------------ dados do pricing
def dados(forma=None, k_ano=None, o_tri=None) -> dict:
    """forma(mês, tipo, quarto de hora) -> coeficiente do OMIE; por omissão, o mesmo preço o dia todo."""
    forma = forma or (lambda m, t, i: 1.0)
    f = pd.DataFrame([{"mes": m, "tipo": t, "q": i, "coef": forma(m, t, i)} for m in range(1, 13) for t in PD.TIPOS_DIA
                      for i in range(96)])
    # o perfil A consome de dia, o C ao fim do dia; ao domingo, menos
    peso = {"util": 1.0, "sab": 0.8, "dom": 0.6}
    dia = {"A": lambda i: 2.0 if 32 <= i < 72 else 1.0, "C": lambda i: 3.0 if 72 <= i < 92 else 1.0}
    fp = pd.DataFrame([{"perfil": p, "tipo": t, "q": i, "coef": peso[t] * dia[p](i)} for p in dia for t in PD.TIPOS_DIA
                       for i in range(96)])
    sp = pd.DataFrame([{"perfil": p, "mes": m, "parte": 1 / 12} for p in dia for m in range(1, 13)])
    return {"forma": f, "forma_perfis": fp, "sazonal_perfis": sp,
            "sazonal": pd.DataFrame({"mes": range(1, 13), "k_ano": k_ano or [1.0] * 12, "o_trimestre": o_tri or [1.0] * 12}),
            "pesos": pd.DataFrame([{"perfil": "A", "tipo": t, "P": 0.2, "C": 0.5, "VN": 0.2, "SV": 0.1}
                                   for t in ("semanal", "diario")]),
            "lancamento": {"pressupostos": pressupostos()}}


def pressupostos() -> dict:
    kva = [f"{k:g}" for k in TF.POTENCIAS]
    return {"margem": {"12": 0.10, "15": 0.10, "18": 0.10, "24": 0.20, "36": 0.20}, "cgs": {"BTN": 30.0, "NBTN": 40.0},
            "custos_indiretos": 1.0, "fee": 2.0,
            "k_interno": {p: {"omissao": [5.0, 7.0]} for p in TF.PRODUTOS},
            "novos_periodos": {**dict.fromkeys(("MAT", "AT", "MT", "BTE"), "2027-04-01"), "BTN": "2027-07-01"},
            "potencia": {"fixo_ano": 36.5, "risco_ano": 10.0, "pagamentos_dia": 0.02, "amigo_dia": 0.0, "minimo_max": 0.5,
                         "go_k_dia": 0.01, "consumos": {k: 2.0 * (i + 1) for i, k in enumerate(kva)},
                         "go_comissao": {e: {k: 36.5 * n for k in kva} for n, e in enumerate(("I", "II", "III", "IV"), 1)}}}


def cotacoes(preco: float = 100.0, data=dt.date(2026, 12, 29), **mais) -> dict:
    return {"data": data, "mes": {}, "tri": {}, "ano": {a: preco for a in (2026, 2027, 2028, 2029, 2030)}, **mais}


# ------------------------------------------------------------------ a ficha
def _titulo(ch) -> str:
    prod, prazo, tri, _ = ch
    nome = {"FLEX": "POWERFLEX FIXO EMPRESAS", "MAX": "POWERMAX e POWERMAX MISTO", "TRUST": "TRUST"}[prod]
    return f"{nome} - {prazo}M" + (f" {tri[0]} Q{tri[1]}" if tri else "")


def _aux(ws, ch, n, p) -> dict:
    """Os dois quadros de um produto na AUX. -> {'btn': (linha, coluna) do 1.º €/dia, 'nb': (linha, coluna) da 1.ª ponta}"""
    c = 2 + 10 * n
    for r in (2, 21):
        ws.cell(r, c, "TARIFA"), ws.cell(r, c + 1, _titulo(ch))
    for i, t in enumerate(["Potência Contratada (kVA)", "Potência €/Dia", "Simples €/kWh", "Fora Vazio €/kWh", "Vazio €/kWh",
                           "Ponta €/kWh", "Cheias €/kWh", "Vazio €/kWh"]):
        ws.cell(5, c + i, t)
    for i, kva in enumerate(TF.POTENCIAS):
        ws.cell(6 + i, c, kva), ws.cell(6 + i, c + 1, p["potencia"][kva])
        for j, op in enumerate(FX.OPCOES):
            ws.cell(6 + i, c + 2 + j, p["btn"][kva].get(op, "-"))
    ws.cell(23, c, "Nível de Tensão")
    for j, t in enumerate(["Ponta", "Cheias", "Vazio", "Super Vazio"]):
        ws.cell(24, c + 2 + j, t)
    for i, (ln, rot) in enumerate(zip(FX.LINHAS_NBTN, [("MT", "Semanal"), (None, "Semanal Opcional"), ("BTE", "Semanal"),
                                                       (None, "Diário")])):
        ws.cell(25 + i, c, rot[0]), ws.cell(25 + i, c + 1, rot[1])
        for j, x in enumerate(PD.PERIODOS):
            ws.cell(25 + i, c + 2 + j, p["nbtn"][ln][x])
    return {"btn": (6, c + 1), "nb": (25, c + 2)}


def _cartao(ws, c0, titulo, onde, k_btn, k_mt, tar, campanha=False) -> None:
    L = FX.letra
    ws.cell(3, c0, f"   Tarifa {titulo}"), ws.cell(30, c0, f"   Tarifa {titulo}")
    for r, k in ((4, k_btn), (31, k_mt)):
        ws.cell(r, c0 + 12, "K"), ws.cell(r + 1, c0 + 12, k)
    kb, kn = f"{L(c0 + 12)}5", f"{L(c0 + 12)}32"
    ws.cell(8, c0 + 1, "POTÊNCIA\n(kVA)")
    for j, t in enumerate(["DD +FE ", "DD ou FE ", "MB + FP"]):
        ws.cell(8, c0 + 2 + j, t), ws.cell(9, c0 + 2 + j, "€/DIA")
    (r1, a1), (r2, a2) = onde["btn"], onde["nb"]
    fator = ["{}", "={}/0.75*0.775", "={}/0.75*0.8"]
    for i, kva in enumerate(TF.POTENCIAS):
        ws.cell(10 + i, c0 + 1, kva), ws.cell(10 + i, c0 + 2, f"=+AUX!{L(a1)}{r1 + i}")
        for j in (1, 2):
            ws.cell(10 + i, c0 + 2 + j, fator[j].format(f"+{L(c0 + 2)}{10 + i}"))
    if campanha:
        ws.cell(28, c0, CAMPANHA)
    for m, nome in enumerate(["DD + FE", "DD ou FE", "MB + FP"]):
        r = 8 + 6 * m
        ws.cell(r, c0 + 6, nome), ws.merge_cells(start_row=r, end_row=r + 5, start_column=c0 + 6, end_column=c0 + 6)

        def preco(rr, cc, linha_aux, opcao):
            x = f"=AUX!{L(a1 + 1 + FX.OPCOES.index(opcao))}{linha_aux}+{kb}/1000" if m == 0 else \
                fator[m].format(f"{L(cc)}{rr - 6 * m}")
            ws.cell(rr, cc, x)
        ws.cell(r, c0 + 7, "Simples"), preco(r, c0 + 8, r1 + 2, "simples")
        ws.cell(r + 1, c0 + 7, "Bi-Horário"), ws.cell(r + 1, c0 + 8, "Fora Vazio"), ws.cell(r + 1, c0 + 9, "Vazio")
        preco(r + 2, c0 + 8, r1 + 2, "fv"), preco(r + 2, c0 + 9, r1 + 2, "v")
        ws.cell(r + 3, c0 + 7, "Tri-Horário")
        for j, (t, op) in enumerate((("Ponta", "ponta"), ("Cheias", "cheias"), ("Vazio", "vazio"))):
            ws.cell(r + 3, c0 + 8 + j, t)
            for d, faixa, la in ((4, "≤20,7", r1 + 2), (5, "≥27,6", r1 + 12)):
                ws.cell(r + d, c0 + 7, faixa), preco(r + d, c0 + 8 + j, la, op)
        s = 40 + 6 * m
        ws.cell(s, c0 + 6, nome), ws.merge_cells(start_row=s, end_row=s + 4, start_column=c0 + 6, end_column=c0 + 6)
        for i, (nivel, ciclo) in enumerate([("MT", "Semanal"), (None, "Semanal Opcional"), ("BTE", "Semanal"), (None, "Diário")]):
            ws.cell(s + 1 + i, c0 + 7, nivel), ws.cell(s + 1 + i, c0 + 8, ciclo)
            for j in range(4):
                ws.cell(s + 1 + i, c0 + 9 + j, f"=AUX!{L(a2 + j)}{r2 + i}+{kn}/1000" if m == 0 else
                        fator[m].format(f"{L(c0 + 9 + j)}{41 + i}"))
    for j, t in enumerate(["Ciclo", "Potência Contratada", "Potência Horas de Ponta"]):
        ws.cell(33, c0 + 2 + j, t)
    for i, (nivel, ciclo) in enumerate([("MT", "Semanal "), (None, "Semanal Opcional"), ("BTE", "Semanal"), (None, "Diário")]):
        ponta, contratada = tar["MT" if i < 2 else "BTE"]
        ws.cell(34 + i, c0 + 1, nivel), ws.cell(34 + i, c0 + 2, ciclo)
        ws.cell(34 + i, c0 + 3, contratada), ws.cell(34 + i, c0 + 4, ponta)


def _formulario(ws, nome, prazos) -> None:
    for r, (rot, v) in enumerate([("Data de Atualização ", dt.date(2026, 10, 30)), ("Nome da Tarifa ", nome),
                                  ("Designação do EGASI ", f"Tarifa {nome}"), ("Designação Fatura ", nome),
                                  ("Data Início da Oferta ", dt.date(2026, 11, 1)), ("Data Fim da Oferta ", dt.date(2026, 11, 30)),
                                  ("Data Limite de Contratualização", dt.date(2026, 11, 30)),
                                  ("Período de Vigência Contratual ", " ou ".join(map(str, prazos)) + " meses"),
                                  ("Fidelização ", prazos[0] if len(prazos) == 1 else " ou ".join(map(str, prazos)))], 6):
        ws.cell(r, 2, rot), ws.cell(r, 3, v)


def fechar(livro) -> bytes:
    """O que o openpyxl grava, passado à forma em que o Excel o deixa: os textos numa lista e as fórmulas com o valor."""
    b = io.BytesIO()
    livro.save(b)
    textos: list[str] = []

    def texto(m) -> str:
        textos.append(f"<si>{m[2]}</si>")
        return f'<c{m[1]} t="s"><v>{len(textos) - 1}</v></c>'

    R, T = "http://schemas.openxmlformats.org/officeDocument/2006/relationships", "application/vnd.openxmlformats-officedocument"
    novo = io.BytesIO()
    with zipfile.ZipFile(b) as a, zipfile.ZipFile(novo, "w", zipfile.ZIP_DEFLATED) as z:
        partes = {n: re.sub(r"&#(\d+);", lambda m: chr(int(m[1])), a.read(n).decode("utf-8")) for n in a.namelist()}
        for n in [n for n in partes if n.startswith("xl/worksheets/")]:
            partes[n] = re.sub(r'<c\b([^>]*?) t="inlineStr"><is>(.*?)</is></c>', texto, partes[n], flags=re.S)
        if "xl/sharedStrings.xml" not in partes:
            partes["xl/sharedStrings.xml"] = ('<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                                              + "".join(textos) + "</sst>")
            partes["xl/_rels/workbook.xml.rels"] = partes["xl/_rels/workbook.xml.rels"].replace(
                "</Relationships>", f'<Relationship Type="{R}/sharedStrings" Target="sharedStrings.xml" Id="rIdT"/></Relationships>')
            partes["[Content_Types].xml"] = partes["[Content_Types].xml"].replace(
                "</Types>", f'<Override PartName="/xl/sharedStrings.xml" ContentType="{T}.spreadsheetml.sharedStrings+xml"/></Types>')
        wb = re.sub(r"<definedNames\s*/>|<definedNames>.*?</definedNames>", "", partes["xl/workbook.xml"], flags=re.S)
        partes["xl/workbook.xml"] = re.sub(r"<workbook\b", f'<workbook xmlns:r="{R}"', wb, count=1)
        for n, d in partes.items():
            z.writestr(n, d.encode("utf-8"))
    liv = FX.Livro(novo.getvalue())
    liv.recalcular()
    return liv.bytes()


def precos_inventados(n: int) -> dict:
    """Preços todos diferentes uns dos outros, para uma troca de coluna ou de linha se ver logo."""
    return {"potencia": {k: round(0.1 + 0.01 * i + n / 1000, 6) for i, k in enumerate(TF.POTENCIAS)},
            "btn": {k: {op: round(0.2 + 0.01 * j + n / 1000 + (0.0005 if k > TF.LIMITE_BTN else 0), 6)
                        for j, op in enumerate(FX.OPCOES)
                        if (op == "simples" if k in TF.SO_SIMPLES else k <= TF.LIMITE_BTN or op in ("ponta", "cheias", "vazio"))}
                    for k in TF.POTENCIAS},
            "nbtn": {ln: {p: round(0.1 + 0.01 * i + 0.002 * j + n / 1000, 6) for j, p in enumerate(PD.PERIODOS)}
                     for i, ln in enumerate(FX.LINHAS_NBTN)}}


BLOCOS = [("FLEX", 12, None, None), ("FLEX", 24, None, None), ("MAX", 12, None, None), ("MAX", 24, None, None),
          ("TRUST", 12, (2027, 1), None), ("TRUST", 12, (2027, 2), None)]


def ficha(precos: dict | None = None, mexer=None) -> bytes:
    """Três folhas: PowerFLEX Fixo (12 e 24 meses), PowerMAX (12 e 24) e TRUST 12m (dois trimestres). precos: {chave do bloco:
    preços}; mexer(livro do openpyxl): para a estragar de propósito."""
    from openpyxl import Workbook
    precos = precos or {ch: precos_inventados(n) for n, ch in enumerate(BLOCOS)}
    wb = Workbook()
    aux = wb.active
    aux.title = "AUX"
    onde = {ch: _aux(aux, ch, n, precos[ch]) for n, ch in enumerate(BLOCOS)}
    tar = {"MT": (0.21, 0.03), "BTE": (0.51, 0.04)}
    for folha, nome, prod, cartoes in (
            ("PowerFLEX Fixo", "PowerFLEX Fixo", "FLEX", [(12, None, 4, 6), (24, None, 5, 7)]),
            ("PowerMAX", "PowerMAX", "MAX", [(12, None, 8, 9), (24, None, 10, 11)]),
            ("TRUST 12m", "PowerTrust 12 meses", "TRUST", [(12, (2027, 1), 2, 3), (12, (2027, 2), 12, 13)])):
        ws = wb.create_sheet(folha)
        _formulario(ws, nome, sorted({c[0] for c in cartoes}))
        for i, (prazo, tri, kb, kn) in enumerate(cartoes):
            titulo = f"TRUST | {prazo} meses - Início em Q{tri[1]} {tri[0]}" if tri else f"{nome} | {prazo} meses"
            _cartao(ws, 12 + FX.PASSO * i, titulo, onde[(prod, prazo, tri, None)], kb, kn, tar, campanha=bool(tri))
    if mexer:
        mexer(wb)
    return fechar(wb)
