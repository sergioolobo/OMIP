"""
teste_omip.py — conferência da aba «OMIP»: a leitura dos boletins, as contas e a página
======================================================================================
Sem rede, sem palavra-passe e sem os dados verdadeiros: boletins imitados, preços inventados e contas feitas à mão.

  python scripts/teste_omip.py            # tudo (menos de um minuto)
  python scripts/teste_omip.py boletim    # só um grupo: boletim, corrida, contas, aba
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omip_dados as OD  # noqa: E402
import omip_publico as OP  # noqa: E402
import trading_publico as TP  # noqa: E402

falhas = contas = 0


def confere(nome: str, tenho, quero) -> None:
    global falhas, contas
    contas += 1
    igual = abs(tenho - quero) < 1e-6 if isinstance(quero, float) and isinstance(tenho, (int, float)) else tenho == quero
    if not igual:
        falhas += 1
        print(f"  FALHOU {nome}: tenho {tenho!r}, quero {quero!r}")


def rebenta(nome: str, faz, com: str) -> None:
    global falhas, contas
    contas += 1
    try:
        faz()
    except OP.Erro as e:
        if com not in str(e):
            falhas += 1
            print(f"  FALHOU {nome}: a mensagem é «{e}»")
    else:
        falhas += 1
        print(f"  FALHOU {nome}: devia ter parado")


# ---------------------------------------------------------------------------
# Boletins imitados
# ---------------------------------------------------------------------------
_X = {"nominal": 100, "abre": 150, "compra": 280, "venda": 315, "preco": 360, "muda": 400, "contratos": 450}
D = dt.date


def linha(familia: str, nome: str, top: float, metade_direita: bool = False, colada: bool = False, **valores) -> list[dict]:
    """Uma linha da tabela; valores: abre, compra, venda, preco, muda (texto, como no boletim) e contratos."""
    p = [(familia, 10)] + [(t, 30 + 25 * i) for i, t in enumerate(nome.split())]
    p += [(v, _X[k]) for k, v in {"nominal": "744", **valores}.items() if v is not None]
    if metade_direita:                                  # os swaps, até 2021: o contrato outra vez e outro número com vírgula
        outra = ("SPB" + nome if colada else "SPB " + nome).split()
        p += [(t, 640 + 25 * i) for i, t in enumerate(outra)] + [("74,4", 760)]
    return [{"text": t, "x0": x - 8, "x1": x + 8, "top": top} for t, x in p]


def pagina(familia: str, precos: dict, dia, desvio_titulo: float = 0, **kw) -> list[dict]:
    """precos: {contrato: (preço, variação)} em texto. O título das colunas pode vir desalinhado, como em 2021."""
    saida = [{"text": f"{dia:%Y/%m/%d}", "x0": 780, "x1": 800, "top": 5}]
    saida += [{"text": t, "x0": x - 8 + desvio_titulo, "x1": x + 8 + desvio_titulo, "top": 20} for t, x in (("Bid", 280), ("Price", 360), ("Change", 400))]
    for i, (c, v) in enumerate(precos.items()):
        extra = v[2] if len(v) > 2 else {}
        saida += linha(familia, c, 40 + 10 * i, preco=v[0], muda=v[1], **extra, **kw)
    return saida


def precos_de(dia, base: float = 100.0) -> dict:
    """Um boletim com 14 contratos, a partir do dia da sessão."""
    um = dt.timedelta(days=1)
    nomes = [OP.nome_do_dia(dia + um), OP.nome_do_dia(dia + 2 * um), "Wk02-27", "Wk03-27", "M Jan-27", "M Feb-27", "M Mar-27", "Q1-27", "Q2-27", "Q3-27",
             "Q4-27", "YR-27", "YR-28", "YR-29"]
    return {c: (f"{base + i:.2f}".replace(".", ","), "n.a." if i < 2 else "1,00") for i, c in enumerate(nomes)}


def grupo_boletim() -> None:
    dia = D(2026, 12, 29)
    p = precos_de(dia)
    p["WE Sa02Jan-27"] = ("1,00", "0,00")
    p["PPA 27-31"] = ("2,00", "0,00")
    p["Q1-27"] = ("1.107,00", "-1.000,00", {"abre": "99,00", "compra": "98,00", "venda": "99,50", "contratos": "6"})
    p["M Feb-27"] = (None, None)                        # listado sem preço
    lido = OP.ler_paginas([pagina("FTB", p, dia, desvio_titulo=-84), pagina("FTK", {"M Jan-27": ("1,00", "1,00")}, dia),
                           pagina("FPB", precos_de(dia, 50), dia, metade_direita=True), pagina("FTS", {"M Jan-27": ("9,00", "1,00")}, dia)], dia)
    confere("contratos de Espanha, sem WE, PPA nem o que não tem preço", len(lido["es"]), 13)
    confere("contratos de Portugal", len(lido["pt"]), 14)
    confere("fecho com a compra e a venda preenchidas", lido["es"]["Q1-27"], (1107.0, -1000.0))
    confere("o título desalinhado não conta", lido["es"]["M Jan-27"], (104.0, 1.0))
    confere("primeira cotação, sem variação", lido["es"]["D We30Dec-26"], (100.0, None))
    confere("a metade dos swaps não conta", lido["pt"]["YR-29"], (63.0, 1.0))
    colada = OP.ler_paginas([pagina("FTB", p, dia), pagina("FPB", precos_de(dia, 50), dia, metade_direita=True, colada=True)], dia)
    confere("nem quando o nome vem colado («SPBQ1-27»), como em setembro de 2019", colada["pt"], lido["pt"])
    # só linhas com compra e venda, como as dos anos na segunda página
    cheia = {f"YR-{a}": (f"{a},00", "0,00", {"compra": "1,00", "venda": "2,00"}) for a in range(30, 34)}
    lido = OP.ler_paginas([pagina("FTB", precos_de(dia), dia), pagina("FTB", cheia, dia), pagina("FPB", precos_de(dia), dia)], dia)
    confere("página só com linhas cheias", lido["es"]["YR-31"], (31.0, 0.0))

    bom = [pagina("FTB", precos_de(dia), dia), pagina("FPB", precos_de(dia), dia)]
    rebenta("boletim de outro dia", lambda: OP.ler_paginas(bom, D(2026, 12, 22)), "não é o de 2026-12-22")
    trocada = [pagina("FTB", precos_de(dia), D(2026, 12, 28)), pagina("FPB", precos_de(dia), D(2026, 12, 28))]
    confere("cabeçalho com a data da véspera, como a 03/07/2020", len(OP.ler_paginas(trocada, dia)["pt"]), 14)
    rebenta("contrato que não se conhece", lambda: OP.ler_paginas([pagina("FTB", {**precos_de(dia), "H1-27": ("1,00", "1,00")}, dia)], dia), "desconhecido «H1-27»")
    rebenta("sem Portugal", lambda: OP.ler_paginas(bom[:1], dia), "0 contratos de Portugal")
    rebenta("poucos contratos", lambda: OP.ler_paginas([bom[0], pagina("FPB", {"YR-27": ("1,00", "1,00")}, dia)], dia), "1 contratos de Portugal")
    rebenta("dois preços", lambda: OP.ler_paginas([bom[0], pagina("FTB", {"YR-27": ("1,00", "1,00")}, dia)], dia), "dois preços")
    rebenta("preço impossível", lambda: OP.ler_paginas([pagina("FTB", {"YR-27": ("9.000,00", "1,00")}, dia)], dia), "9000.0")

    antes = {z: {c: v[0] - 1 for c, v in l.items()} for z, l in OP.ler_paginas(bom, dia).items()}
    sessoes = {D(2026, 12, 28): antes}
    OP.juntar_sessao(sessoes, dia, OP.ler_paginas(bom, dia), lambda *_: None)
    confere("sessão junta, só com meses, trimestres e anos", (sessoes[dia]["pt"]["YR-27"], len(sessoes[dia]["pt"]), len(sessoes[dia]["es"])), (111.0, 10, 10))
    errada = {z: {c: v + 5 for c, v in l.items()} for z, l in antes.items()}
    rebenta("a variação não bate: coluna errada", lambda: OP.juntar_sessao({D(2026, 12, 28): errada}, dia, OP.ler_paginas(bom, dia)), "a variação não é a diferença")
    # falta a sessão anterior: vale a coerência com a última que há
    lido, ditos = OP.ler_paginas(bom, dia), []
    sessoes = {D(2026, 12, 23): errada}
    OP.juntar_sessao(sessoes, dia, lido, ditos.append)
    confere("falta uma sessão pelo meio, e os preços são coerentes", (len(sessoes), "falta a sessão anterior" in ditos[0]), (2, True))
    dobro = {z: {c: v * 2 for c, v in l.items()} for z, l in antes.items()}
    rebenta("falta uma sessão, mas os preços são o dobro", lambda: OP.juntar_sessao({D(2026, 12, 23): dobro}, dia, lido), "a variação não é a diferença")
    # as colunas de 10/09/2019: a variação no lugar do preço, e a energia no da variação
    trocada = {z: {c: (v[1] or 1.0, 218.4) for c, v in l.items()} for z, l in lido.items()}
    rebenta("colunas erradas, mesmo sem nada com que comparar", lambda: OP.juntar_sessao({}, dia, trocada), "A coluna está errada")
    # um boletim com os preços da véspera, como o de 13/03/2019: de uma das zonas chega, e nem com uma sessão em falta entra
    velho = {"pt": {c: (v, 1.0) for c, v in antes["pt"].items()}, "es": lido["es"]}
    for d in (D(2026, 12, 28), D(2026, 12, 23)):
        rebenta(f"boletim repetido, a seguir a {d}", lambda d=d: OP.juntar_sessao({d: antes}, dia, velho), f"traz outra vez os preços de {d}")
    parado = {z: {c: (v, 0.0) for c, v in l.items()} for z, l in antes.items()}
    OP.juntar_sessao(sessoes := {D(2026, 12, 28): antes}, dia, parado)
    confere("um dia em que nada mexeu não é um boletim repetido", len(sessoes), 2)

    # os solares lêem-se e conferem-se à parte
    solar = OP.ler_paginas([*bom, pagina("FTS", {**precos_de(dia, 20), "PPA 27/31": ("5,00", "0,00")}, dia)], dia, OP.SOLAR)
    confere("os solares, sem os PPA", (list(solar), len(solar["sol"]), solar["sol"]["YR-27"]), (["sol"], 14, (31.0, 1.0)))
    ditos = []
    confere("sem a tabela dos solares, a sessão não se perde", OP.com_solar(lambda: OP.ler_paginas(bom, dia, OP.SOLAR), ditos.append), {"sol": {}})
    confere("e fica dito", "só li 0 contratos solares" in ditos[0] and ditos[0].startswith("::warning::"), True)
    antes_sol = {"sol": {c: v[0] - 1 for c, v in solar["sol"].items()}}
    sessoes, ditos = {D(2026, 12, 28): antes | antes_sol}, []
    OP.juntar_sessao(sessoes, dia, lido | solar, ditos.append)
    confere("sessão com solares", (sessoes[dia]["sol"]["YR-27"], len(sessoes[dia]["sol"]), ditos), (31.0, 10, []))
    # 08/10/2026: os solares desceram um terço num dia, e a conta com a véspera bate; sem a véspera, é suspeito
    desce = {"sol": {c: (v[0] - 1, -0.3 * v[0]) for c, v in solar["sol"].items()}}
    vespera = antes | {"sol": {c: p - m for c, (p, m) in desce["sol"].items()}}
    OP.juntar_sessao(sessoes := {D(2026, 12, 28): vespera}, dia, lido | desce, ditos.append)
    confere("uma grande descida que bate com a véspera entra", (len(sessoes[dia]["sol"]), ditos), (10, []))
    rebenta("a mesma, sem nada com que conferir", lambda: OP._conferir({}, dia, desce), "A coluna está errada")
    ma = {"sol": {c: (v[0] * 2, v[1]) for c, v in solar["sol"].items()}}
    sessoes = {D(2026, 12, 28): antes | antes_sol}
    OP.juntar_sessao(sessoes, dia, lido | ma, ditos.append)
    confere("solares que não batem ficam de fora, e a carga base entra", (sessoes[dia]["sol"], sessoes[dia]["pt"]["YR-27"], "ficam de fora" in ditos[-1]), ({}, 111.0, True))
    amanha = {z: {c: (v[0] + 1, 1.0) for c, v in l.items()} for z, l in (lido | solar).items()}
    OP.juntar_sessao(sessoes, D(2026, 12, 30), amanha, ditos.append)
    confere("no dia seguinte voltam, conferidos com a última sessão que os tem", (sessoes[D(2026, 12, 30)]["sol"]["YR-27"], "falta a sessão anterior" in ditos[-1]), (32.0, True))


# ---------------------------------------------------------------------------
# A corrida
# ---------------------------------------------------------------------------
def _zip(nome: str, dados: bytes) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(nome, dados)
    return b.getvalue()


def _omie(dia, valores) -> bytes:
    return ("MARGINALPDBCPT;\n" + "".join(f"{dia.year};{dia.month};{dia.day};{i};{v};999;\n" for i, v in enumerate(valores, 1)) + "*\n").encode()


def grupo_corrida() -> None:
    dia = D(2026, 12, 29)
    confere("o PDF dentro do zip", OP.boletim(dia, lambda u: _zip("boletim_20261229_parte1.pdf", b"%PDF-1")), b"%PDF-1")
    confere("um zip só com a parte 2", OP.boletim(dia, lambda u: _zip("boletim_20261229_parte2.pdf", b"%PDF-1")), None)
    confere("ainda não saiu", OP.boletim(dia, lambda u: None), None)
    rebenta("nem zip nem PDF", lambda: OP.boletim(dia, lambda u: b"<html>"), "não é um zip")
    pedidos = []
    confere("boletim antigo", OP.boletim(D(2019, 5, 3), lambda u: pedidos.append(u) or (b"%PDF-2" if "2019-05/" in u else None)), b"%PDF-2")

    confere("média de um dia à hora", OP.media_do_dia(_omie(dia, range(1, 25)).decode(), dia), 12.5)
    confere("média de um dia ao quarto de hora", OP.media_do_dia(_omie(dia, [10] * 48 + [20] * 48).decode(), dia), 15.0)
    confere("dia de 25 horas", OP.media_do_dia(_omie(D(2026, 10, 25), [8] * 100).decode(), D(2026, 10, 25)), 8.0)
    confere("dia de 23 horas", OP.media_do_dia(_omie(D(2026, 3, 29), [8] * 92).decode(), D(2026, 3, 29)), 8.0)
    confere("dia incompleto", OP.media_do_dia(_omie(dia, [8] * 95).decode(), dia), None)
    confere("ficheiro de outro dia", OP.media_do_dia(_omie(dia, [8] * 96).decode(), D(2026, 12, 28)), None)

    ditos = []
    so = lambda nome, dados: (lambda u: dados if u.endswith(nome) else b"<!DOCTYPE html>")
    confere("um dia que o OMIE republicou só tem a versão 2", OP.medias_omie([dia], ditos.append, so("marginalpdbcpt_20261229.2", _omie(dia, [9] * 96))), {dia: (9.0, 24)})
    confere("ou só o marginalpdbc", OP.medias_omie([dia], ditos.append, so("marginalpdbc_20261229.1", _omie(dia, [9] * 96))), {dia: (9.0, 24)})
    confere("nenhum ficheiro: ainda não saiu, sem aviso", (OP.medias_omie([dia], ditos.append, so("nada", b"")), ditos), ({}, []))
    confere("um ficheiro que não se lê dá aviso", (OP.medias_omie([dia], ditos.append, so("cpt_20261229.1", b"outra coisa")), "não se lê" in ditos[0]), ({}, True))

    antes = {z: {c: 50.0 + i for i, c in enumerate(("M Jan-27", "Q1-27", "YR-27"))} for z in ("pt", "es")}
    def lido(d):
        return {z: {c: (v + 1, 1.0) for c, v in l.items()} for z, l in antes.items()}

    def corre(agora, boletins, le=None):
        sessoes, omie = {D(2026, 12, 28): antes}, {d: (1.0, 24) for d in TP.dias_entre(D(2026, 11, 1), D(2026, 12, 30))}
        def pedir(u):
            if "omip" in u:
                return next((_zip("x_parte1.pdf", str(d).encode()) for d in boletins if f"{d:%Y%m%d}" in u), None)
            return _omie(D(2026, 12, 31), [7] * 96) if "20261231" in u else None
        atras, OP.DIAS_ATRAS = OP.DIAS_ATRAS, 3
        try:
            return *OP.atualizar(sessoes, omie, agora, lambda *_: None, pedir, le or (lambda pdf, d: lido(d))), sessoes, omie
        finally:
            OP.DIAS_ATRAS = atras
    ja, erro, s, o = corre(dt.datetime(2026, 12, 29, 19, 0), [D(2026, 12, 29)])
    confere("sessão nova às 19:00: escreve", (ja, erro, max(s)), (True, "", D(2026, 12, 29)))
    ja, erro, s, o = corre(dt.datetime(2026, 12, 29, 19, 0), [])
    confere("sem boletim às 19:00: espera", (ja, erro, max(s)), (False, "", D(2026, 12, 28)))
    confere("sem boletim às 21:00: escreve o OMIE", corre(dt.datetime(2026, 12, 29, 21, 0), [])[0], True)
    ja, erro, s, o = corre(dt.datetime(2026, 12, 30, 19, 0), [])
    confere("o OMIE de amanhã", (o[D(2026, 12, 31)], ja), ((7.0, 24), False))
    confere("ao sábado escreve logo o OMIE", corre(dt.datetime(2027, 1, 2, 19, 0), [])[0], True)

    def le(pdf, d):
        if d == D(2026, 12, 30):
            raise ValueError("PDF estragado")
        return lido(d)
    ja, erro, s, o = corre(dt.datetime(2026, 12, 31, 19, 0), [D(2026, 12, 29), D(2026, 12, 30), D(2026, 12, 31)], le)
    confere("um boletim estragado pelo meio: o seguinte entra, e já não é erro", (ja, erro, D(2026, 12, 30) in s, max(s)), (True, "", False, D(2026, 12, 31)))
    ja, erro, s, o = corre(dt.datetime(2026, 12, 30, 19, 0), [D(2026, 12, 29), D(2026, 12, 30)], le)
    confere("o último estragado: fica o de antes, e é erro", (ja, "PDF estragado" in erro, max(s)), (True, True, D(2026, 12, 29)))

    with tempfile.TemporaryDirectory() as t:
        raiz, sal = Path(t), b"0123456789abcdef"
        chave = TP._derivar("ensaio", sal)
        sessoes = {D(2025, 12, 30): antes | {"sol": {}}, D(2026, 12, 29): {"pt": {"YR-27": 111.35, "M Jan-27": 1.0}, "es": {"YR-27": 110.35}, "sol": {"YR-27": 34.49}}}
        omie = {D(2026, 12, 30): (161.123456, 24)}
        partes = OP.para_textos(sessoes, omie, "2026-12-29 19:00")
        confere("um ficheiro por ano e a base", sorted(partes), ["2025", "2026", "base"])
        confere("primeira escrita", OP.escrever(partes, chave, sal, raiz), ["2025.bin", "2026.bin", "base.bin"])
        confere("a mesma coisa a outra hora não escreve", OP.escrever(OP.para_textos(sessoes, omie, "2026-12-29 19:30"), chave, sal, raiz), [])
        volta = OP.de_textos(OP.ler_cifrado(chave, raiz))
        confere("ida e volta das sessões", volta[0], sessoes)
        confere("ida e volta do OMIE", volta[1], {D(2026, 12, 30): (161.1235, 24)})
        sessoes[D(2026, 12, 30)] = {"pt": {"YR-27": 112.0}, "es": {"YR-27": 111.0}, "sol": {}}
        confere("só muda o ano corrente e a base", OP.escrever(OP.para_textos(sessoes, omie, "x"), chave, sal, raiz), ["2026.bin", "base.bin"])
        em_claro = b"".join(p.read_bytes() for p in (raiz / "pub").glob("*"))
        confere("nada em claro", b"YR-27" in em_claro or b"111.35" in em_claro, False)


# ---------------------------------------------------------------------------
# As contas
# ---------------------------------------------------------------------------
def _quadros(sessoes: dict, omie: dict) -> dict:
    return OD.quadros({k: v for f in OP.para_textos(sessoes, omie, "2026-12-29 19:05").values() for k, v in f.items()})


def T(texto: str) -> pd.Timestamp:
    return pd.Timestamp(texto)


def exemplo() -> tuple[dict, dict]:
    """Sessões de todos os dias úteis de 01/09 a 29/12/2026. Portugal sobe 1 €/MWh por sessão; Espanha está 2 abaixo;
    o solar vale metade de Espanha, e só há anos a partir de 01/12."""
    sessoes = {}
    dias = [d for d in TP.dias_entre(D(2026, 9, 1), D(2026, 12, 29)) if d.weekday() < 5]
    for i, d in enumerate(dias):
        pt = {"M Jan-27": 100.0 + i, "Q1-27": 90.0 + i, "Q2-27": 60.0, "Q3-27": 70.0, "Q4-27": 80.0, "YR-27": 75.0, "YR-28": 65.0}
        if d < D(2026, 12, 1):
            pt["M Dec-26"] = 50.0 + i
        if d < D(2026, 10, 1):
            pt["Q4-26"] = 40.0 + i
        if d >= D(2026, 12, 23):                        # cinco sessões: 23, 24, 25, 28 e 29
            pt["M Feb-27"] = 200.0
        if d == dias[-1]:
            pt["M Mar-27"] = 210.0
        es = {c: v - 2 for c, v in pt.items()}
        sessoes[d] = {"pt": pt, "es": es, "sol": {c: v / 2 for c, v in es.items() if c[0] != "Y" or d >= D(2026, 12, 1)}}
    omie = {d: (120.0 if d.month == 12 else 60.0, OP.horas_do_dia(d)) for d in TP.dias_entre(D(2026, 9, 1), D(2026, 12, 31))}
    return sessoes, omie


def grupo_contas() -> None:
    def c(nome):
        x = OD.contrato(nome)
        return x["tipo"], f"{x['inicio']:%Y-%m-%d}", f"{x['fim']:%Y-%m-%d}", x["dias"]
    confere("fevereiro bissexto", c("M Feb-28"), ("M", "2028-02-01", "2028-02-29", 29))
    confere("dezembro", c("M Dec-26"), ("M", "2026-12-01", "2026-12-31", 31))
    confere("trimestre", c("Q4-26"), ("T", "2026-10-01", "2026-12-31", 92))
    confere("ano bissexto", c("YR-28"), ("A", "2028-01-01", "2028-12-31", 366))
    confere("descrição", OD.contrato("Q3-27")["descricao"], "3.º trimestre 2027")

    # o índice: em dezembro, os 12 meses são os quatro trimestres de 2027
    precos = {"M Jan-27": 1.0, "Q1-27": 130.75, "Q2-27": 83.0, "Q3-27": 114.56, "Q4-27": 117.21, "YR-27": 5.0}
    x = OD.composicao(precos, T("2026-12-29"))
    confere("trimestres inteiros", x, [("Q1-27", 130.75, 90), ("Q2-27", 83.0, 91), ("Q3-27", 114.56, 92), ("Q4-27", 117.21, 92)])
    confere("o índice de 29/12/2026", OD.media(x), (130.75 * 90 + 83 * 91 + 114.56 * 92 + 117.21 * 92) / 365)
    # em novembro começa em dezembro, solto, e acaba em outubro e novembro de 2027, sem mensal: pelo trimestre
    x = OD.composicao({**precos, "M Dec-26": 200.0}, T("2026-11-17"))
    confere("mês solto no início e trimestre no fim", (x[0], x[-1]), (("M Dec-26", 200.0, 31), ("Q4-27", 117.21, 61)))
    x = OD.composicao({"M Dec-26": 1.0, "Q1-27": 1.0, "Q2-27": 1.0, "Q3-27": 1.0, "YR-27": 9.0}, T("2026-11-17"))
    confere("sem trimestre, pelo ano", x[-1], ("YR-27", 9.0, 61))
    confere("um mês sem nada", OD.composicao({"Q1-27": 1.0}, T("2026-12-29")), None)

    sessoes, omie = exemplo()
    q = _quadros(sessoes, omie)
    ses, hoje = q["sessoes"][-1], T("2026-12-30")
    k = len(sessoes)                                    # 86 sessões, a última é a de índice 85
    confere("sessões", (k, f"{ses:%Y-%m-%d}"), (86, "2026-12-29"))
    confere("índice de Portugal", q["indice"]["pt"].iloc[-1], (175.0 * 90 + 60 * 91 + 70 * 92 + 80 * 92) / 365)
    confere("índice de Espanha", q["indice"]["es"].iloc[-1], (175.0 * 90 + 60 * 91 + 70 * 92 + 80 * 92) / 365 - 2)

    d = OD.por_entregar(OD.na_sessao(q, ses), ses, hoje)
    confere("por ordem: meses, trimestres, anos", list(d.index), ["M Jan-27", "M Feb-27", "M Mar-27", "Q1-27", "Q2-27", "Q3-27", "Q4-27", "YR-27", "YR-28"])
    confere("a 1 de janeiro só ficam os que não começaram", list(OD.por_entregar(OD.na_sessao(q, ses), ses, T("2027-01-01")).index),
            ["M Feb-27", "M Mar-27", "Q2-27", "Q3-27", "Q4-27", "YR-28"])

    x = OD.curva(q, ses, OD.inicio_da_curva(ses, hoje))
    confere("a curva são os 12 meses a seguir", (f"{x.index[0]:%Y-%m-%d}", f"{x.index[-1]:%Y-%m-%d}"), ("2027-01-01", "2027-12-31"))
    confere("a 30/11 começa em dezembro; a 1/12, em janeiro", [f"{OD.inicio_da_curva(T('2026-11-30'), T(h)):%Y-%m-%d}" for h in ("2026-11-30", "2026-12-01")],
            ["2026-12-01", "2027-01-01"])
    confere("mês, mês, mês, trimestre", [x["contrato"][T(t)] for t in ("2027-01-01", "2027-02-28", "2027-03-31", "2027-04-01")],
            ["M Jan-27", "M Feb-27", "M Mar-27", "Q2-27"])
    confere("preço de cada zona", (x["pt"][T("2027-01-20")], x["es"][T("2027-01-20")]), (185.0, 183.0))
    confere("faixas", [(t, (b - a).days + 1) for a, b, t in OD.trocos(x)], [("M", 90), ("T", 275)])
    velha = OD.curva(q, OD.sessao_ate(q, ses - OD.COMPARAR["3 meses"]), T("2026-12-01"))
    confere("há três meses, fevereiro só tinha o trimestre", (velha["contrato"].iloc[0], velha["contrato"][T("2027-02-01")]), ("M Dec-26", "Q1-27"))
    so_ano = _quadros({D(2026, 12, 29): {"pt": {"YR-27": 75.0}, "es": {}}}, omie)
    y = OD.curva(so_ano, T("2026-12-29"), T("2026-12-01"))
    confere("um dia sem contrato fica vazio", (int(y["pt"].isna().sum()), len(OD.trocos(y))), (31, 1))
    confere("há três meses, janeiro valia menos", velha["pt"][T("2027-01-20")], 100.0 + sorted(sessoes).index(D(2026, 9, 29)))
    confere("a sessão até um domingo é a de sexta", f"{OD.sessao_ate(q, T('2026-12-27')):%Y-%m-%d}", "2026-12-25")
    confere("antes da primeira sessão", OD.sessao_ate(q, T("2026-08-01")), None)

    cartoes = {c["titulo"]: c for c in OD.cartoes(q, hoje)}
    confere("os quatro cartões", len(cartoes), 4)
    m = cartoes["Próximo contrato mensal"]
    confere("o mensal, em 30 sessões", (m["valor"], m["muda"], m["sessoes"], m["curto"]), (185.0, 29.0, 30, "Jan 2027"))
    fev = {c["titulo"]: c for c in OD.cartoes(q, T("2027-01-04"))}["Próximo contrato mensal"]
    confere("em janeiro passa a fevereiro, que só tem cinco sessões", (fev["curto"], fev["sessoes"], fev["muda"]), ("Fev 2027", 5, 0.0))
    confere("a janela do índice", cartoes["Índice 12 meses"]["curto"], "Jan 2027 a Dez 2027")

    t = OD.quadro(q, "pt", hoje).set_index("contrato")
    confere("variação face à sessão anterior", t.at["M Jan-27", "var"], 1.0)
    confere("12 meses", (t.at["M Jan-27", "media"], t.at["M Jan-27", "minimo"], t.at["M Jan-27", "maximo"], t.at["M Jan-27", "sessoes"]), (142.5, 100.0, 185.0, 86))
    confere("numa semana, cinco sessões", t.at["M Jan-27", "semana"], 5.0)
    confere("num mês (29/11 é domingo: vale 27/11)", t.at["M Jan-27", "mes"], float(85 - sorted(sessoes).index(D(2026, 11, 27))))
    confere("contrato novo: sem variação nem média", (pd.isna(t.at["M Mar-27", "var"]), pd.isna(t.at["M Mar-27", "media"])), (True, True))

    t = OD.quadro(q, "sol", hoje).set_index("contrato")
    confere("solar: os mesmos contratos, com os preços dele", (len(t), t.at["M Jan-27", "valor"], t.at["M Jan-27", "var"], t.at["M Jan-27", "media"]), (9, 91.5, 0.5, 70.25))
    confere("solar: só contam as sessões em que o houve", t.at["YR-27", "sessoes"], 21)
    antigo = {k: "\n".join(l.rsplit(",", 1)[0] for l in v.splitlines()) if k.startswith("sessoes") else v
              for f in OP.para_textos(sessoes, omie, "x").values() for k, v in f.items()}
    confere("um ficheiro de antes dos solares lê-se na mesma", (len(OD.quadro(OD.quadros(antigo), "es", hoje)), len(OD.quadro(OD.quadros(antigo), "sol", hoje))), (9, 0))

    confere("em negociação", list(OD.disponiveis(q, "A", "Em negociação", hoje).index), ["YR-27", "YR-28"])
    confere("terminados", list(OD.disponiveis(q, "M", "Terminados", hoje).index), ["M Dec-26"])

    e = OD.expectativa(q, "M").set_index("contrato")
    confere("só o mês que já fechou", list(e.index), ["M Dec-26"])
    antes = [50.0 + i for i in range(65)]               # 65 sessões de 01/09 a 30/11
    confere("dezembro: final, OMIE, desvio, médio, sessões", (e["final"].iloc[0], e["real"].iloc[0], e["desvio"].iloc[0], e["medio"].iloc[0], e["sessoes"].iloc[0]),
            (antes[-1], 120.0, antes[-1] - 120, sum(antes) / 65 - 120, 65))
    trimestre = OD.expectativa(q, "T").iloc[0]
    horas = (31 * 24 + 1 + 30 * 24, 31 * 24)            # outubro tem mais uma hora
    confere("o trimestre pesa cada dia pelas horas", trimestre["real"], (60 * horas[0] + 120 * horas[1]) / sum(horas))
    confere("sem o OMIE todo, o período não fecha", len(OD.expectativa(_quadros(sessoes, {d: v for d, v in omie.items() if d < D(2026, 12, 31)}), "M")), 0)
    sem_um = {d: v for d, v in omie.items() if d != D(2026, 12, 8)}
    confere("um dia em falta a meio também não", len(OD.expectativa(_quadros(sessoes, sem_um), "M")), 0)
    b = OD.balanco(pd.DataFrame({"desvio": [10.0, -4.0, -3.0]}))
    confere("balanço", (b["medio"], round(b["absoluto"], 6), b["abaixo"], b["acima"]), (1.0, round(17 / 3, 6), 2, 1))
    confere("a frase", "€/MWh abaixo**] do que veio a acontecer" in OD.frase(OD.expectativa(q, "M").iloc[0]), True)
    confere("a frase, com a cor", OD.frase(OD.expectativa(q, "M").iloc[0]).count(":green["), 2)
    confere("mais caro a vermelho, igual sem cor", (OD.colorido(1, "x"), OD.colorido(0.001, "x")), (":red[**x**]", "**x**"))

    # as áreas do gráfico: 90, 110, 100 contra 100; a travessia fica a meio do 1.º dia
    s = pd.Series([90.0, 110.0, 100.0], index=[T("2026-12-01"), T("2026-12-02"), T("2026-12-03")])
    baixo, cima = OD.areas(s, 100.0)
    confere("áreas: o ponto da travessia", str(baixo.index[1]), "2026-12-01 12:00:00")
    confere("áreas: por baixo e por cima", (list(baixo), list(cima)), ([90.0, 100.0, 100.0, 100.0], [100.0, 100.0, 110.0, 100.0]))
    confere("áreas: sempre abaixo, nada por cima", [list(x) for x in OD.areas(s - 50, 100.0)], [[40.0, 60.0, 50.0], [100.0] * 3])


# ---------------------------------------------------------------------------
# A página
# ---------------------------------------------------------------------------
_PAGINA = """
import sys
from pathlib import Path
sys.path.insert(0, {pasta!r})
import omip_dados, omip_publico, omip_tab, trading_publico
import datetime as dt
raiz = Path({raiz!r})
for f in (omip_dados.origem, omip_dados.assinatura):
    f.__defaults__ = (raiz,)
omip_dados.ler.__defaults__ = ("", raiz)
trading_publico._agora = lambda: dt.datetime(2026, 12, 30, 15, 0)
omip_tab.render()
"""


def grupo_aba() -> None:
    from streamlit.testing.v1 import AppTest

    sessoes, omie = exemplo()
    partes = OP.para_textos(sessoes, omie, "2026-12-29 19:05")
    with tempfile.TemporaryDirectory() as t:
        raiz, sal = Path(t), b"0123456789abcdef"
        OP.escrever(partes, TP._derivar("ensaio", sal), sal, raiz)
        app = AppTest.from_string(_PAGINA.format(pasta=str(Path(__file__).resolve().parent), raiz=t), default_timeout=60).run()
        confere("sem palavra-passe não mostra nada", (len(app.exception), len(app.get("html")), len(app.text_input)), (0, 0, 1))
        app.text_input[0].set_value("errada")
        app.button[0].click().run()
        confere("palavra-passe errada", [e.value for e in app.error], ["Palavra-passe errada."])
        app.text_input[0].set_value("ensaio")
        app.button[0].click().run()
        confere("com a palavra-passe abre", (len(app.exception), len(app.error)), (0, 0))
        htmls = " ".join(str(h.proto.body) for h in app.get("html"))
        confere("cartões e as duas tabelas", (htmls.count('class="omip-cartao '), htmls.count("<tbody>")), (4, 2))
        confere("o valor do mensal", "185,00" in htmls, True)
        esq, dir_ = htmls.split("<h5>")[1:]
        confere("solar à esquerda, baseload de Espanha à direita", (esq[:14], dir_[:17]), ("Espanha, solar", "Espanha, baseload"))
        confere("cada uma com os seus preços", (">91,50<" in esq, ">183,00<" in dir_, esq.count('class="tipo"'), dir_.count('class="tipo"')), (True, True, 3, 3))
        graficos = len(app.get("plotly_chart"))
        confere("três gráficos", graficos, 3)

        def escolhe(chave, *valores):
            for v in valores:
                app.session_state[chave] = v
                app.run()
                confere(f"{chave} = {v}", [e.message for e in app.exception], [])
        escolhe("omip_comparar", "1 semana", "1 mês", "3 meses")
        escolhe("omip_vista", *OD.TIPOS.values(), "Contínua (12 meses)")
        escolhe("omip_ev_tipo", "Índice 12 meses", "Mensais", "Trimestrais", "Anuais")
        escolhe("omip_ev_zona", "Ambas", "Espanha")
        escolhe("omip_ev_quais", "Terminados", "Todos")
        escolhe("omip_ac_quantos", "Todos")
        escolhe("omip_ac_tipo", "Trimestrais", "Anuais", "Mensais")
        confere("sem avisos de atraso", [w.value for w in app.warning], [])

        escolhe("omip_comparar", "1 mês")
        confere("a comparação diz se está mais caro, com a cor", any("Face a " in m.value and ":red[" in m.value for m in app.markdown), True)
        escolhe("omip_vista", "Mensais")
        confere("e por contrato", any("Face a " in m.value and ":red[**1 contrato mais caro**]" in m.value for m in app.markdown), True)

        vazio = AppTest.from_string(_PAGINA.format(pasta=str(Path(__file__).resolve().parent), raiz=str(raiz / "nada")), default_timeout=60).run()
        confere("sem dados, di-lo", ([i.value for i in vazio.info], len(vazio.exception)), (["Ainda não há cotações do OMIP neste servidor."], 0))

    import omip_tab as OT
    ultima = max(sessoes)
    q = _quadros(sessoes | {ultima: sessoes[ultima] | {"sol": {}}}, omie)
    confere("uma sessão sem solares di-lo, e não rebenta", "não trouxe estes preços" in OT._tabela(q, "sol", T("2026-12-30")), True)
    t = pd.DataFrame({"periodo": ["a", "b", "c", "d"], "final": [80.0, 120.0, 100.0, 300.0], "real": [100.0] * 4, "desvio": [-20.0, 20.0, 0.0, 200.0],
                      "desvio_pct": [-20.0, 20.0, 0.0, 200.0], "medio": [5.0, -5.0, 0.0, 0.0], "sessoes": [1000] * 4})
    est = OT._colorir(t)
    est._compute()
    cor = {(l, est.columns[c]): dict(v).get("background-color", "") for (l, c), v in est.ctx.items()}
    verde = lambda c: bool(c) and int(c[3:5], 16) > int(c[1:3], 16)
    vermelho = lambda c: bool(c) and int(c[1:3], 16) > int(c[3:5], 16)
    confere("abaixo do OMIE é verde, na cotação e no desvio", [verde(cor[0, k]) for k in ("final", "desvio", "desvio_pct")], [True] * 3)
    confere("acima é vermelho", [vermelho(cor[1, k]) for k in ("final", "desvio", "desvio_pct")], [True] * 3)
    confere("igual não tem cor", [cor.get((2, k), "") for k in ("final", "desvio", "medio")], [""] * 3)
    confere("o desvio médio tem a cor dele", (vermelho(cor[0, "medio"]), verde(cor[1, "medio"])), (True, True))
    confere("o OMIE e as sessões não têm cor", [cor.get((0, k), "") for k in ("periodo", "real", "sessoes")], [""] * 3)
    papel = OT.tema.PAGINA["pagina"]
    longe = lambda c: sum(abs(int(c[i:i + 2], 16) - int(papel[i:i + 2], 16)) for i in (1, 3, 5))
    confere("maior desvio, mais longe da cor da página, até ao limite", (longe(cor[3, "final"]) > longe(cor[1, "final"]), OT._fundo(200) == OT._fundo(OT.CHEIO)), (True, True))
    mostra = [[est._display_funcs[l, c](t[est.columns[c]][l]) for c in range(1, 7)] for l in (0,)]
    confere("números à portuguesa", mostra, [["80,00", "100,00", "−20,00", "−20,0 %", "+5,00", "1\u202f000"]])


GRUPOS = {"boletim": grupo_boletim, "corrida": grupo_corrida, "contas": grupo_contas, "aba": grupo_aba}

if __name__ == "__main__":
    for nome in sys.argv[1:] or GRUPOS:
        GRUPOS[nome]()
    print(f"{contas} conferências, {falhas} falhas")
    sys.exit(1 if falhas else 0)
