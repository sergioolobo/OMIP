"""
omip_publico.py — as cotações do OMIP e a média do OMIE para a aba «OMIP», todos os dias às 19:00
================================================================================================
Corre num servidor da empresa sempre ligado (scripts/servidor_publico, omip-publico.timer), sem o computador do
escritório:

  1. descarrega o boletim de mercado de cada sessão que falte (https://www.omip.pt/en/downloads, «Market Bulletins») e
     lê o preço de fecho («Settlement Price») dos futuros de carga base de Espanha (FTB) e de Portugal (FPB) e dos solares de
     Espanha (FTS): os meses, os trimestres e os anos (os diários e os semanais não se guardam). Os solares lêem-se e
     conferem-se à parte: se vierem estragados, a sessão entra sem eles, com aviso;
  2. descarrega do OMIE os preços do mercado diário em Portugal e guarda a média de cada dia;
  3. escreve tudo cifrado em omip/pub, com a palavra-passe do dashboard: um ficheiro por ano de sessões, para só mudar o do
     ano corrente, e a base (médias do OMIE e datas). Os boletins são públicos, mas o aviso legal do OMIP não deixa
     republicá-los sem autorização, e o repositório é público: por isso nada disto vai em claro.

O boletim sai quase sempre entre as 18:00 e as 19:00, e às vezes até às 20:30: o temporizador volta a tentar. Uma corrida
sem sessão nova não escreve nada antes das 21:00, para o dashboard não reiniciar duas vezes na mesma noite.

O preço de fecho e a variação são as duas últimas colunas com casas decimais, e é por aí que se acham (os títulos das
colunas estiveram desalinhados dos números em 2021). Um boletim que mude de formato faz parar: a variação que o OMIP lá põe
tem de ser a diferença para a sessão anterior, e quem ler a coluna errada não passa nessa conta.

Uso:
  python scripts/omip_publico.py --atualizar     # o que falta; escreve omip/pub (palavra-passe em TRADING_PALAVRA_PASSE)
  python scripts/omip_publico.py --sondar        # descarrega e lê o último boletim, sem escrever nada
  python scripts/omip_publico.py --historico PASTA           # refaz tudo desde 2018, com os boletins já guardados em PASTA;
                                                             # escreve omip/dados, em claro, só neste computador
  python scripts/omip_publico.py --cifrar        # omip/dados -> omip/pub, uma vez, depois do --historico
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import datetime as dt
import io
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import trading_publico as TP
from trading_publico import Erro

RAIZ = Path(__file__).resolve().parent.parent / "omip"
PRIMEIRA = dt.date(2018, 1, 2)          # o boletim mais antigo no site do OMIP
FAMILIAS = {"FTB": "es", "FPB": "pt"}   # MIBEL SPEL e PTEL, carga base
SOLAR = {"FTS": "sol"}                  # MIBEL SPEL Solar: só há para Espanha
NOMES = {"pt": "de Portugal", "es": "de Espanha", "sol": "solares"}
COL_SESSOES = ("sessao", "contrato", *NOMES)
COL_OMIE = ("dia", "media", "horas")
DIAS_ATRAS = 45                         # dias em que uma sessão ou um preço em falta ainda se procura
HORA_DE_ESCREVER_SO_OMIE = 21
CONTRATOS_MINIMO = 12                   # de cada família num boletim: o normal são 25 a 35
VARIACAO_TOLERANCIA = 0.011             # €/MWh: os preços têm duas casas
VARIACAO_ERRADAS_MAX = 0.10             # parte dos contratos em que a conta da variação pode não bater
PRECO_LIMITES = (-100.0, 3000.0)
VARIACAO_NORMAL = 0.15                  # a mediana de |variação| ÷ preço: mais do que isto não é a coluna da variação
SALTO_MAX = 1.35                        # entre a última sessão boa e a véspera desta, quando falta uma pelo meio (mediana)

URL_BOLETIM = "https://www.omip.pt/sites/default/files/market_bulletins/boletim_{d:%Y%m%d}.zip"
URLS_ANTIGOS = ("https://www.omip.pt/sites/default/files/{d:%Y-%m}/boletim_{d:%d%m%Y}.pdf",
                "https://www.omip.pt/sites/default/files/boletim_{d:%d%m%Y}.pdf")
FIM_DOS_ANTIGOS = dt.date(2021, 9, 30)
URL_OMIE_ANO = "https://www.omie.es/en/file-download?parents%5B0%5D=marginalpdbcpt&filename=marginalpdbcpt_{a}.zip"
ANOS_DO_OMIE_EM_ZIP = range(2018, 2023)
URL_OMIE_DIA = "https://www.omie.es/en/file-download?parents%5B0%5D={n}&filename={n}_{d:%Y%m%d}.{v}"
# um dia republicado fica só com a versão 2 ou 3 (28/05/2023, 21/01/2023); o marginalpdbc tem as mesmas colunas
OMIE_VERSOES = (("marginalpdbcpt", 1), ("marginalpdbcpt", 2), ("marginalpdbcpt", 3), ("marginalpdbc", 1), ("marginalpdbc", 2))
ESPERA = 60

_CONTRATO = re.compile(r"(?:D [A-Z][a-z]\d{2}[A-Z][a-z]{2}-\d{2}|Wk\d{2}-\d{2}|M [A-Z][a-z]{2}-\d{2}|Q[1-4]-\d{2}|YR-\d{2})$")
_FICAM = re.compile(r"M |Q|YR")
_COLADO = re.compile(r"([FS][A-Z]B)((?:D|M|Wk\d\d.*|Q\d.*|YR.*))$")
_NUMERO = re.compile(r"-?\d{1,3}(?:\.\d{3})*(?:,\d+)?$|-?\d+(?:,\d+)?$")


# ---------------------------------------------------------------------------
# O boletim
# ---------------------------------------------------------------------------
def _num(texto: str) -> float | None:
    """«1.234,56» -> 1234.56; None se não for um número."""
    return float(texto.replace(".", "").replace(",", ".")) if _NUMERO.match(texto) else None


def _descolar(palavras: list[dict]) -> list[dict]:
    """Em alguns boletins (setembro de 2019, por exemplo) a família vem colada ao contrato: «SPBQ1-21» são duas palavras."""
    saida = []
    for p in palavras:
        m = _COLADO.match(p["text"])
        saida += [{**p, "text": m.group(1)}, {**p, "text": m.group(2), "x0": p["x0"] + 0.01}] if m else [p]
    return saida


def _linhas(palavras: list[dict]) -> list[list[dict]]:
    """As palavras da página, por linha (de cima para baixo) e da esquerda para a direita."""
    linhas: list[list[dict]] = []
    for p in sorted(_descolar(palavras), key=lambda w: (w["top"], w["x0"])):
        if linhas and abs(linhas[-1][0]["top"] - p["top"]) < 3:
            linhas[-1].append(p)
        else:
            linhas.append([p])
    return [sorted(l, key=lambda w: w["x0"]) for l in linhas]


def _meio(p: dict) -> float:
    return (p["x0"] + p["x1"]) / 2


def _decimal(texto: str) -> bool:
    return texto == "n.a." or ("," in texto and _num(texto) is not None)


def _colunas(linhas: list[list[dict]]) -> tuple[float, float] | None:
    """O meio das colunas do preço de fecho e da variação nas linhas de uma página: as duas últimas com casas decimais (à
    direita só há números inteiros). Numa linha com um buraco vale a posição das outras: é a mediana."""
    pares = [[_meio(p) for p in l if _decimal(p["text"])][-2:] for l in linhas]
    pares = [p for p in pares if len(p) == 2]
    return tuple(statistics.median(x) for x in zip(*pares)) if pares else None


def _valor(linha: list[dict], x: float, largura: float) -> float | None:
    """O número que está na coluna com o meio em x."""
    perto = [p for p in linha if _decimal(p["text"]) and abs(_meio(p) - x) < 0.42 * largura]
    return _num(min(perto, key=lambda p: abs(_meio(p) - x))["text"]) if perto else None


def _nome(linha: list[dict]) -> str:
    return linha[1]["text"] if linha[1]["text"] not in ("D", "M") else f"{linha[1]['text']} {linha[2]['text']}"


def ler_paginas(paginas, dia: dt.date, familias: dict = FAMILIAS) -> dict[str, dict[str, tuple[float, float | None]]]:
    """As palavras de cada página -> {'pt': {contrato: (preço, variação)}, 'es': {…}}. Erro se não se perceber."""
    saida: dict = {z: {} for z in familias.values()}
    vista, do_dia = False, False
    for palavras in paginas:
        linhas = []
        for l in _linhas(palavras):
            if l[0]["text"] in familias and len(l) > 3:
                # até 2021 a metade direita da linha era a dos swaps, com o nome do contrato outra vez
                fim = next((i for i, p in enumerate(l) if i and re.fullmatch(r"[FS][A-Z]B", p["text"])), len(l))
                linhas.append(l[:fim])
        do_dia = do_dia or any(p["text"] == f"{dia:%Y/%m/%d}" for p in palavras)
        colunas = _colunas(linhas)
        for l in linhas:
            nome, familia = _nome(l), familias[l[0]["text"]]
            if not _CONTRATO.match(nome):               # fins de semana (WE) e PPA: a aba não os usa
                if not nome.startswith(("WE", "PPA")):
                    raise Erro(f"boletim de {dia}: contrato desconhecido «{nome}»")
                continue
            # o cabeçalho de 03/07/2020 traz a data da véspera: vale também o contrato do dia seguinte
            do_dia = do_dia or nome == nome_do_dia(dia + dt.timedelta(days=1))
            preco = _valor(l, colunas[0], colunas[1] - colunas[0]) if colunas else None
            if preco is None:                           # listado mas sem preço de fecho
                continue
            if not PRECO_LIMITES[0] < preco < PRECO_LIMITES[1]:
                raise Erro(f"boletim de {dia}: {nome} a {preco} €/MWh")
            if nome in saida[familia] and saida[familia][nome][0] != preco:
                raise Erro(f"boletim de {dia}: {nome} aparece com dois preços")
            saida[familia][nome] = (preco, _valor(l, colunas[1], colunas[1] - colunas[0]))
        if vista and not linhas and all(saida.values()):
            break
        vista = vista or bool(linhas)
    if not do_dia:
        raise Erro(f"o boletim que veio não é o de {dia}")
    for z, c in saida.items():
        if len(c) < CONTRATOS_MINIMO:
            raise Erro(f"boletim de {dia}: só li {len(c)} contratos {NOMES[z]}")
    return saida


def nome_do_dia(dia: dt.date) -> str:
    """O nome do contrato diário: «D We30Dec-26»."""
    return (f"D {('Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa', 'Su')[dia.weekday()]}{dia.day:02d}"
            f"{('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')[dia.month - 1]}-{dia:%y}")


def ler_boletim(pdf: bytes, dia: dt.date, mostrar=print) -> dict:
    """{'pt': …, 'es': …, 'sol': …}; 'sol' vazio, com aviso, se a tabela dos solares não se ler."""
    import pdfplumber

    vistas: list = []
    with pdfplumber.open(io.BytesIO(pdf)) as p:
        por_ler = iter(p.pages[:12])

        def paginas():                                  # as já lidas não se leem outra vez
            yield from list(vistas)
            for pg in por_ler:
                vistas.append(_soltar(pg))
                yield vistas[-1]

        return ler_paginas(paginas(), dia) | com_solar(lambda: ler_paginas(paginas(), dia, SOLAR), mostrar)


def com_solar(tentar, mostrar=print) -> dict:
    """Os solares, ou nenhum: um erro deles não pode deixar de fora as cotações de carga base."""
    try:
        return tentar()
    except Erro as e:
        mostrar(f"::warning::{e}. Os preços solares desta sessão ficam de fora.")
        return {"sol": {}}


def _soltar(pagina) -> list[dict]:
    palavras = pagina.extract_words(x_tolerance=1.5)
    pagina.close()                                      # senão fica tudo em memória até ao fim
    return palavras


def conferir_variacao(lido: dict, anterior: dict) -> tuple[int, list[str]]:
    """Quantos contratos se puderam conferir com a sessão anterior, e os que não batem: preço − preço anterior = variação.
    `anterior`: {'pt': {contrato: preço}, 'es': {…}}."""
    contados, erradas = 0, []
    for z, contratos in lido.items():
        for c, (preco, muda) in contratos.items():
            antes = anterior.get(z, {}).get(c)
            if antes is None or muda is None:
                continue
            contados += 1
            if abs(preco - antes - muda) > VARIACAO_TOLERANCIA:
                erradas.append(f"{z.upper()} {c}")
    return contados, erradas


# ---------------------------------------------------------------------------
# Descargas
# ---------------------------------------------------------------------------
def _pedir(url: str) -> bytes | None:
    """O ficheiro; None se ainda não existir."""
    pedido = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for n in range(3):
        try:
            with urllib.request.urlopen(pedido, timeout=ESPERA) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            erro = f"o servidor respondeu {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            erro = f"sem ligação ({type(e).__name__})"
        time.sleep(3 * (n + 1))
    raise Erro(f"{url.split('/')[2]}: {erro}")


def boletim(dia: dt.date, pedir=_pedir) -> bytes | None:
    """O PDF com os preços da sessão; None se nesse dia não houve sessão ou o boletim ainda não saiu."""
    dados = pedir(URL_BOLETIM.format(d=dia))
    if dados is None and dia <= FIM_DOS_ANTIGOS:
        for url in URLS_ANTIGOS:
            dados = dados or pedir(url.format(d=dia))
    if dados is None:
        return None
    if dados[:4] == b"%PDF":
        return dados
    try:
        with zipfile.ZipFile(io.BytesIO(dados)) as z:
            nomes = [n for n in z.namelist() if n.lower().endswith("parte1.pdf")]
            return z.read(nomes[0]) if nomes else None
    except zipfile.BadZipFile:
        raise Erro(f"o boletim de {dia} não é um zip nem um PDF") from None


def horas_do_dia(dia: dt.date) -> int:
    return TP.periodos_do_dia(dia) // 4


def media_do_dia(texto: str, dia: dt.date) -> float | None:
    """O marginalpdbcpt do OMIE (ano;mês;dia;período;Portugal;Espanha) -> a média do dia em Portugal, à hora ou ao quarto de
    hora; None se não for o dia todo."""
    precos = {}
    for l in texto.splitlines():
        x = [v.strip() for v in l.split(";")]
        if len(x) >= 6 and x[0].isdigit():
            if (int(x[0]), int(x[1]), int(x[2])) != (dia.year, dia.month, dia.day):
                return None
            precos[int(x[3])] = float(x[4])
    horas = horas_do_dia(dia)
    return sum(precos.values()) / len(precos) if set(precos) in (set(range(1, horas + 1)), set(range(1, 4 * horas + 1))) else None


def medias_omie(dias, mostrar=print, pedir=_pedir) -> dict[dt.date, tuple[float, int]]:
    """{dia: (média em Portugal, horas)}; um dia por publicar fica de fora."""
    saida = {}
    for d in dias:
        media, ilegivel = None, False
        for n, v in OMIE_VERSOES:
            dados = pedir(URL_OMIE_DIA.format(n=n, d=d, v=v))
            if dados and not dados.lstrip().startswith(b"<"):    # um ficheiro que não existe vem como uma página
                media = media_do_dia(dados.decode("latin-1"), d)
                ilegivel = media is None
                break
        if media is None:                               # o outro ficheiro do OMIE sai umas horas mais cedo
            with contextlib.suppress(Erro):
                p = TP.precos_omie([d], mostrar).get(d) if pedir is _pedir else None
                media = sum(p.values()) / len(p) if p else None
        if media is not None:
            saida[d] = (media, horas_do_dia(d))
        elif ilegivel:
            mostrar(f"::warning::o ficheiro de preços do OMIE de {d} não se lê: mudou de formato?")
        time.sleep(0.1)
    return saida


# ---------------------------------------------------------------------------
# O conjunto: {sessão: {'pt': {contrato: preço}, 'es': {…}, 'sol': {…}}} e {dia: (média, horas)}
# ---------------------------------------------------------------------------
def _ordem(contrato: str) -> tuple:
    return "MQY".index(contrato[0]), contrato


def para_textos(sessoes: dict, omie: dict, agora: str) -> dict[str, dict[str, str]]:
    """-> {nome do cifrado: {ficheiro: texto}}: um por ano de sessões, e a base."""
    anos = collections.defaultdict(list)
    for dia in sorted(sessoes):
        s = sessoes[dia]
        for c in sorted({c for z in NOMES for c in s.get(z, {})}, key=_ordem):
            anos[dia.year].append((dia.isoformat(), c, *(s.get(z, {}).get(c) for z in NOMES)))
    saida = {str(a): {f"sessoes_{a}.csv": TP._csv(COL_SESSOES, linhas)} for a, linhas in anos.items()}
    meta = {"gerado": agora, "sessao": max(sessoes).isoformat(), "desde": min(sessoes).isoformat(), "sessoes": len(sessoes),
            "omie_ate": max(omie).isoformat() if omie else ""}
    saida["base"] = {"omie.csv": TP._csv(COL_OMIE, [(d.isoformat(), round(m, 4), h) for d, (m, h) in sorted(omie.items())]),
                     "meta.json": json.dumps(meta, ensure_ascii=False, indent=1)}
    return saida


def de_textos(textos: dict[str, str]) -> tuple[dict, dict]:
    sessoes: dict = {}
    for nome, texto in textos.items():
        if nome.startswith("sessoes_"):
            for l in csv.DictReader(io.StringIO(texto)):
                s = sessoes.setdefault(dt.date.fromisoformat(l["sessao"]), {z: {} for z in NOMES})
                for z in NOMES:
                    if l.get(z):
                        s[z][l["contrato"]] = float(l[z])
    omie = {dt.date.fromisoformat(l["dia"]): (float(l["media"]), int(l["horas"]))
            for l in csv.DictReader(io.StringIO(textos.get("omie.csv", "")))}
    return sessoes, omie


def ler_cifrado(chave: bytes, raiz: Path = RAIZ) -> dict[str, str]:
    textos: dict[str, str] = {}
    for caminho in sorted((raiz / "pub").glob("*.bin")):
        textos.update(TP._abrir(caminho.read_bytes(), chave))
    return textos


def _sem_hora(ficheiros: dict[str, str]) -> dict:
    """Para comparar: a hora da corrida, sozinha, não faz um commit."""
    meta = json.loads(ficheiros.get("meta.json") or "{}")
    return {**ficheiros, "meta.json": {k: v for k, v in meta.items() if k != "gerado"}}


def escrever(partes: dict, chave: bytes, sal: bytes, raiz: Path = RAIZ) -> list[str]:
    """Escreve omip/pub/*.bin, só os que mudaram (cifrar outra vez o mesmo dava outros bytes)."""
    from cryptography.fernet import InvalidToken

    pasta = raiz / "pub"
    pasta.mkdir(parents=True, exist_ok=True)
    escritos = []
    for nome in sorted(partes):
        caminho = pasta / f"{nome}.bin"
        with contextlib.suppress(FileNotFoundError, InvalidToken, zipfile.BadZipFile):
            dados = caminho.read_bytes()
            if dados[len(TP.MARCA):len(TP.MARCA) + 16] == sal and _sem_hora(TP._abrir(dados, chave)) == _sem_hora(partes[nome]):
                continue
        tmp = caminho.with_suffix(".tmp")
        tmp.write_bytes(TP._fechar(partes[nome], chave, sal))
        os.replace(tmp, caminho)
        escritos.append(caminho.name)
    return escritos


def escrever_claro(partes: dict, raiz: Path = RAIZ) -> None:
    pasta = raiz / "dados"
    pasta.mkdir(parents=True, exist_ok=True)
    for ficheiros in partes.values():
        for nome, texto in ficheiros.items():
            (pasta / nome).write_text(texto, encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# A corrida
# ---------------------------------------------------------------------------
def _longos(lido: dict, z: str) -> list[tuple[str, float, float]]:
    """Os meses, trimestres e anos de uma zona com variação: (contrato, preço, variação)."""
    return [(c, p, v) for c, (p, v) in lido[z].items() if v is not None and _FICAM.match(c)]


def repetido(lido: dict, anterior: dict) -> bool:
    """O OMIP já publicou boletins com os preços da véspera (13/03/2019, 06/07/2021): iguais aos anteriores, com variações que
    dizem que mudaram. Basta uma das zonas."""
    for z in lido:
        mexeram = [(p, anterior[z][c]) for c, p, v in _longos(lido, z) if c in anterior.get(z, {}) and abs(v) > VARIACAO_TOLERANCIA]
        if len(mexeram) >= 5 and sum(abs(p - a) <= VARIACAO_TOLERANCIA for p, a in mexeram) > len(mexeram) / 2:
            return True
    return False


def salto(lido: dict, anterior: dict) -> float:
    """Quantas vezes o preço da véspera (preço − variação) é maior ou menor do que o da última sessão que há: a mediana."""
    vezes = []
    for z in lido:
        for c, p, v in _longos(lido, z):
            a = anterior.get(z, {}).get(c)
            if a and a > 0:
                vezes.append(max((p - v) / a, a / (p - v)) if p - v > 0 else math.inf)
    return statistics.median(vezes) if vezes else 1.0


def juntar_sessao(sessoes: dict, dia: dt.date, lido: dict, mostrar=print) -> None:
    """Confere a sessão com a anterior e junta-a: Erro se a carga base não bater; os solares, se não baterem, ficam de fora."""
    base = {z: lido[z] for z in FAMILIAS.values()}
    _conferir(sessoes, dia, base, mostrar)

    def solar() -> dict:
        _conferir(sessoes, dia, {"sol": lido["sol"]}, mostrar)
        return {"sol": lido["sol"]}
    sessoes[dia] = {z: {c: p for c, (p, _) in v.items() if _FICAM.match(c)}
                    for z, v in (base | (com_solar(solar, mostrar) if lido.get("sol") else {"sol": {}})).items()}


def _conferir(sessoes: dict, dia: dt.date, lido: dict, mostrar=print) -> None:
    """Erro se as variações não baterem: é a coluna errada, ou um boletim estragado. Quando falta uma sessão pelo meio (o OMIP
    não publicou alguns boletins, e outros vieram repetidos) a conta não se pode fazer: vale a coerência com a última que há."""
    antes = [d for d in sessoes if d < dia and any(sessoes[d].get(z) for z in lido)]
    contados, erradas = conferir_variacao(lido, sessoes[max(antes)]) if antes else (0, [])
    if contados >= CONTRATOS_MINIMO / 2 and len(erradas) <= VARIACAO_ERRADAS_MAX * contados:
        if erradas:
            mostrar(f"  {dia}: variação diferente em {', '.join(erradas)}")
        return                                          # as contas batem com a véspera: as colunas são as certas
    parte = [abs(v) / p for z in lido for _, p, v in _longos(lido, z) if p > 0]
    if parte and statistics.median(parte) > VARIACAO_NORMAL:
        raise Erro(f"boletim de {dia}: as variações são grandes de mais para os preços. A coluna está errada: o formato mudou?")
    if len(erradas) > VARIACAO_ERRADAS_MAX * contados:
        ultima = max(antes)
        if repetido(lido, sessoes[ultima]):
            raise Erro(f"boletim de {dia}: traz outra vez os preços de {ultima}")
        falta = [d for d in TP.dias_entre(ultima, dia)[1:-1] if d.weekday() < 5]
        vezes = salto(lido, sessoes[ultima])
        if not falta or vezes > SALTO_MAX:
            raise Erro(f"boletim de {dia}: em {len(erradas)} de {contados} contratos a variação não é a diferença para a sessão de "
                       f"{ultima} (por exemplo {', '.join(erradas[:3])}). O formato mudou, ou um dos boletins está errado.")
        mostrar(f"  {dia}: falta a sessão anterior (a última é a de {ultima}); os preços são coerentes com ela ({vezes:.2f}×)")
    elif erradas:
        mostrar(f"  {dia}: variação diferente em {', '.join(erradas)}")


def em_falta(tenho, hoje: dt.date, amanha: bool = False) -> list[dt.date]:
    """Os dias dos últimos DIAS_ATRAS (com amanhã, para o OMIE) que não estão em `tenho`."""
    fim = hoje + dt.timedelta(days=1 if amanha else 0)
    return [d for d in TP.dias_entre(hoje - dt.timedelta(days=DIAS_ATRAS), fim) if d not in tenho]


def atualizar(sessoes: dict, omie: dict, agora: dt.datetime, mostrar=print, pedir=_pedir, ler=None) -> tuple[bool, str]:
    """Junta o que faltar. -> (se é para escrever já, o erro por resolver). Um boletim que não se leia, ou que não bata com o
    anterior, fica de fora e volta a tentar-se nas corridas seguintes; só é erro enquanto não houver uma sessão boa depois."""
    hoje, novas, erro = agora.date(), [], ""
    for d in em_falta(sessoes, hoje):
        if d.weekday() >= 5:
            continue
        pdf = boletim(d, pedir)
        if pdf is None:
            continue
        try:
            juntar_sessao(sessoes, d, (ler or ler_boletim)(pdf, d), mostrar)
        except Exception as e:                          # um PDF que nem abre dá erros do próprio leitor
            erro = str(e) if isinstance(e, Erro) else f"boletim de {d}: {type(e).__name__}: {e}"
            mostrar(f"  fica de fora: {erro}")
            continue
        novas.append(d)
        erro = ""
    precos = medias_omie(em_falta(omie, hoje, amanha=True), mostrar, pedir)
    omie.update(precos)
    mostrar(f"OMIP: {len(novas)} sessão(ões) nova(s)" + (f", até {max(novas)}" if novas else f"; a última é a de {max(sessoes)}")
            + f". OMIE: {len(precos)} dia(s) novo(s).")
    if not erro and not novas and hoje not in sessoes and hoje.weekday() < 5:
        mostrar("O boletim de hoje ainda não saiu: a próxima corrida volta a tentar.")
    return bool(novas) or hoje.weekday() >= 5 or agora.hour >= HORA_DE_ESCREVER_SO_OMIE, erro


# ---------------------------------------------------------------------------
# O histórico, uma vez, neste computador
# ---------------------------------------------------------------------------
def _ler_guardado(args) -> tuple[dt.date, dict | None, str]:
    dia, caminho = args
    try:
        pdf = Path(caminho).read_bytes() if caminho else boletim(dia)
        return dia, (ler_boletim(pdf, dia) if pdf else None), ""
    except Exception as e:                              # um boletim estragado não pára os outros: vai para o relatório
        return dia, None, f"{type(e).__name__}: {e}"


def historico(pasta: Path, hoje: dt.date, processos: int = 4, mostrar=print) -> tuple[dict, dict]:
    """Todas as sessões desde 2018: dos boletins já guardados em `pasta` (e nas subpastas) e, os que faltarem, do site."""
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

    guardados = {}
    for p in pasta.rglob("boletim_*parte1.pdf"):
        with contextlib.suppress(ValueError):
            guardados[dt.datetime.strptime(p.name[8:16], "%Y%m%d").date()] = str(p)
    dias = [d for d in TP.dias_entre(PRIMEIRA, hoje) if d.weekday() < 5]
    trabalho = [(d, guardados.get(d)) for d in dias]
    lidos, falhas = {}, []
    with ProcessPoolExecutor(processos) as ex:          # os guardados lêem-se em paralelo; o site, um de cada vez
        for dia, lido, erro in ex.map(_ler_guardado, [t for t in trabalho if t[1]], chunksize=8):
            lidos[dia] = lido
            if erro:
                falhas.append((dia, erro))
    mostrar(f"  guardados: {len(lidos)} boletins, {len(falhas)} com erro")
    do_site = [t for t in trabalho if not t[1]] + [(d, None) for d, _ in falhas]
    falhas = []
    with ProcessPoolExecutor(2) as ex:
        for dia, lido, erro in ex.map(_ler_guardado, do_site, chunksize=2):
            lidos[dia] = lido
            if erro:
                falhas.append((dia, erro))
    sessoes: dict = {}
    for dia in sorted(d for d, l in lidos.items() if l):
        try:
            juntar_sessao(sessoes, dia, lidos[dia], mostrar)
        except Erro as e:
            falhas.append((dia, str(e)))
    mostrar(f"  sessões: {len(sessoes)}; sem boletim: {sum(1 for l in lidos.values() if l is None)}")
    for dia, erro in sorted(falhas):
        mostrar(f"  ERRO {dia}: {erro}")

    omie: dict = {}
    for ano in ANOS_DO_OMIE_EM_ZIP:
        with zipfile.ZipFile(io.BytesIO(_pedir(URL_OMIE_ANO.format(a=ano)) or b"")) as z:
            for nome in z.namelist():
                m = re.match(r"marginalpdbcpt_(\d{8})\.", nome)
                if m:
                    d = dt.datetime.strptime(m.group(1), "%Y%m%d").date()
                    media = media_do_dia(z.read(nome).decode("latin-1"), d)
                    if media is not None:
                        omie[d] = (media, horas_do_dia(d))
    resto = [d for d in TP.dias_entre(PRIMEIRA.replace(day=1), hoje + dt.timedelta(days=1)) if d not in omie]
    with ThreadPoolExecutor(4) as ex:
        for x in ex.map(lambda d: medias_omie([d], mostrar), resto):
            omie.update(x)
    mostrar(f"  OMIE: {len(omie)} dias, de {min(omie)} a {max(omie)}")
    return sessoes, omie


# ---------------------------------------------------------------------------
# Linha de comando
# ---------------------------------------------------------------------------
def principal(argv=None) -> int:
    ap = argparse.ArgumentParser(description="As cotações do OMIP e a média do OMIE para a aba «OMIP» do dashboard.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--atualizar", action="store_true", help=f"junta o que falta a omip/pub (palavra-passe em {TP.SEGREDO})")
    g.add_argument("--sondar", action="store_true", help="lê o último boletim, sem escrever nada")
    g.add_argument("--historico", metavar="PASTA", type=Path, help="refaz omip/dados desde 2018, com os boletins guardados em PASTA")
    g.add_argument("--cifrar", action="store_true", help=f"cifra omip/dados em omip/pub (palavra-passe em {TP.SEGREDO})")
    a = ap.parse_args(argv)
    agora = TP._agora()
    try:
        if a.sondar:
            for d in reversed(TP.dias_entre(agora.date() - dt.timedelta(days=10), agora.date())):
                pdf = boletim(d) if d.weekday() < 5 else None
                if pdf:
                    lido = ler_boletim(pdf, d)
                    print(f"Boletim de {d}: contratos " + ", ".join(f"{len(lido[z])} {nome}" for z, nome in NOMES.items()) + ".")
                    return 0
            raise Erro("nenhum boletim nos últimos dez dias")
        if a.historico:
            escrever_claro(para_textos(*historico(a.historico, agora.date()), agora.isoformat(" ", "minutes")))
        else:
            palavra = os.environ.pop(TP.SEGREDO, "")
            if not palavra:
                raise Erro(f"falta a palavra-passe do dashboard na variável de ambiente {TP.SEGREDO}")
            chave, sal = TP.conferir_palavra(palavra)
            if a.cifrar:
                textos = {p.name: p.read_text(encoding="utf-8") for p in (RAIZ / "dados").glob("*")}
                escritos = escrever(para_textos(*de_textos(textos), json.loads(textos["meta.json"])["gerado"]), chave, sal)
                print(f"Cifrado: {len(escritos)} ficheiro(s).")
                return 0
            sessoes, omie = de_textos(ler_cifrado(chave))
            if not sessoes:
                raise Erro("omip/pub está vazio: o histórico faz-se uma vez, com --historico")
            ja, erro = atualizar(sessoes, omie, agora)
            if ja:
                escritos = escrever(para_textos(sessoes, omie, agora.isoformat(" ", "minutes")), chave, sal)
                print(f"Cifrado: {len(escritos)} ficheiro(s) novo(s) ou alterado(s).")
            if erro:
                raise Erro(erro)
        return 0
    except Erro as e:
        print(f"::error::{e}")
        return 1


if __name__ == "__main__":
    sys.exit(principal())
