"""
trading_publico.py — os dias mais recentes do Dashboard Trading, dos dados públicos da REN
==========================================================================================
Corre todos os dias às 10:00 num servidor da empresa sempre ligado (scripts/servidor_publico), sem o computador do
escritório nem a base de dados da empresa. Não pode ser o GitHub Actions: a página da REN (mercado.ren.pt) não aceita
ligações de lá (ensaiado a 22/12/2026 em Linux e Windows; o OMIE e os outros sites da REN respondem).

  1. descarrega da página pública da REN (mercado.ren.pt) os desvios, os preços de desvio e os encargos de
     cada agente, e do OMIE os preços do diário, desde o dia 1 do mês anterior;
  2. calcula a liquidação da nossa unidade por quarto de hora e o custo dos desvios de cada agente por dia;
  3. escreve-os cifrados em trading/publico/<AAAA-MM>.bin, com a palavra-passe do dashboard.

O dashboard (`juntar`, chamado pelo trading_dados.ler_cifrado) usa-os só para o que falta no que o computador
da empresa publica (trading/pub): um documento da liquidação vale sempre mais. São pastas diferentes de
propósito: as duas tarefas nunca escrevem no mesmo ficheiro.

As contas são as do `desvios_mercado.py` e do `ler_publico` do projeto «Compra OMIE», escritas outra vez aqui
porque o servidor não tem esse projeto: quem mudar umas muda as outras. A 22/12/2026 deram o mesmo nos 672 quartos
de hora de 13 a 19/12.

O repositório é público: aqui nunca se imprime um consumo, uma compra nem um custo, e a palavra-passe só vem da
variável de ambiente TRADING_PALAVRA_PASSE, nunca de um argumento.

Uso:
  python scripts/trading_publico.py --gerar      # descarrega, calcula e escreve trading/publico (precisa da palavra-passe)
  python scripts/trading_publico.py --sondar     # descarrega e calcula, sem escrever nada
  python scripts/trading_publico.py --conferir   # código 1 se o último dia estiver atrasado
  python scripts/trading_publico.py --conferir-palavra   # a palavra-passe abre o que está publicado?
"""
from __future__ import annotations

import argparse
import base64
import calendar
import collections
import contextlib
import csv
import datetime as dt
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

RAIZ = Path(__file__).resolve().parent.parent / "trading"
SEGREDO = "TRADING_PALAVRA_PASSE"
MARCA = b"NETRD1"                       # o formato de trading/pub (trading_dados.py)
PBKDF2 = 600_000
UNIDADE = "NOVAE"
ESTADO = "E"                            # estimado: dos dados públicos; os documentos da REN são «P» ou «D»
PASSO = 0.025                           # MWh por quarto de hora: compra-se em múltiplos de 0,1 MW
ACERTO_MAX = 0.003                      # MWh: mediana do acerto num dia; acima disto não são esses múltiplos
ATRASO_MAX = 6                          # dias: o normal são três ou quatro
AVISO = "vêm dos dados públicos da REN"

COL_PERIODOS = ("dia", "periodo", "pos", "qv", "p_omie", "p_exc", "p_def", "enc")
COL_MERCADO = ("dia", "periodo", "p_omie")
COL_AGENTES = ("dia", "unidade", "eur_mwh", "consumo", "desvios", "encargos")
_POR_MES = ("periodos.csv", "mercado.csv", "agentes_dia.csv")

URL_REN = "https://mercado.ren.pt/PT/Electr/InfoMercado/"
FONTES = {                              # fonte -> (página, nome da exportação)
    "desvios": ("InfSistema/Desvios/Paginas/Desvio-BRP.aspx", "DesvioBRP"),
    "precos": ("InfSistema/Desvios/Paginas/Desvio-Preco.aspx", "DesvioPreco"),
    "erc": ("InfSistema/ERC/Paginas/ERC-BRP.aspx", "ERCBRP"),
    "erc_isp": ("InfSistema/ERC/Paginas/ERC-ISP.aspx", "ERCPeriodo"),
}
COLUNAS = {
    "desvios": ("Dia Mercado", "Período Mercado", "Unidade Liquidação", "Energia Desvio [MWh]"),
    "precos": ("Dia Mercado", "Período Mercado", "Preço Desvio - Excesso [€/MWh]", "Preço Desvio - Defeito [€/MWh]"),
    "erc": ("Dia Mercado", "Período Mercado", "Unidade Liquidação", "ERC -  Valor [€]"),
    "erc_isp": ("Dia Mercado", "Período Mercado", "ERC Total - Valor [€]"),
}
SUFIXO_VALOR, SUFIXO_UNITARIO = " - Valor [€]", " - Custo Unitário [€/MWh]"
ERC_TOLERANCIA = 0.01                   # € por período, soma dos agentes contra o total
UNITARIO_MINIMO = 0.5                   # €/MWh
ERC_MINIMO = 1.0                        # € por período: abaixo disto a quota de cada agente é a do dia

URL_OMIE_RAPIDO = ("https://www.omie.es/sites/default/files/dados/AGNO_{a}/MES_{m:02d}/TXT/"
                   "INT_PBC_EV_H_1_{d:02d}_{m:02d}_{a}_{d:02d}_{m:02d}_{a}.TXT")
URL_OMIE = ("https://www.omie.es/en/file-download?parents%5B0%5D=marginalpdbcpt"
            "&filename=marginalpdbcpt_{a}{m:02d}{d:02d}.1")
ESPERA = 60                             # s por passo
TENTATIVAS = 3
BLOCO = 10                              # dias por exportação: desde 22/12/2026 a REN não responde a um mês inteiro


class Erro(Exception):
    """Alguma coisa não está como se esperava; a mensagem nunca leva valores da empresa."""


# ---------------------------------------------------------------------------
# Calendário (o dia e os períodos são os do OMIE, em hora de Espanha)
# ---------------------------------------------------------------------------
def _ultimo_domingo(ano: int, mes: int) -> dt.date:
    d = dt.date(ano, mes, calendar.monthrange(ano, mes)[1])
    return d - dt.timedelta(days=(d.weekday() + 1) % 7)


def periodos_do_dia(dia: dt.date) -> int:
    return {_ultimo_domingo(dia.year, 3): 92, _ultimo_domingo(dia.year, 10): 100}.get(dia, 96)


def dias_entre(de: dt.date, ate: dt.date) -> list[dt.date]:
    return [de + dt.timedelta(days=i) for i in range((ate - de).days + 1)]


# ---------------------------------------------------------------------------
# As exportações da REN
# ---------------------------------------------------------------------------
def _numero(v, onde: str):
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    raise Erro(f"{onde}: um valor que não é número")


def ler_exportacao(caminho, fonte: str) -> dict:
    """Um xlsx da REN -> {dia: {período: …}}, pelo nome do cabeçalho.
    desvios e erc: {unidade: valor}; precos: (excesso, defeito); erc_isp: (total, [(valor, custo unitário)])."""
    import openpyxl

    wb = openpyxl.load_workbook(caminho, read_only=True)
    try:
        linhas = wb.worksheets[0].iter_rows(values_only=True)
        cab = ["" if x is None else str(x).strip() for x in next(linhas, ())]
        faltam = [c for c in COLUNAS[fonte] if c not in cab]
        if faltam:
            raise Erro(f"a exportação {fonte} da REN não tem as colunas {faltam}: o site mudou?")
        i = [cab.index(c) for c in COLUNAS[fonte]]
        pares = [(k, cab.index(c[:-len(SUFIXO_VALOR)] + SUFIXO_UNITARIO)) for k, c in enumerate(cab)
                 if c.endswith(SUFIXO_VALOR) and c[:-len(SUFIXO_VALOR)] + SUFIXO_UNITARIO in cab]
        if fonte == "erc_isp" and not pares:
            raise Erro("a exportação dos encargos por período não tem custos unitários: o site mudou?")
        saida: dict = collections.defaultdict(dict)
        for l in linhas:
            if not any(v not in (None, "") for v in l):
                continue
            try:
                dia, p = dt.date.fromisoformat(str(l[i[0]]).strip()[:10]), int(float(str(l[i[1]]).strip()))
            except ValueError:
                raise Erro(f"a exportação {fonte} da REN tem um dia ou um período que não se lê") from None
            if fonte in ("desvios", "erc"):
                tabela = saida[dia].setdefault(p, {})
                u = str(l[i[2]] or "").strip()
                tabela[u] = tabela.get(u, 0.0) + (_numero(l[i[3]], fonte) or 0.0)
            elif fonte == "precos":
                saida[dia][p] = (_numero(l[i[2]], fonte), _numero(l[i[3]], fonte))
            else:
                saida[dia][p] = (_numero(l[i[2]], fonte),
                                 [(_numero(l[a], fonte), _numero(l[b], fonte)) for a, b in pares])
        return dict(saida)
    finally:
        wb.close()


def conferir_exportacao(dados: dict, fonte: str, de: dt.date, ate: dt.date) -> None:
    for dia in dias_entre(de, ate):
        if set(dados.get(dia, {})) != set(range(1, periodos_do_dia(dia) + 1)):
            raise Erro(f"a exportação {fonte} da REN não traz os {periodos_do_dia(dia)} períodos de {dia}")


class Ren:
    """O Chrome a conduzir as páginas da REN, como se faria à mão: são elas que fazem as exportações."""
    DE, ATE, ABRIR = "#from-date-picker-dialog", "#to-date-picker-dialog", "div.exportBtn"
    EXPORTAR = 'i.exportIcon[aria-label="Exportar"]'
    COOKIES = "#CybotCookiebotDialogBodyButtonDecline"

    def __enter__(self):
        from playwright.sync_api import sync_playwright

        self.paginas, self.ultimos = {}, {}
        self._pw = sync_playwright().start()
        try:
            self.browser = self._pw.chromium.launch(channel=os.environ.get("TRADING_BROWSER") or "chrome")
            self.ctx = self.browser.new_context(accept_downloads=True, locale="pt-PT", timezone_id="Europe/Lisbon",
                                                viewport={"width": 1440, "height": 900})
            self.ctx.set_default_timeout(ESPERA * 1000)
        except BaseException:
            self._pw.stop()
            raise
        return self

    def __exit__(self, *erro):
        try:
            self.browser.close()
        finally:
            self._pw.stop()

    def _cookies(self, pag, espera=0):
        """Recusa os cookies não essenciais."""
        from playwright.sync_api import TimeoutError as Esgotado

        botao = pag.locator(self.COOKIES)
        try:
            if espera and not any(c["name"] == "CookieConsent" for c in self.ctx.cookies()):
                botao.wait_for(state="visible", timeout=espera * 1000)
            if botao.is_visible():
                botao.click()
        except Esgotado:
            pass

    def abrir(self, fonte: str, de_novo=False) -> dt.date:
        """Abre a página da fonte -> o último dia que a REN lá tem publicado."""
        if fonte in self.paginas:
            if not de_novo:
                return self.ultimos[fonte]
            self.paginas.pop(fonte).close()
        pag = self.ctx.new_page()
        with pag.expect_response(lambda r: "mercadoservices" in r.url and "Latest" in r.url) as resposta:
            pag.goto(URL_REN + FONTES[fonte][0], wait_until="domcontentloaded")
        x = json.loads(resposta.value.text())
        x = json.loads(x) if isinstance(x, str) else x
        self.ultimos[fonte] = dt.date.fromisoformat(x["latestDate"][:10])
        pag.locator("#date-picker-dialog").wait_for()
        self._cookies(pag, espera=10)
        self.paginas[fonte] = pag
        return self.ultimos[fonte]

    def _data(self, pag, seletor: str, dia: dt.date):
        campo = pag.locator(seletor)
        campo.click()
        campo.press("Control+a")
        campo.press_sequentially(dia.isoformat(), delay=20)
        if campo.input_value() != dia.isoformat():
            raise Erro("a página da REN não aceitou a data pedida")

    def exportar(self, fonte: str, de: dt.date, ate: dt.date, destino: str) -> dict:
        pag = self.paginas[fonte]
        self._cookies(pag)
        if not pag.locator(self.DE).is_visible():
            pag.locator(self.ABRIR).filter(visible=True).first.click()
        self._data(pag, self.DE, de)
        self._data(pag, self.ATE, ate)
        botao = pag.locator(self.EXPORTAR).filter(visible=True).last
        botao.wait_for(state="visible")
        with pag.expect_request(lambda r: r.method == "GET" and "/api/Exports/GetExports?" in r.url) as pedido, \
                pag.expect_download() as download:
            botao.click()
        q = parse_qs(urlsplit(pedido.value.url).query, keep_blank_values=True)
        if any(q.get(k) != [v] for k, v in (("nome", FONTES[fonte][1]), ("dia1", de.isoformat()),
                                            ("dia2", ate.isoformat()))):
            raise Erro(f"a página da REN pediu outra exportação que não a {fonte}")
        if download.value.failure():
            raise Erro(f"a exportação {fonte} da REN falhou")
        download.value.save_as(destino)
        dados = ler_exportacao(destino, fonte)
        conferir_exportacao(dados, fonte, de, ate)
        return dados


def blocos(de: dt.date, ate: dt.date) -> list[tuple[dt.date, dt.date]]:
    dias = dias_entre(de, ate)
    return [(b[0], b[-1]) for b in (dias[i:i + BLOCO] for i in range(0, len(dias), BLOCO))]


def _tentar(o_que: str, passo, mostrar=print):
    for n in range(1, TENTATIVAS + 1):
        try:
            return passo(n)
        except Exception as e:                   # a página da REN às vezes não responde: recarrega-se e repete-se
            razao = (str(e).splitlines() or [type(e).__name__])[0]
            mostrar(f"  {o_que}: a tentativa {n} falhou ({razao})")
            if n == TENTATIVAS:
                raise Erro(f"{o_que}: {razao}") from e
            time.sleep(5 * n)


def descarregar_ren(hoje: dt.date, mostrar=print) -> tuple[dict, dt.date]:
    """As quatro fontes desde o dia 1 do mês anterior até ao último dia publicado -> ({fonte: {dia: …}}, último)."""
    lidos: dict = {f: {} for f in FONTES}
    with tempfile.TemporaryDirectory() as pasta, Ren() as ren:
        ultimo = min(_tentar(f"abrir {f}", lambda n, f=f: ren.abrir(f, de_novo=n > 1), mostrar) for f in FONTES)
        mostrar(f"A REN tem publicado até {ultimo}.")
        inicio = (hoje.replace(day=1) - dt.timedelta(days=1)).replace(day=1)
        for de, ate in blocos(min(inicio, ultimo), ultimo):
            for f in FONTES:
                def passo(n, f=f):
                    ren.abrir(f, de_novo=n > 1)
                    return ren.exportar(f, de, ate, os.path.join(pasta, f"{f}.xlsx"))
                t0 = time.monotonic()
                lidos[f].update(_tentar(f"{f} de {de} a {ate}", passo, mostrar))
                mostrar(f"  {de} a {ate} {f}: {time.monotonic() - t0:.0f} s")
    return lidos, ultimo


# ---------------------------------------------------------------------------
# OMIE
# ---------------------------------------------------------------------------
def _pedir(url: str) -> str | None:
    pedido = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(pedido, timeout=ESPERA) as r:
            dados = r.read()
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return None                          # ainda não está publicado
        raise Erro(f"o OMIE respondeu {e.code}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise Erro(f"não consegui falar com o OMIE ({type(e).__name__})") from None
    try:                                         # em UTF-8 desde o ficheiro de 13/12/2026; antes, latin-1
        return dados.decode("utf-8-sig")
    except UnicodeDecodeError:
        return dados.decode("latin-1")


def ler_omie_rapido(texto: str, dia: dt.date) -> dict | None:
    """O ficheiro da página de resultados -> {período: €/MWh de Portugal}; None se não se conseguir ler."""
    linhas = [l for l in texto.splitlines() if l.strip()]
    if not linhas or dia.strftime("%d/%m/%Y") not in linhas[0]:
        return None
    for l in linhas:
        partes = l.split(";")
        nome = unicodedata.normalize("NFKD", partes[0]).encode("ascii", "ignore").decode().lower()
        if "precio marginal" in nome and "sistema portugues" in nome:
            try:
                valores = [float(x.strip().replace(".", "").replace(",", ".")) for x in partes[1:] if x.strip()]
            except ValueError:
                return None
            n = periodos_do_dia(dia)
            return dict(enumerate(valores[:n], 1)) if len(valores) >= n else None
    return None


def ler_omie(texto: str, dia: dt.date) -> dict | None:
    """O marginalpdbcpt (ano;mês;dia;período;Portugal;Espanha) -> {período: €/MWh de Portugal}."""
    precos = {}
    for l in texto.splitlines():
        x = [v.strip() for v in l.split(";")]
        if len(x) < 6 or not x[0].isdigit():
            continue
        if (int(x[0]), int(x[1]), int(x[2])) != (dia.year, dia.month, dia.day):
            return None
        precos[int(x[3])] = float(x[4])
    return precos if set(precos) == set(range(1, periodos_do_dia(dia) + 1)) else None


def precos_omie(dias, mostrar=print, pedir=_pedir) -> dict:
    """{dia: {período: €/MWh}}; um dia que o OMIE ainda não tenha fica de fora, e um que não se leia di-lo."""
    saida = {}
    for d in dias:
        veio = False
        for url, ler in ((URL_OMIE_RAPIDO, ler_omie_rapido), (URL_OMIE, ler_omie)):
            texto = pedir(url.format(a=d.year, m=d.month, d=d.day))
            veio = veio or texto is not None
            precos = ler(texto, d) if texto is not None else None
            if precos:
                saida[d] = precos
                break
        if veio and d not in saida:
            mostrar(f"::warning::o ficheiro de preços do OMIE de {d} não se lê: mudou de formato?")
        time.sleep(0.1)
    return saida


# ---------------------------------------------------------------------------
# As contas (as do desvios_mercado.py e do ler_publico da «Compra OMIE»)
# ---------------------------------------------------------------------------
def consumo_de_mercado(componentes) -> float | None:
    """valor ÷ custo unitário da componente com o maior custo unitário (vem com três casas)."""
    bons = [(v, u) for v, u in componentes if v is not None and u is not None and abs(u) >= UNITARIO_MINIMO]
    if not bons:
        return None
    v, u = max(bons, key=lambda p: abs(p[1]))
    return v / u if v / u > 0 else None


def custo_do_desvio(mwh: float, excesso: float, defeito: float, omie: float) -> float:
    return -mwh * (defeito - omie) if mwh < 0 else mwh * (omie - excesso)


def calcular_dia(dia: dt.date, desvios, precos, erc, erc_isp, omie) -> tuple[str, dict, list]:
    """-> (motivo, {período: linha da nossa unidade}, [linha de cada agente]). Com motivo, o dia espera."""
    ps = range(1, periodos_do_dia(dia) + 1)
    for nome, t in (("desvios", desvios), ("encargos por agente", erc), ("encargos por período", erc_isp),
                    ("preços de desvio", precos), ("preços do OMIE", omie)):
        if any(p not in (t or {}) for p in ps):
            return f"faltam {nome}", {}, []
    if any(None in precos[p] for p in ps):
        return "a REN ainda não tem todos os preços de desvio", {}, []
    mercado = {}
    for p in ps:
        total, componentes = erc_isp[p]
        if total is None or abs(sum(erc[p].values()) - total) > ERC_TOLERANCIA:
            return "os encargos dos agentes não somam o total", {}, []
        mercado[p] = consumo_de_mercado(componentes)
        if mercado[p] is None:
            return "a REN ainda não publicou os custos unitários dos encargos", {}, []
    quota_dia: collections.Counter = collections.Counter()
    for p in ps:
        for u, v in erc[p].items():
            quota_dia[u] += v
    soma_dia = sum(sum(erc[p].values()) for p in ps)
    if abs(soma_dia) < ERC_MINIMO:
        return "os encargos do dia são quase zero", {}, []
    if UNIDADE not in quota_dia:
        return "a REN não tem encargos da nossa unidade", {}, []
    # a nossa unidade, quarto de hora a quarto de hora: a quota dá a quantidade; a posição (quantidade + desvio) é
    # múltipla de 0,1 MW, e acertada a isso a quantidade fica exata
    brutos = {}
    for p in ps:
        soma = sum(erc[p].values())
        q = erc[p].get(UNIDADE, 0.0) / soma if abs(soma) >= ERC_MINIMO else quota_dia[UNIDADE] / soma_dia
        brutos[p] = (q * mercado[p], desvios[p].get(UNIDADE, 0.0), erc[p].get(UNIDADE, 0.0))
    passo = lambda x: round(round(x / PASSO) * PASSO, 6)
    acertos = sorted(abs(q + d - passo(q + d)) for q, d, _ in brutos.values())
    acertar = acertos[len(acertos) // 2] <= ACERTO_MAX
    linhas, soma_qv, soma_custo, soma_enc = {}, 0.0, 0.0, 0.0
    for p, (q, d, enc) in brutos.items():
        pos = passo(q + d) if acertar else round(q + d, 6)
        qv = round(pos - d, 6)
        exc, dfc = precos[p]
        # sem compra não há linha de posição, como nos documentos da REN
        linhas[p] = {"pos": pos or None, "qv": qv, "p_omie": omie[p], "p_exc": exc, "p_def": dfc, "enc": round(enc, 6)}
        soma_qv, soma_enc = soma_qv + qv, soma_enc + enc
        soma_custo += custo_do_desvio(pos - qv, exc, dfc, omie[p])
    # os agentes, por dia, como no livro dos desvios: o consumo é a quota do dia nos encargos
    custo: collections.Counter = collections.Counter()
    for p in ps:
        for u, mwh in desvios[p].items():
            custo[u] += custo_do_desvio(mwh, precos[p][0], precos[p][1], omie[p])
    agentes = []
    for u in sorted(set(quota_dia) | set(custo)):
        if u == UNIDADE:
            agentes.append((u, soma_custo / soma_qv if soma_qv else 0.0, soma_qv, soma_custo, soma_enc))
            continue
        consumo = quota_dia[u] / soma_dia * sum(mercado.values())
        if consumo:
            agentes.append((u, custo[u] / consumo, consumo, custo[u], quota_dia[u]))
    return "", linhas, agentes


def calcular(lidos: dict, omie: dict, ultimo: dt.date, hoje: dt.date, agora: str, mostrar=print) -> dict[str, str]:
    """Tudo o que se publica -> {ficheiro: texto}."""
    dias = sorted(d for d in lidos["desvios"] if d <= ultimo)
    periodos, agentes, feitos, espera = [], [], [], []
    for d in dias:
        motivo, linhas, ag = calcular_dia(d, *(lidos[f].get(d) for f in FONTES), omie.get(d))
        if motivo:
            espera.append(f"{d}: {motivo}")
            continue
        feitos.append(d)
        periodos += [dict(l, dia=d.isoformat(), periodo=p) for p, l in sorted(linhas.items())]
        agentes += [(d.isoformat(),) + a for a in ag]
    for e in espera:
        mostrar("  à espera: " + e)
    if not feitos:
        raise Erro("nenhum dia completo nos dados públicos da REN" + (f" ({espera[0]})" if espera else ""))
    # os preços do diário dos dias que a REN ainda não publicou, para a tab dos preços
    mercado = [{"dia": d.isoformat(), "periodo": p, "p_omie": v} for d in sorted(omie) if d not in feitos and d <= hoje
               for p, v in sorted(omie[d].items())]
    return {"periodos.csv": _csv(COL_PERIODOS, periodos), "mercado.csv": _csv(COL_MERCADO, mercado),
            "agentes_dia.csv": _csv(COL_AGENTES, agentes),
            "meta.json": json.dumps({"gerado": agora, "ate": feitos[-1].isoformat(), "espera": espera[:5]},
                                    ensure_ascii=False, sort_keys=True)}


def _num(v):
    return "" if v is None else repr(round(v, 6)) if isinstance(v, float) else v


def _csv(colunas, linhas) -> str:
    saida = io.StringIO()
    w = csv.writer(saida, lineterminator="\n")
    w.writerow(colunas)
    for l in linhas:
        w.writerow([_num(l.get(c)) for c in colunas] if isinstance(l, dict) else [_num(v) for v in l])
    return saida.getvalue()


# ---------------------------------------------------------------------------
# Cifra e ficheiros
# ---------------------------------------------------------------------------
def _derivar(palavra: str, sal: bytes) -> bytes:
    return base64.urlsafe_b64encode(hashlib.pbkdf2_hmac("sha256", palavra.encode("utf-8"), sal, PBKDF2))


def _abrir(dados: bytes, chave: bytes) -> dict[str, str]:
    from cryptography.fernet import Fernet

    with zipfile.ZipFile(io.BytesIO(Fernet(chave).decrypt(dados[len(MARCA) + 16:]))) as z:
        return {i.filename: z.read(i).decode("utf-8") for i in z.infolist()}


def _fechar(ficheiros: dict[str, str], chave: bytes, sal: bytes) -> bytes:
    from cryptography.fernet import Fernet

    saida = io.BytesIO()
    with zipfile.ZipFile(saida, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for nome in sorted(ficheiros):
            z.writestr(zipfile.ZipInfo(nome, (2020, 1, 1, 0, 0, 0)), ficheiros[nome].encode("utf-8"),
                       zipfile.ZIP_DEFLATED)
    return MARCA + sal + Fernet(chave).encrypt(saida.getvalue())


def partir(conjunto: dict[str, str]) -> dict[str, dict[str, str]]:
    """Por mês (só muda no git o mês que mudou) e o resto na base."""
    saida: dict = collections.defaultdict(dict)
    for nome, texto in conjunto.items():
        if nome not in _POR_MES:
            saida["base"][nome] = texto
            continue
        cab, _, corpo = texto.partition("\n")
        meses = collections.defaultdict(list)
        for l in corpo.splitlines():
            meses[l[:7]].append(l)
        for mes, linhas in meses.items():
            saida[mes][nome] = cab + "\n" + "\n".join(linhas) + "\n"
    return dict(saida)


def conferir_palavra(palavra: str, raiz: Path = RAIZ) -> tuple[bytes, bytes]:
    """-> (chave, sal). A palavra-passe tem de ser a do dashboard: confere-se abrindo a base que o computador da
    empresa publicou, senão o dashboard não abria os ficheiros daqui."""
    from cryptography.fernet import InvalidToken

    referencia = (raiz / "pub" / "base.bin").read_bytes()
    sal = referencia[len(MARCA):len(MARCA) + 16]
    chave = _derivar(palavra, sal)
    try:
        _abrir(referencia, chave)
    except InvalidToken:
        raise Erro(f"a palavra-passe em {SEGREDO} não é a do dashboard: põe lá a que a equipa escreve "
                   "para o abrir") from None
    return chave, sal


def escrever(conjunto: dict[str, str], palavra: str, raiz: Path = RAIZ, mostrar=print) -> list[str]:
    """Escreve trading/publico/*.bin, só os que mudaram."""
    from cryptography.fernet import InvalidToken

    chave, sal = conferir_palavra(palavra, raiz)
    pasta = raiz / "publico"
    pasta.mkdir(parents=True, exist_ok=True)
    escritos, iguais = [], True
    for nome, ficheiros in sorted(partir(conjunto).items(), key=lambda x: x[0] == "base"):       # a base no fim
        caminho = pasta / f"{nome}.bin"
        with contextlib.suppress(FileNotFoundError, InvalidToken, zipfile.BadZipFile):
            antes = _abrir(caminho.read_bytes(), chave)
            if nome == "base" and iguais:        # sem dados novos, a hora da corrida sozinha não faz um commit
                a, b = (json.loads(x.get("meta.json", "{}")) for x in (antes, ficheiros))
                if {k: v for k, v in a.items() if k != "gerado"} == {k: v for k, v in b.items() if k != "gerado"}:
                    continue
            if antes == ficheiros:
                continue
        iguais = False
        tmp = caminho.with_suffix(".tmp")
        tmp.write_bytes(_fechar(ficheiros, chave, sal))
        os.replace(tmp, caminho)
        escritos.append(caminho.name)
    mostrar(f"Cifrado: {len(escritos)} ficheiro(s) novo(s) ou alterado(s).")
    return escritos


# ---------------------------------------------------------------------------
# No dashboard: juntar ao que o computador da empresa publicou
# ---------------------------------------------------------------------------
def _indices(texto: str) -> dict[str, int]:
    return {c: i for i, c in enumerate(texto.partition("\n")[0].split(","))}


def _por_dia(texto: str) -> dict[str, list[list[str]]]:
    saida: dict = collections.defaultdict(list)
    for l in texto.splitlines()[1:]:
        if l:
            f = l.split(",")
            saida[f[0]].append(f)
    return saida


def juntar(publicados: dict[str, str], publico: dict[str, str]) -> dict[str, str]:
    """Os textos do computador da empresa + os dos dados públicos -> os que o dashboard mostra.

    Um período com documento da liquidação (estado «P» ou «D») fica como está; um que não o tem leva os dados
    públicos, com a oferta enviada, se a houver. Um que o computador já tirou dos dados públicos («E») vale da
    leitura mais recente das duas. Só se mexe nos dias que os dados públicos trazem, em texto, para não gastar
    memória no servidor."""
    if not publico.get("periodos.csv") or not publicados.get("periodos.csv"):
        return publicados
    meta = json.loads(publicados.get("meta.json") or "{}")
    dele = json.loads(publico.get("meta.json") or "{}")
    mais_recente = dele.get("gerado", "") > meta.get("gerado", "")
    novo = dict(publicados)

    # --- a liquidação por quarto de hora
    texto = publicados["periodos.csv"]
    cab, i, j = texto.partition("\n")[0], _indices(texto), _indices(publico["periodos.csv"])
    dias_pub = _por_dia(publico["periodos.csv"])
    ficam, dos_dias = [], collections.defaultdict(dict)
    com_doc, estimados, com_qv = "", set(), set()
    for l in texto.splitlines()[1:]:
        if not l:
            continue
        dia = l[:10]
        f = l.split(",")
        if f[i["qv"]]:
            com_qv.add(dia)
            if f[i["estado"]] == ESTADO:
                estimados.add(dia)
            else:
                com_doc = max(com_doc, dia)
        if dia in dias_pub:
            dos_dias[dia][f[i["periodo"]]] = f
        else:
            ficam.append(l)
    for dia, linhas in dias_pub.items():
        for fp in linhas:
            p = fp[j["periodo"]]
            f = dos_dias[dia].get(p)
            if f is not None and f[i["qv"]] and not (f[i["estado"]] == ESTADO and mais_recente):
                continue
            f = list(f) if f is not None else [""] * len(i)
            f[i["dia"]], f[i["periodo"]], f[i["versao"]], f[i["estado"]] = dia, p, "0", ESTADO
            for c in ("pos", "qv", "p_omie", "p_exc", "p_def", "enc"):
                f[i[c]] = fp[j[c]]
            for c in ("val_exc", "val_def"):
                if c in i:
                    f[i[c]] = ""
            dos_dias[dia][p] = f
            estimados.add(dia)
            com_qv.add(dia)
        ficam += [",".join(x) for x in dos_dias[dia].values()]
    ficam.sort(key=lambda l: (l[:10], int(l.split(",", 2)[1])))
    novo["periodos.csv"] = cab + "\n" + "\n".join(ficam) + "\n"

    # --- os preços: só o que lá falta
    texto = publicados.get("mercado.csv", "")
    if texto:
        cab, i = texto.partition("\n")[0], _indices(texto)
        extra: dict = {(f[0], f[j["periodo"]]): (f[j["p_omie"]], f[j["p_exc"]], f[j["p_def"]])
                       for ls in dias_pub.values() for f in ls}
        k = _indices(publico.get("mercado.csv", ""))
        extra.update({(f[0], f[k["periodo"]]): (f[k["p_omie"]], "", "")
                      for ls in _por_dia(publico.get("mercado.csv", "")).values() for f in ls})
        dias_extra, ficam = {d for d, _ in extra}, []
        for l in texto.splitlines()[1:]:
            if l and l[:10] in dias_extra:
                f = l.split(",")
                x = extra.pop((f[0], f[i["periodo"]]), None)
                if x:
                    for c, v in zip(("p_omie", "p_exc", "p_def"), x):
                        f[i[c]] = f[i[c]] or v
                    l = ",".join(f)
            if l:
                ficam.append(l)
        for (d, p), x in extra.items():
            f = [""] * len(i)
            f[i["dia"]], f[i["periodo"]], f[i["p_omie"]], f[i["p_exc"]], f[i["p_def"]] = (d, p) + x
            ficam.append(",".join(f))
        ficam.sort(key=lambda l: (l[:10], int(l.split(",", 2)[1])))
        novo["mercado.csv"] = cab + "\n" + "\n".join(ficam) + "\n"
        if ficam:
            meta["mercado"] = dict(meta.get("mercado", {}), ate=ficam[-1][:10])

    # --- os agentes: os dias a seguir ao último do livro, só dos agentes que ele tem
    texto, conhecidos = publicados.get("agentes_dia.csv", ""), publicados.get("agentes.csv", "")
    linhas = [l for l in texto.splitlines()[1:] if l]
    if linhas and conhecidos and publico.get("agentes_dia.csv", "").splitlines()[:1] == texto.splitlines()[:1]:
        unidades = {l[0] for l in csv.reader(io.StringIO(conhecidos.partition("\n")[2])) if l}
        ate = max(l[:10] for l in linhas)
        mais = [l for l in publico["agentes_dia.csv"].splitlines()[1:] if l[:10] > ate and l.split(",", 2)[1] in unidades]
        if mais:
            novo["agentes_dia.csv"] = texto.partition("\n")[0] + "\n" + "\n".join(linhas + mais) + "\n"
            meta["agentes"] = dict(meta.get("agentes", {}), ate=max(l[:10] for l in mais), livro_ate=ate)

    # --- o que o dashboard diz sobre os dados
    if com_qv:
        meta["liquidacao"] = {"de": min(com_qv), "ate": max(com_qv), "dias": len(com_qv)}
    meta["publico"] = {"de": min(estimados, default=""), "ate": max(estimados, default=""), "dias": len(estimados),
                       "documentos_ate": com_doc, "lido": dele.get("gerado", "")}
    if mais_recente:
        meta["gerado"] = dele["gerado"]
    avisos = [a for a in meta.get("avisos", []) if AVISO not in a]
    if estimados:
        dia = lambda s: dt.date.fromisoformat(s).strftime("%d/%m/%Y")
        avisos.insert(0, f"{len(estimados)} dia(s), de {dia(min(estimados))} a {dia(max(estimados))}, {AVISO}: os documentos da "
                         f"liquidação só chegaram à base da empresa até {dia(com_doc) if com_doc else '—'}. Quantidades, "
                         "posição e preços são os da REN; os encargos são os que ela tem publicados e ainda os revê.")
    meta["avisos"] = avisos
    novo["meta.json"] = json.dumps(meta, ensure_ascii=False, indent=1, sort_keys=True)
    return novo


# ---------------------------------------------------------------------------
# Linha de comando
# ---------------------------------------------------------------------------
def _agora() -> dt.datetime:
    """A hora de Lisboa, como a dos dados que o computador publica (o servidor pode correr em UTC)."""
    try:
        from zoneinfo import ZoneInfo
        return dt.datetime.now(ZoneInfo("Europe/Lisbon")).replace(tzinfo=None)
    except Exception:                            # sem a base de fusos horários (Windows sem o tzdata)
        return dt.datetime.now()


def preparar(mostrar=print) -> dict[str, str]:
    agora = _agora()
    hoje = agora.date()
    lidos, ultimo = descarregar_ren(hoje, mostrar)
    inicio = min(lidos["desvios"])
    omie = precos_omie(dias_entre(inicio, hoje), mostrar)
    mostrar(f"OMIE: {len(omie)} de {(hoje - inicio).days + 1} dia(s).")
    return calcular(lidos, omie, ultimo, hoje, agora.isoformat(" ", "minutes"), mostrar)


def principal(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Os dias mais recentes do Dashboard Trading, dos dados públicos da REN.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--gerar", action="store_true", help=f"escreve trading/publico, cifrado (palavra-passe em {SEGREDO})")
    g.add_argument("--sondar", action="store_true", help="descarrega e calcula, sem escrever nada")
    g.add_argument("--conferir", action="store_true", help="código 1 se o último dia estiver atrasado")
    g.add_argument("--conferir-palavra", action="store_true", help="código 1 se a palavra-passe não for a do dashboard")
    a = ap.parse_args(argv)
    estado = Path(tempfile.gettempdir()) / "trading_publico_ate.txt"
    try:
        if a.conferir:
            ate = dt.date.fromisoformat(estado.read_text(encoding="utf-8").strip())
            atraso = (_agora().date() - ate).days
            if atraso > ATRASO_MAX:
                raise Erro(f"os dados públicos da REN estão parados em {ate}, há {atraso} dias")
            print(f"Em dia: até {ate}.")
            return 0
        palavra = os.environ.pop(SEGREDO, "")            # tirada do ambiente: o browser não a herda
        if (a.gerar or a.conferir_palavra) and not palavra:
            raise Erro(f"falta a palavra-passe do dashboard na variável de ambiente {SEGREDO}")
        if palavra:                              # antes de descarregar: uma palavra-passe errada sabe-se logo
            conferir_palavra(palavra)
        if a.conferir_palavra:
            print("A palavra-passe é a do dashboard.")
            return 0
        conjunto = preparar()
        meta = json.loads(conjunto["meta.json"])
        n = len({l[:10] for l in conjunto["periodos.csv"].splitlines()[1:]})
        # uma impressão digital do resultado, para conferir com o de outro computador sem mostrar valores
        digital = hashlib.sha256((conjunto["periodos.csv"] + conjunto["agentes_dia.csv"]).encode()).hexdigest()[:16]
        print(f"::notice::{n} dias calculados, até {meta['ate']} ({digital}).")
        estado.write_text(meta["ate"], encoding="utf-8")
        if a.gerar:
            escrever(conjunto, palavra)
        return 0
    except Erro as e:
        print(f"::error::{e}")
        return 1


if __name__ == "__main__":
    sys.exit(principal())
