"""
omip_dados.py — as contas da aba «OMIP»
=======================================
Os futuros de eletricidade do OMIP (carga base, Portugal e Espanha): o preço de fecho de cada contrato em cada sessão, desde
2018, e o preço médio diário do OMIE em Portugal. Quem os vai buscar é o omip_publico.py, todos os dias às 19:00:
  omip/dados/*   em claro — só existe no computador que fez o histórico
  omip/pub/*.bin cifrado — é o que vai para o git e para o dashboard; abre-se com a palavra-passe da equipa

Um contrato é um preço para um período de entrega: um mês (M), um trimestre (Q) ou um ano (YR). Os diários e os semanais ficam
de fora (decisão do utilizador, 30/12/2026).

  Curva forward        cada dia dos 12 meses a seguir com o preço do contrato mais curto que o cobre: mês, trimestre, ano.
  Índice 12 meses      o preço médio dos 12 meses civis a seguir ao da sessão, pesado pelos dias de cada mês. Um trimestre
                       que caiba inteiro na janela entra pelo contrato trimestral; os meses soltos, pelo mensal; e um mês
                       ainda sem cotação, pelo trimestre (ou pelo ano) em que está.
  Expectativa          a última cotação de cada período antes de começar a entrega, contra a média do OMIE nesse período.

Sem dependências do Streamlit: testa-se sozinho (scripts/teste_omip.py).
"""
from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

import clientes_dados as CD
from trading_dados import n

RAIZ = Path(__file__).resolve().parent.parent / "omip"
UM_DIA = pd.Timedelta(days=1)
IGUAL = 0.004                                       # €/MWh: abaixo disto, à segunda casa, é o mesmo preço
TIPOS = {"M": "Mensais", "T": "Trimestrais", "A": "Anuais"}      # do mais curto ao mais longo
UM = {"M": "mensal", "T": "trimestral", "A": "anual"}
MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]
MES = [m[:3] for m in MESES]
DIAS = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"]
_EN = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}
ZONAS = {"pt": "Portugal", "es": "Espanha"}
PRECOS = ("pt", "es", "sol")                # a carga base de cada zona e o solar, que só há em Espanha
COMPARAR = {"1 semana": pd.DateOffset(weeks=1), "1 mês": pd.DateOffset(months=1), "3 meses": pd.DateOffset(months=3)}
SESSOES_TENDENCIA = 30
SESSOES_MINIMO_12M = 5                      # com menos cotações do que isto, a média de 12 meses não diz nada


# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------
def origem(raiz: Path = RAIZ) -> str | None:
    """'cifrado', 'claro' ou None (ainda não há dados). O cifrado primeiro: é o que se atualiza todos os dias."""
    if any((raiz / "pub").glob("*.bin")):
        return "cifrado"
    return "claro" if (raiz / "dados" / "omie.csv").exists() else None


def assinatura(raiz: Path = RAIZ) -> str:
    pasta = raiz / ("dados" if origem(raiz) == "claro" else "pub")
    return "|".join(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in sorted(pasta.glob("*")))


def ler(palavra: str = "", raiz: Path = RAIZ) -> dict[str, str]:
    """TD.PalavraErrada se for cifrado e a palavra-passe não abrir."""
    return CD.ler_claro(raiz) if origem(raiz) == "claro" else CD.ler_cifrado(palavra, raiz)


def contrato(nome: str) -> dict:
    """O período de entrega de um contrato, pelo nome que o OMIP lhe dá."""
    ano = 2000 + int(nome[-2:])
    if nome.startswith("M "):
        mes = _EN[nome[2:5]]
        ini, fim = dt.date(ano, mes, 1), _fim_do_mes(ano, mes)
        tipo, texto, curto = "M", f"{MESES[mes - 1].capitalize()} {ano}", f"{MES[mes - 1].capitalize()} {ano}"
    elif nome.startswith("Q"):
        t = int(nome[1])
        ini, fim = dt.date(ano, 3 * t - 2, 1), _fim_do_mes(ano, 3 * t)
        tipo, texto, curto = "T", f"{t}.º trimestre {ano}", f"{t}.º trim. {ano}"
    elif nome.startswith("YR"):
        ini, fim = dt.date(ano, 1, 1), dt.date(ano, 12, 31)
        tipo, texto, curto = "A", f"Ano {ano}", f"Ano {ano}"
    else:
        raise ValueError(f"contrato desconhecido: {nome}")
    return {"contrato": nome, "tipo": tipo, "inicio": pd.Timestamp(ini), "fim": pd.Timestamp(fim), "dias": (fim - ini).days + 1,
            "descricao": texto, "curto": curto}


def _fim_do_mes(ano: int, mes: int) -> dt.date:
    return (dt.date(ano + mes // 12, mes % 12 + 1, 1)) - dt.timedelta(days=1)


def quadros(textos: dict[str, str]) -> dict:
    """Os textos -> {'cot': sessao, contrato, pt, es, sol; 'contratos'; 'sessoes'; 'omie'; 'indice': uma linha por sessão; 'meta'}."""
    partes = [pd.read_csv(io.StringIO(textos[k]), dtype={"contrato": "string", **{p: "float64" for p in PRECOS}})
              for k in sorted(textos) if k.startswith("sessoes_")]
    meta = json.loads(textos.get("meta.json") or "{}")
    if not partes:
        return {"cot": pd.DataFrame(), "meta": meta}
    cot = pd.concat(partes, ignore_index=True).reindex(columns=["sessao", "contrato", *PRECOS])
    cot["sessao"] = pd.to_datetime(cot["sessao"], format="%Y-%m-%d")
    cot["contrato"] = cot["contrato"].astype("category")
    cot = cot.sort_values(["sessao", "contrato"], ignore_index=True)
    contratos = pd.DataFrame([contrato(c) for c in cot["contrato"].cat.categories]).set_index("contrato")
    omie = pd.read_csv(io.StringIO(textos["omie.csv"]))
    omie["dia"] = pd.to_datetime(omie["dia"], format="%Y-%m-%d")
    q = {"cot": cot, "contratos": contratos, "sessoes": pd.DatetimeIndex(cot["sessao"].unique()),
         "omie": omie.set_index("dia").sort_index(), "meta": meta}
    q["indice"] = indices(q)
    return q


# ---------------------------------------------------------------------------
# Uma sessão
# ---------------------------------------------------------------------------
def na_sessao(q: dict, sessao: pd.Timestamp) -> pd.DataFrame:
    """As cotações da sessão, com o período de cada contrato, dos meses para os anos e por ordem de entrega."""
    c = q["cot"]
    d = c.loc[c["sessao"] == sessao, ["contrato", *PRECOS]].set_index("contrato")
    d.index = d.index.astype(str)
    d = d.join(q["contratos"])
    return d.assign(_o=d["tipo"].map(list(TIPOS).index)).sort_values(["_o", "inicio"]).drop(columns="_o")


def sessao_ate(q: dict, dia: pd.Timestamp) -> pd.Timestamp | None:
    """A última sessão nesse dia ou antes."""
    k = q["sessoes"].searchsorted(dia, side="right")
    return q["sessoes"][k - 1] if k else None


def por_entregar(d: pd.DataFrame, sessao: pd.Timestamp, hoje: pd.Timestamp) -> pd.DataFrame:
    """Só os contratos cuja entrega ainda não começou."""
    return d[d["inicio"] > max(sessao, hoje)]


def curva(q: dict, sessao: pd.Timestamp, de: pd.Timestamp) -> pd.DataFrame:
    """Dia a dia, durante 12 meses, o preço do contrato mais curto da sessão. Um dia que nenhum cubra fica vazio."""
    d = na_sessao(q, sessao)
    quando = pd.date_range(de, de + pd.DateOffset(years=1) - UM_DIA)
    saida = pd.DataFrame({"tipo": "", "contrato": "", "pt": np.nan, "es": np.nan}, index=quando)
    for c, l in d.iloc[::-1].iterrows():                # do ano para o mês: o mais curto escreve por cima
        troco = (quando >= l["inicio"]) & (quando <= l["fim"])
        saida.loc[troco, ["tipo", "contrato", "pt", "es"]] = [l["tipo"], c, l["pt"], l["es"]]
    return saida


def inicio_da_curva(sessao: pd.Timestamp, hoje: pd.Timestamp) -> pd.Timestamp:
    """O dia 1 do mês a seguir: o mês corrente já está em entrega e deixou de se cotar."""
    return max(sessao, hoje) + pd.offsets.MonthBegin(1)


def trocos(c: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Os intervalos seguidos do mesmo tipo de contrato na curva: (primeiro dia, último dia, tipo)."""
    grupo = (c["tipo"] != c["tipo"].shift()).cumsum()
    return [(g.index[0], g.index[-1], g["tipo"].iloc[0]) for _, g in c.groupby(grupo) if g["tipo"].iloc[0]]


# ---------------------------------------------------------------------------
# O índice dos próximos 12 meses
# ---------------------------------------------------------------------------
def composicao(precos: dict[str, float], sessao: pd.Timestamp) -> list[tuple[str, float, int]] | None:
    """[(contrato, preço, dias)] dos 12 meses civis a seguir ao da sessão; None se faltar cotação para algum mês."""
    primeiro = (sessao.year * 12 + sessao.month - 1) + 1
    janela, saida = list(range(primeiro, primeiro + 12)), []
    k = 0
    while k < 12:
        ano, mes = divmod(janela[k], 12)
        tri = f"Q{mes // 3 + 1}-{ano % 100:02d}"
        if mes % 3 == 0 and k + 3 <= 12 and tri in precos:
            passo, nome = 3, tri
        else:
            passo = 1
            nome = next((c for c in (f"M {list(_EN)[mes]}-{ano % 100:02d}", tri, f"YR-{ano % 100:02d}") if c in precos), None)
            if nome is None:
                return None
        dias = sum((_fim_do_mes(*_am(m))).day for m in janela[k:k + passo])
        if saida and saida[-1][0] == nome:              # dois meses seguidos pelo mesmo trimestre: uma parcela só
            saida[-1] = (nome, saida[-1][1], saida[-1][2] + dias)
        else:
            saida.append((nome, precos[nome], dias))
        k += passo
    return saida


def _am(m: int) -> tuple[int, int]:
    return m // 12, m % 12 + 1


def media(parcelas) -> float:
    return sum(p * d for _, p, d in parcelas) / sum(d for *_, d in parcelas)


def indices(q: dict) -> pd.DataFrame:
    """O índice de cada sessão, nas duas zonas."""
    c = q["cot"]
    linhas: dict = {}
    for sessao, nome, *precos in zip(c["sessao"], c["contrato"].astype(str), c["pt"], c["es"]):
        zonas = linhas.setdefault(sessao, ({}, {}))
        for precos_da_zona, preco in zip(zonas, precos):
            if preco == preco:                          # falso num vazio (NaN)
                precos_da_zona[nome] = preco
    linhas = {s: [media(x) if (x := composicao(z, s)) else np.nan for z in zonas] for s, zonas in sorted(linhas.items())}
    return pd.DataFrame.from_dict(linhas, orient="index", columns=["pt", "es"])


def janela_do_indice(sessao: pd.Timestamp) -> str:
    a, m = _am(sessao.year * 12 + sessao.month)
    b, k = _am(sessao.year * 12 + sessao.month + 11)
    return f"{MES[m - 1].capitalize()} {a} a {MES[k - 1].capitalize()} {b}"


# ---------------------------------------------------------------------------
# Um contrato ao longo do tempo
# ---------------------------------------------------------------------------
def serie(q: dict, nome: str) -> pd.DataFrame:
    """pt e es de um contrato, por sessão."""
    c = q["cot"]
    return c.loc[c["contrato"] == nome, ["sessao", "pt", "es"]].set_index("sessao")


def series(q: dict, nomes) -> dict[str, pd.DataFrame]:
    c = q["cot"]
    c = c[c["contrato"].isin(list(nomes))]
    return {str(k): g.set_index("sessao")[list(PRECOS)] for k, g in c.groupby("contrato", observed=True)}


def variacao(s: pd.Series, desde: pd.DateOffset) -> float:
    """A última cotação menos a da última sessão até essa data; NaN se ainda não havia."""
    antes = s[s.index <= s.index[-1] - desde]
    return s.iloc[-1] - antes.iloc[-1] if len(antes) else np.nan


def cartoes(q: dict, hoje: pd.Timestamp, zona: str = "pt") -> list[dict]:
    """O próximo contrato de cada tipo e o índice, com a tendência das últimas sessões."""
    sessao = q["sessoes"][-1]
    d = por_entregar(na_sessao(q, sessao), sessao, hoje)
    saida = []
    for tipo in TIPOS:
        x = d[(d["tipo"] == tipo) & d[zona].notna()]
        if x.empty:
            continue
        s = serie(q, x.index[0])[zona].dropna().tail(SESSOES_TENDENCIA)
        saida.append(_cartao(f"Próximo contrato {UM[tipo]}", x["curto"].iloc[0], x["descricao"].iloc[0], s))
    s = q["indice"][zona].dropna().tail(SESSOES_TENDENCIA)
    if len(s) and s.index[-1] == sessao:
        precos = na_sessao(q, sessao)[zona].dropna().to_dict()
        partes = "; ".join(f"{contrato(c)['curto']}: {n(p, 2)} ({n(k)} dias)" for c, p, k in composicao(precos, sessao))
        saida.append(_cartao("Índice 12 meses", janela_do_indice(sessao), "Composição — " + partes, s))
    return saida


def _cartao(titulo: str, curto: str, ajuda: str, s: pd.Series) -> dict:
    return {"titulo": titulo, "curto": curto, "ajuda": ajuda, "valor": s.iloc[-1], "muda": s.iloc[-1] - s.iloc[0], "sessoes": len(s), "serie": s}


def quadro(q: dict, zona: str, hoje: pd.Timestamp) -> pd.DataFrame:
    """A tabela de uma das colunas de PRECOS: o preço, a variação face à sessão anterior, os últimos 12 meses e a tendência de cada contrato."""
    sessao = q["sessoes"][-1]
    d = por_entregar(na_sessao(q, sessao), sessao, hoje)
    d = d[d[zona].notna()]
    todas = series(q, d.index)
    anterior = q["sessoes"][-2] if len(q["sessoes"]) > 1 else None
    linhas = []
    for c, l in d.iterrows():
        s = todas[c][zona].dropna()
        ano = s[s.index >= sessao - pd.DateOffset(years=1)]
        tem = len(ano) >= SESSOES_MINIMO_12M
        linhas.append({
            "contrato": c, "tipo": l["tipo"], "descricao": l["descricao"], "valor": l[zona], "var": l[zona] - s.get(anterior, np.nan),
            "media": ano.mean() if tem else np.nan, "minimo": ano.min() if tem else np.nan, "maximo": ano.max() if tem else np.nan,
            "sessoes": len(ano), "desde": ano.index[0], "semana": variacao(s, COMPARAR["1 semana"]), "mes": variacao(s, COMPARAR["1 mês"]),
            "tendencia": s.tail(SESSOES_TENDENCIA)})
    return pd.DataFrame(linhas)


def disponiveis(q: dict, tipo: str, quais: str, hoje: pd.Timestamp) -> pd.DataFrame:
    """Os contratos de um tipo: 'Em negociação' (cotados na última sessão), 'Terminados' ou 'Todos', por ordem de entrega."""
    c = q["contratos"]
    c = c[c["tipo"] == tipo].sort_values("inicio")
    vivos = set(na_sessao(q, q["sessoes"][-1]).index)
    if quais == "Em negociação":
        return c[c.index.isin(vivos)]
    return c[~c.index.isin(vivos)] if quais == "Terminados" else c


# ---------------------------------------------------------------------------
# Expectativa e realizado (Portugal)
# ---------------------------------------------------------------------------
def realizado(q: dict, ini: pd.Timestamp, fim: pd.Timestamp) -> float:
    """A média do OMIE em Portugal, hora a hora, do primeiro ao último dia; NaN se faltar algum dia."""
    o = q["omie"].loc[ini:fim]
    return (o["media"] * o["horas"]).sum() / o["horas"].sum() if len(o) == (fim - ini).days + 1 else np.nan


def expectativa(q: dict, tipo: str) -> pd.DataFrame:
    """Uma linha por período já fechado, do mais recente para o mais antigo. Só contam as sessões antes de a entrega começar."""
    if q["omie"].empty:
        return pd.DataFrame()
    c = q["contratos"]
    c = c[(c["tipo"] == tipo) & (c["fim"] <= q["omie"].index[-1])].sort_values("inicio", ascending=False)
    todas, linhas = series(q, c.index), []
    for nome, l in c.iterrows():
        s = todas[nome]["pt"].dropna()
        s, real = s[s.index < l["inicio"]], realizado(q, l["inicio"], l["fim"])
        if s.empty or np.isnan(real):
            continue
        linhas.append({"contrato": nome, "periodo": l["descricao"], "inicio": l["inicio"], "fim": l["fim"], "final": s.iloc[-1], "real": real,
                       "desvio": s.iloc[-1] - real, "desvio_pct": 100 * (s.iloc[-1] - real) / real if real else np.nan,
                       "medio": s.mean() - real, "sessoes": len(s), "minimo": s.min(), "maximo": s.max(), "ultima": s.index[-1]})
    return pd.DataFrame(linhas)


def balanco(t: pd.DataFrame) -> dict:
    """O acerto de um conjunto de períodos: o desvio médio da última cotação, o erro médio em módulo e para que lado."""
    return {"n": len(t), "medio": t["desvio"].mean(), "absoluto": t["desvio"].abs().mean(), "abaixo": int((t["desvio"] < 0).sum()),
            "acima": int((t["desvio"] > 0).sum())}


def colorido(muda: float, texto: str) -> str:
    """O texto a verde se for mais barato e a vermelho se for mais caro, para quem compra energia (as cores do Streamlit)."""
    return f":{'red' if muda > 0 else 'green'}[**{texto}**]" if abs(muda) > IGUAL else f"**{texto}**"


def lado(muda: float) -> str:
    return "acima" if muda > 0 else "abaixo"


def areas(s: pd.Series, nivel: float) -> tuple[pd.Series, pd.Series]:
    """A linha cortada pelo nível: (o que fica por baixo, o que fica por cima). Onde a linha atravessa o nível entra o ponto exato,
    senão as duas áreas de um gráfico sobrepunham-se em cada travessia."""
    s = s.dropna()
    d, x = s.to_numpy(float) - nivel, s.index
    novos = {x[k] + (x[k + 1] - x[k]) * (d[k] / (d[k] - d[k + 1])): nivel for k in range(len(d) - 1) if d[k] * d[k + 1] < 0}
    s = pd.concat([s, pd.Series(novos, dtype=float)]).sort_index() if novos else s
    return s.clip(upper=nivel), s.clip(lower=nivel)


def frase(l: pd.Series) -> str:
    """O que aconteceu num período, por palavras. A cor diz se fixar o preço teria ficado mais barato (verde) ou mais caro (vermelho)."""
    media, ultima = (colorido(l[k], f"{n(abs(l[k]), 2)} €/MWh {lado(l[k])}") for k in ("medio", "desvio"))
    return (f"Em {n(l['sessoes'])} {'sessão' if l['sessoes'] == 1 else 'sessões'}, este contrato cotou entre {n(l['minimo'], 2)} e {n(l['maximo'], 2)} €/MWh. O OMIE "
            f"ficou em **{n(l['real'], 2)} €/MWh**: em média, o mercado esteve {media} do que veio a acontecer. Na última "
            f"sessão antes da entrega ({l['ultima']:%d/%m/%Y}) valia **{n(l['final'], 2)} €/MWh**, {ultima} do que o OMIE deu.")
