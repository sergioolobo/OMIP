"""
clientes_dados.py — o consumo de cada cliente, para as sub-abas da aba «Compras» do Dashboard Trading
=================================================================================================
O consumo de cada CPE em cada dia (energia no contador, sem perdas), das curvas
que a compra diária descarrega. Escreve-os o `clientes_dados.py` do projeto
«Compra OMIE»:
  clientes/dados/*   em claro — só existe no computador de quem gera os dados
  clientes/pub/*.bin cifrado — é o que vai para o git e para o servidor; abre-se
                     com a palavra-passe do Dashboard Trading

Só há os dias que alguma compra pediu. Sem dependências do Streamlit: testa-se
sozinho (scripts/teste_clientes.py).
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

import trading_dados as TD
from trading_dados import n

RAIZ = Path(__file__).resolve().parent.parent / "clientes"
SEMANA = pd.Timedelta(days=7)
QUEDA_FECHO = -80.0          # %: abaixo disto diz-se que o cliente pode estar fechado
MINIMO_AVISO = 0.05          # MWh: um cliente mais pequeno do que isto não entra nas conclusões
SEGUIDAS = -10.0             # %: descida mínima em cada uma das duas semanas para «já vinha a descer»


# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------
def origem(raiz: Path = RAIZ) -> str | None:
    """'claro', 'cifrado' ou None (ainda não há dados)."""
    if (raiz / "dados" / "dias.csv").exists():
        return "claro"
    if any((raiz / "pub").glob("*.bin")):
        return "cifrado"
    return None


def assinatura(raiz: Path = RAIZ) -> str:
    pasta = raiz / ("dados" if origem(raiz) == "claro" else "pub")
    return "|".join(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in sorted(pasta.glob("*")))


def ler_claro(raiz: Path = RAIZ) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in (raiz / "dados").glob("*") if p.suffix in (".csv", ".json")}


def ler_cifrado(palavra: str, raiz: Path = RAIZ) -> dict[str, str]:
    """TD.PalavraErrada se a palavra-passe não abrir."""
    chaves: dict = {}
    saida: dict[str, str] = {}
    for caminho in sorted((raiz / "pub").glob("*.bin")):
        saida.update(TD._decifrar(caminho.read_bytes(), palavra, chaves))
    return saida


def quadros(textos: dict[str, str]) -> dict:
    """Os textos -> {'consumo': kWh, uma linha por CPE e uma coluna por dia; 'cpes'; 'dias'; 'horas'; 'meta'}."""
    def csv(texto, **kw):
        return pd.read_csv(io.StringIO(texto), **kw) if texto and texto.strip() else pd.DataFrame()

    meses = [csv(textos[k], index_col="cpe") for k in sorted(textos) if k.startswith("consumo_")]
    consumo = pd.concat(meses, axis=1).astype("float64") if meses else pd.DataFrame()
    if not consumo.empty:
        consumo.columns = pd.to_datetime(consumo.columns)
        consumo = consumo.sort_index(axis=1)
    cpes = csv(textos.get("cpes.csv", ""), dtype={c: "string" for c in ("cpe", "cliente", "nivel", "agente", "estado", "concelho")})
    if not cpes.empty:
        cpes = cpes.set_index("cpe")
        sem_nome = cpes["cliente"].isna() | (cpes["cliente"].str.strip() == "")
        cpes["cliente"] = cpes["cliente"].where(~sem_nome, cpes.index.to_series())
        for c in ("nivel", "agente", "estado", "concelho"):
            cpes[c] = cpes[c].fillna("—").astype(str)
        cpes["cliente"] = cpes["cliente"].astype(str)
    return {"consumo": consumo, "cpes": cpes,
            "dias": csv(textos.get("dias.csv", ""), parse_dates=["dia", "compara"], dtype={"especial": "string"}).pipe(
                lambda d: d.set_index("dia") if not d.empty else d),
            "horas": csv(textos.get("horas.csv", ""), parse_dates=["dia"]),
            "compras": csv(textos.get("compras.csv", ""), parse_dates=["compra", "curvas"]).pipe(
                lambda d: d.set_index("compra") if not d.empty else d),
            "revisoes": {pd.Timestamp(k): v for k, v in json.loads(textos.get("revisoes.json") or "{}").items()},
            "meta": json.loads(textos.get("meta.json") or "{}")}


# ---------------------------------------------------------------------------
# Contas
# ---------------------------------------------------------------------------
def dias_iguais(q: dict, dia: pd.Timestamp, quantos: int = 4) -> list[pd.Timestamp]:
    """Os mesmos dias da semana antes de `dia` que têm curvas e não foram feriado nem festas, do mais recente para trás."""
    d = q["dias"]
    bons = [x for x in d.index if x < dia and x.weekday() == dia.weekday() and pd.isna(d.at[x, "especial"])]
    return sorted(bons, reverse=True)[:quantos]


def comparar(q: dict, dia: pd.Timestamp, antes: pd.Timestamp, por_cpe: bool = False,
             cpes: pd.Index | None = None) -> pd.DataFrame:
    """Uma linha por cliente (ou por CPE) com o consumo dos dois dias, em MWh, por ordem da diferença (quem mais desceu
    primeiro). Só entram os CPEs que têm curvas nos dois dias: senão um cliente que entrou parecia que tinha subido."""
    k = q["consumo"]
    x = pd.DataFrame({"antes": k[antes], "agora": k[dia]}).dropna()
    if cpes is not None:
        x = x[x.index.isin(cpes)]
    iguais = dias_iguais(q, dia)
    # a média é a dos dias que o CPE tiver; e a semana antes da de comparação diz se já vinha a descer
    x["media"] = k.loc[x.index, iguais].mean(axis=1) if iguais else float("nan")
    antes2 = next((d for d in dias_iguais(q, antes, 1)), None)
    x["antes2"] = k.loc[x.index, antes2] if antes2 is not None else float("nan")
    x = x / 1000
    f = q["cpes"].reindex(x.index)
    x["cliente"] = f["cliente"].fillna(x.index.to_series())
    for c in ("nivel", "agente", "estado"):
        x[c] = f[c].fillna("—")
    x["cpe"], x["n_cpes"] = x.index, 1
    if not por_cpe:
        g = x.groupby("cliente", sort=False)
        y = g[["antes", "agora", "media", "antes2"]].sum(min_count=1)
        for c in ("media", "antes2"):                # só com o valor de todos os CPEs do cliente: senão parecia que tinha subido
            y[c] = y[c].where(g[c].count() == g.size())
        textos = ["nivel", "agente", "estado", "cpe"]
        y[textos] = g[textos].first()                # quase todos têm um CPE só: juntar textos um a um só para os outros
        varios = x[x["cliente"].isin(y.index[g.size() > 1])].groupby("cliente", sort=False)
        for c in textos:
            y.loc[list(varios.groups), c] = [", ".join(sorted(set(v))) for _, v in varios[c]] if varios.ngroups else []
        y["n_cpes"] = g.size()
        x = y.reset_index()
    x["dif"] = x["agora"] - x["antes"]
    x["pct"] = (100 * x["dif"] / x["antes"]).where(x["antes"] > 0)
    x["pct_media"] = (100 * (x["agora"] / x["media"] - 1)).where(x["media"] > 0)
    x["pct_antes"] = (100 * (x["antes"] / x["antes2"] - 1)).where(x["antes2"] > 0)
    return x.sort_values("dif").reset_index(drop=True)


def total(x: pd.DataFrame) -> dict:
    a, b = float(x["agora"].sum()), float(x["antes"].sum())
    return {"agora": a, "antes": b, "dif": a - b, "pct": 100 * (a - b) / b if b else None,
            "descem": float(x.loc[x["dif"] < 0, "dif"].sum()), "sobem": float(x.loc[x["dif"] > 0, "dif"].sum()),
            "n_descem": int((x["dif"] < 0).sum()), "n_sobem": int((x["dif"] > 0).sum())}


def persistencia(q: dict) -> dict:
    """Do que já aconteceu: quando um CPE desce de uma semana para a outra, que parte da descida ainda lá está na semana
    a seguir? A compra copia a última semana, por isso é o que ela acerta. {'descida' | 'fecho': {'casos', 'mantem'}}"""
    k, d, casos = q["consumo"], q["dias"], []
    normal = lambda x: x in k.columns and pd.isna(d.at[x, "especial"])
    for dia in k.columns:
        ds = [dia, dia - SEMANA, dia - 2 * SEMANA]
        if all(normal(x) for x in ds):
            x = k[ds].dropna() / 1000
            x.columns = ["depois", "agora", "antes"]
            casos.append(x[(x["antes"] >= MINIMO_AVISO) & (x["agora"] <= (1 + SEGUIDAS / 100) * x["antes"])])
    if not casos:
        return {}
    x, saida = pd.concat(casos), {}
    for nome, g in (("descida", x), ("fecho", x[x["agora"] <= (1 + QUEDA_FECHO / 100) * x["antes"]])):
        if len(g) >= 30:                             # com menos casos do que isto não se diz nada
            antes, agora, depois = g["antes"].sum(), g["agora"].sum(), g["depois"].sum()
            saida[nome] = {"casos": len(g), "mantem": 100 * (antes - depois) / (antes - agora)}
    return saida


def _nomes(s: pd.Series, quantos: int = 4) -> str:
    v = [x.rstrip(".") for x in s.head(quantos)]       # «…, S.A.» já traz o ponto final da frase
    return " e ".join(p for p in (", ".join(v[:-1]), v[-1]) if p) if v else ""


def partes(revisao: dict | None, inserido: float | None = None) -> list[tuple[str, float]]:
    """Do consumo verificado no dia das curvas até à compra, passo a passo, como na página da revisão: [(o quê, MWh)].
    Vazio se a revisão não o tiver. inserido: o que se enviou ao OMIE, se já se souber (daí sai o arredondamento)."""
    p = (revisao or {}).get("partes")
    if not p:
        return []
    dia = pd.Timestamp(revisao["dia"])
    linhas = [(f"Consumo verificado a {dia:%d/%m}", revisao["verificado"])]
    for k, nome in (("ferias", "Clientes de férias"), ("sairam", "CPEs que saíram"), ("entraram", "CPEs que entraram"),
                    ("outro_dia", "CPEs com a curva de outro dia"), ("natal", "Proporção do Natal e do Ano Novo")):
        if k in p and abs(p[k]["mwh"]) >= 0.05:      # as revisões de antes de 29/12/2026 não têm a do Natal
            linhas.append((f"{nome} ({p[k]['cpes']})", p[k]["mwh"]))
    linhas.append(("Perdas, CPEs sem curvas e a 1.ª hora", p["resto"]["mwh"]))
    if inserido is None:
        return linhas + [("Compra calculada, sem as margens", revisao["compra_es"])]
    return linhas + [("Arredondamento (as margens)", inserido - revisao["compra_es"]), ("Oferta enviada", inserido)]


def depois(x: pd.DataFrame, compra: pd.Timestamp, curvas: pd.Timestamp, q: dict) -> list[tuple[str, str]]:
    """O que aconteceu no dia comprado: cada CPE contra a curva que a compra lhe copiou. x = comparar(q, compra, curvas)."""
    if x.empty:
        return []
    t, saida, ddmm = total(x), [], lambda d: d.strftime("%d/%m")
    if t["pct"] is not None:
        saida.append(("info", f"Os mesmos CPEs gastaram **{n(abs(t['pct']), 1)} % {'menos' if t['dif'] < 0 else 'mais'}** a {ddmm(compra)} "
                              f"do que a {ddmm(curvas)}, o dia que a compra copiou: {n(t['antes'], 1)} → {n(t['agora'], 1)} MWh no contador."))
    for lado, soma, nome in ((x[x["dif"] < 0], t["descem"], "gastaram menos (empurram para excesso)"),
                             (x[x["dif"] > 0].iloc[::-1], t["sobem"], "gastaram mais (empurram para defeito)")):
        if abs(soma) > 0.05:
            cinco = lado.head(5)
            saida.append(("atencao", f"**{len(lado)} {nome}**: {n(soma, 1, True)} MWh. Os {len(cinco)} maiores fazem "
                                     f"{n(100 * cinco['dif'].sum() / soma, 0)} %: {_nomes(cinco['cliente'], 5)}."))
    e = q["dias"]["especial"].get(compra)
    if pd.notna(e):
        saida.insert(0, ("info", f"{ddmm(compra)} foi um dia especial ({e})."))
    return saida


def conclusoes(x: pd.DataFrame, dia: pd.Timestamp, antes: pd.Timestamp, q: dict, com_revisao: bool = False) -> list[tuple[str, str]]:
    """O que os números dizem, em frases: [(nível, texto)], com os níveis do resto do dashboard. com_revisao: já se
    mostram as conclusões da revisão, que dizem o total e quem desceu sem os clientes de férias; aqui só o que falta."""
    if x.empty:
        return []
    t, saida, ddmm = total(x), [], lambda d: d.strftime("%d/%m")
    if not com_revisao and t["pct"] is not None:
        sinal = "menos" if t["dif"] < 0 else "mais"
        saida.append(("info", f"A {ddmm(dia)} consumiram **{n(abs(t['pct']), 1)} % {sinal}** do que a {ddmm(antes)}: "
                              f"{n(t['antes'], 1)} → {n(t['agora'], 1)} MWh. Uns desceram {n(-t['descem'], 1)} MWh e outros "
                              f"subiram {n(t['sobem'], 1)}."))
    desce, sobe = x[x["dif"] < 0], x[x["dif"] > 0].iloc[::-1]
    if not com_revisao and t["descem"] < -0.05:
        cinco = desce.head(5)
        saida.append(("atencao", f"Os {len(cinco)} que mais desceram fazem **{n(100 * cinco['dif'].sum() / t['descem'], 0)} % "
                                 f"da descida**: {_nomes(cinco['cliente'], 5)}."))
    fechados = desce[(desce["pct"] <= QUEDA_FECHO) & (desce["antes"] >= MINIMO_AVISO)]
    if not com_revisao and len(fechados):
        saida.append(("alerta", f"**{len(fechados)} podem estar fechados**: gastaram menos de um quinto do que a {ddmm(antes)} "
                                f"({n(fechados['dif'].sum(), 1, True)} MWh). Os maiores: {_nomes(fechados['cliente'])}."))
    seguidos = desce[(desce["pct"] <= SEGUIDAS) & (desce["pct_antes"] <= SEGUIDAS) & (desce["antes"] >= MINIMO_AVISO)]
    if len(seguidos):
        saida.append(("atencao", f"**{len(seguidos)} descem há duas semanas seguidas**, mais de 10 % em cada uma. Os maiores: "
                                 f"{_nomes(seguidos['cliente'])}."))
    if not com_revisao and t["sobem"] > 0.05:
        saida.append(("info", f"Quem mais subiu: {_nomes(sobe['cliente'])}."))
    e = q["dias"]["especial"].get(dia)
    if pd.notna(e):
        saida.insert(0, ("atencao", f"{ddmm(dia)} foi um dia especial ({e}): a descida pode ser só desse dia."))
    return saida


def nota_persistencia(q: dict) -> str:
    """Quanto de uma descida costuma ficar, para ler as conclusões; '' com poucos casos."""
    p = q.get("persistencia", {})
    if "descida" not in p:
        return ""
    return (f"A compra copia a descida toda da última semana, mas nem sempre fica: em {n(p['descida']['casos'])} descidas de mais de 10 % "
            f"de um CPE, {n(p['descida']['mantem'], 0)} % da descida manteve-se na semana seguinte"
            + (f"; nas de mais de 80 %, {n(p['fecho']['mantem'], 0)} %." if "fecho" in p else "."))


def historico(q: dict, cpes: list[str]) -> pd.DataFrame:
    """O consumo por dia desses CPEs, em MWh. Um dia em que falte algum deles fica de fora: não é uma descida."""
    k = q["consumo"]
    x = k.loc[[c for c in cpes if c in k.index]]
    ativos = x.notna().sum()
    soma = x.sum(min_count=1) / 1000
    return pd.DataFrame({"mwh": soma, "cpes": ativos})[ativos > 0]


def horas(q: dict, cpes: list[str], dias: list[pd.Timestamp]) -> pd.DataFrame:
    """A curva hora a hora (MWh) da soma desses CPEs em cada dia: colunas = dias. Vazio se não houver as de todos."""
    h = q["horas"]
    if h.empty or not cpes:
        return pd.DataFrame()
    x = h[h["cpe"].isin(cpes) & h["dia"].isin(dias)]
    if any(x[x["dia"] == d]["cpe"].nunique() < len(cpes) for d in dias):
        return pd.DataFrame()
    colunas = [c for c in h.columns if c.startswith("h")]
    y = (x.groupby("dia")[colunas].sum() / 1000).T
    y.index = range(len(y))
    return y
