"""
carteira_dados.py — a carteira do dia X ao dia Y, para a aba «Carteira» do Dashboard Trading
==========================================================================================
Quem entrou e quem saiu da carteira de eletricidade, em CPEs e em GWh/ano de consumo anual. Escreve os dados o
`carteira_dados.py` do projeto «Compra OMIE», a partir da base de dados da EGASI:
  carteira/dados/*   em claro — só existe no computador de quem gera os dados
  carteira/pub/*.bin cifrado — é o que vai para o git e para o servidor; abre-se
                     com a palavra-passe do Dashboard Trading

Tudo o que muda a carteira é um movimento de um CPE num dia, com kWh/ano e sinal: E entrou, S saiu, R a EGASI reviu o
consumo anual de quem ficou. A carteira no fim de um dia é a soma dos movimentos até esse dia. Um intervalo vai do início do
primeiro dia ao fim do último, por isso: início + entradas − saídas + revisões = fim, sempre.

Sem dependências do Streamlit: testa-se sozinho (scripts/teste_carteira.py).
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

import clientes_dados as CD
from trading_dados import n

RAIZ = Path(__file__).resolve().parent.parent / "carteira"
UM_DIA = pd.Timedelta(days=1)
TIPOS = {"E": "Entradas", "S": "Saídas", "R": "Revisões do consumo"}
_TEXTO = ("cpe", "cliente", "nivel", "agente", "concelho", "estado")


# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------
def origem(raiz: Path = RAIZ) -> str | None:
    """'claro', 'cifrado' ou None (ainda não há dados)."""
    if (raiz / "dados" / "movimentos.csv").exists():
        return "claro"
    return "cifrado" if any((raiz / "pub").glob("*.bin")) else None


def assinatura(raiz: Path = RAIZ) -> str:
    pasta = raiz / ("dados" if origem(raiz) == "claro" else "pub")
    return "|".join(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in sorted(pasta.glob("*")))


def ler(palavra: str = "", raiz: Path = RAIZ) -> dict[str, str]:
    """TD.PalavraErrada se for cifrado e a palavra-passe não abrir."""
    return CD.ler_claro(raiz) if origem(raiz) == "claro" else CD.ler_cifrado(palavra, raiz)


def quadros(textos: dict[str, str]) -> dict:
    """Os textos -> {'mov': um movimento por linha, já com o cliente, o nível e o agente; 'previstas'; 'conferencia'; 'meta'}."""
    def csv(nome, **kw):
        texto = textos.get(nome, "")
        return pd.read_csv(io.StringIO(texto), **kw) if texto.strip() else pd.DataFrame()

    pontos = csv("pontos.csv", dtype="string")
    mov, previstas = csv("movimentos.csv", parse_dates=["dia"], dtype={"cpe": "string", "motivo": "string"}), \
        csv("previstas.csv", parse_dates=["dia"], dtype={"cpe": "string"})
    if not mov.empty:
        pontos = pontos.fillna("—")
        mov = mov.merge(pontos, on="cpe", how="left").sort_values(["dia", "cpe"], kind="stable", ignore_index=True)
        previstas = previstas.merge(pontos, on="cpe", how="left")
        for q in (mov, previstas):
            for c in _TEXTO:                    # poucos valores repetidos milhares de vezes: em categorias ocupam muito menos
                q[c] = q[c].fillna("—").astype("category")
        mov["motivo"] = mov["motivo"].fillna("")
        mov["aproximado"] = mov["aproximado"].astype(bool)
    return {"mov": mov, "previstas": previstas, "conferencia": csv("conferencia.csv", parse_dates=["dia"]),
            "meta": json.loads(textos.get("meta.json") or "{}")}


def filtrar(q: dict, niveis=(), agentes=()) -> dict:
    """Só os CPEs desses níveis de tensão e desses agentes (vazio = todos)."""
    def so(df):
        if df.empty:
            return df
        fica = pd.Series(True, index=df.index)
        if niveis:
            fica &= df["nivel"].isin(niveis)
        if agentes:
            fica &= df["agente"].isin(agentes)
        return df[fica]
    return {**q, "mov": so(q["mov"]), "previstas": so(q["previstas"])}


# ---------------------------------------------------------------------------
# Contas
# ---------------------------------------------------------------------------
def do_periodo(mov: pd.DataFrame, ini: pd.Timestamp, fim: pd.Timestamp) -> pd.DataFrame:
    """Os movimentos de `ini` a `fim`, os dois incluídos."""
    return mov[(mov["dia"] >= ini) & (mov["dia"] <= fim)]


def ate(mov: pd.DataFrame, dia: pd.Timestamp) -> tuple[int, float]:
    """(CPEs, kWh/ano) da carteira no fim de `dia`."""
    m = mov[mov["dia"] <= dia]
    return int((m["tipo"] == "E").sum() - (m["tipo"] == "S").sum()), float(m["kwh"].sum())


def resumo(mov: pd.DataFrame, ini: pd.Timestamp, fim: pd.Timestamp) -> dict:
    """{'inicio', 'E', 'S', 'R', 'fim': (CPEs, kWh/ano)}; as saídas são negativas em kWh."""
    p = do_periodo(mov, ini, fim)
    r = {"inicio": ate(mov, ini - UM_DIA), "fim": ate(mov, fim)}
    for t in TIPOS:
        x = p[p["tipo"] == t]
        r[t] = (x["cpe"].nunique() if t == "R" else len(x), float(x["kwh"].sum()))
    return r


def por_dia(mov: pd.DataFrame, ini: pd.Timestamp, fim: pd.Timestamp) -> pd.DataFrame:
    """A carteira no fim de cada dia, da véspera de `ini` a `fim`: colunas 'cpes' e 'gwh'."""
    m = mov[mov["dia"] <= fim]
    x = pd.DataFrame({"dia": m["dia"], "gwh": m["kwh"] / 1e6, "cpes": m["tipo"].map({"E": 1, "S": -1, "R": 0}).astype(int)})
    x = x.groupby("dia").sum().cumsum()
    dias = pd.date_range(ini - UM_DIA, fim, name="dia")
    x = x.reindex(x.index.union(dias)).ffill().fillna(0).loc[dias]
    return x.assign(cpes=x["cpes"].astype(int))


def _chave(dia: pd.Series, grao: str) -> pd.Series:
    """O dia, a segunda-feira da semana ou o dia 1 do mês, como nas outras abas (trading_dados.agregar)."""
    if grao == "Semana":
        return dia - pd.to_timedelta(dia.dt.dayofweek, unit="D")
    return dia.dt.to_period("M").dt.start_time if grao == "Mês" else dia


def _medir(m: pd.DataFrame, por, medida: str) -> pd.DataFrame:
    """Uma linha por grupo e uma coluna por tipo, em GWh/ano ou em CPEs; as saídas negativas."""
    if medida == "CPEs":
        x = m.groupby([por, "tipo"], observed=True)["cpe"].nunique().unstack(fill_value=0).astype(float)
        if "S" in x:
            x["S"] = -x["S"]
    else:
        x = (m.groupby([por, "tipo"], observed=True)["kwh"].sum() / 1e6).unstack(fill_value=0.0)
    return x.reindex(columns=list(TIPOS), fill_value=0.0)


def agregar(mov: pd.DataFrame, ini: pd.Timestamp, fim: pd.Timestamp, grao: str, medida: str = "GWh/ano") -> pd.DataFrame:
    """As entradas, saídas e revisões por dia, semana ou mês: colunas E, S e R, com todas as datas do intervalo."""
    p = do_periodo(mov, ini, fim)
    todas = _chave(pd.Series(pd.date_range(ini, fim)), grao).drop_duplicates()
    x = _medir(p, _chave(p["dia"], grao).rename("dia"), medida)
    return x.reindex(todas, fill_value=0.0).rename_axis("dia")


def grupos(mov: pd.DataFrame, ini: pd.Timestamp, fim: pd.Timestamp, coluna: str) -> pd.DataFrame:
    """Uma linha por agente, nível…, do que mais desceu para o que mais subiu: a carteira no início e no fim e o que mudou, em
    GWh/ano e em CPEs."""
    p = do_periodo(mov, ini, fim)
    gwh, cpes = _medir(p, coluna, "GWh/ano"), _medir(p, coluna, "CPEs")
    m = mov.assign(n=mov["tipo"].map({"E": 1, "S": -1, "R": 0}).astype(int))
    antes = m[m["dia"] < ini].groupby(coluna, observed=True)[["kwh", "n"]].sum()
    depois = m[m["dia"] <= fim].groupby(coluna, observed=True)[["kwh", "n"]].sum()
    t = pd.DataFrame(index=pd.Index([str(x) for x in depois.index], name=coluna))
    como = lambda s: s.rename(index=str).reindex(t.index, fill_value=0)
    t["inicio"], t["entradas"], t["saidas"], t["revisoes"] = como(antes["kwh"]) / 1e6, como(gwh["E"]), como(gwh["S"]), como(gwh["R"])
    t["fim"], t["variacao"] = como(depois["kwh"]) / 1e6, (como(depois["kwh"]) - como(antes["kwh"])) / 1e6
    t["cpes_inicio"], t["cpes_e"], t["cpes_s"], t["cpes_fim"] = (como(x).astype(int) for x in (antes["n"], cpes["E"], -cpes["S"], depois["n"]))
    vazio = (t[["cpes_inicio", "cpes_e", "cpes_s", "cpes_fim"]] == 0).all(axis=1)        # já não tinham ninguém e não mexeram
    return t[~vazio].sort_values("variacao").reset_index()


def motivos(mov: pd.DataFrame, ini: pd.Timestamp, fim: pd.Timestamp) -> pd.DataFrame:
    """As saídas por motivo, da maior para a menor: motivo, cpes, gwh (positivo)."""
    p = do_periodo(mov, ini, fim)
    p = p[p["tipo"] == "S"]
    t = p.groupby("motivo").agg(cpes=("cpe", "size"), gwh=("kwh", lambda s: -s.sum() / 1e6))
    return t.sort_values("gwh", ascending=False).reset_index()


def quem(mov: pd.DataFrame, ini: pd.Timestamp, fim: pd.Timestamp, tipo: str, por_cpe: bool = False) -> pd.DataFrame:
    """Quem entrou ('E'), saiu ('S') ou teve o consumo revisto ('R'), do maior para o menor. Por CPE, uma linha por
    movimento; por cliente, os CPEs dele juntos, com o primeiro e o último dia."""
    p = do_periodo(mov, ini, fim)
    p = p[p["tipo"] == tipo]
    p = p.assign(mwh=p["kwh"] / 1e3, dia_aprox=p["aproximado"].map({True: "dia aproximado", False: ""}))
    for c in ("cpe", "cliente", "nivel", "agente", "concelho"):
        p[c] = p[c].astype(str)
    if not por_cpe:
        sem = p["cliente"] == "por identificar"                 # não são todos o mesmo cliente: cada um fica na sua linha
        varios = lambda s: ", ".join(sorted(set(s)))
        p = p.assign(quem=p["cliente"].where(~sem, p["cpe"])).groupby("quem").agg(
            cliente=("cliente", "first"), cpes=("cpe", "nunique"), mwh=("mwh", "sum"), dia=("dia", "min"), ultimo=("dia", "max"),
            nivel=("nivel", varios), agente=("agente", varios), motivo=("motivo", varios), dia_aprox=("dia_aprox", "max"),
        ).reset_index(drop=True)
    return p.assign(ordem=p["mwh"].abs()).sort_values(["ordem", "cliente"], ascending=[False, True]).drop(columns="ordem").reset_index(drop=True)


def gwh(kwh: float, sinal: bool = False) -> str:
    """kWh/ano por extenso, em GWh/ano: uma casa a partir de 10, duas abaixo."""
    v = kwh / 1e6
    return n(v, 1 if abs(v) >= 9.95 else 2, sinal)


def cpes(quantos: int) -> str:
    return f"{n(quantos)} CPE" + ("" if quantos == 1 else "s")


def _pct(parte: float, todo: float) -> str:
    return f"{n(100 * parte / todo)} %" if todo else "—"


def conclusoes(q: dict, ini: pd.Timestamp, fim: pd.Timestamp) -> list[tuple[str, str]]:
    """[(tipo, frase)] sobre o intervalo; tipo: 'atencao', 'bom' ou 'info', como nas outras abas."""
    mov, r = q["mov"], resumo(q["mov"], ini, fim)
    (n0, k0), (n1, k1) = r["inicio"], r["fim"]
    saida: list[tuple[str, str]] = []
    if not (n0 or n1 or r["E"][0]):
        return [("info", "Não há clientes nesta seleção.")]
    muda = k1 - k0
    if muda or n0 != n1:
        frase = (f"**A carteira {'cresceu' if muda > 0 else 'encolheu'}:** de {gwh(k0)} para {gwh(k1)} GWh/ano ({gwh(muda, True)}"
                 + (f"; {n(100 * muda / k0, 0, True)} %" if k0 else "") + f") e de {n(n0)} para {cpes(n1)}.")
    else:
        frase = f"**A carteira ficou igual:** {gwh(k1)} GWh/ano e {cpes(n1)}."
    saida.append(("bom" if muda > 0 else "atencao" if k0 and muda / k0 < -0.02 else "info", frase))
    if r["E"][0] or r["S"][0]:
        saida.append(("info", f"**Entradas:** {cpes(r['E'][0])}, {gwh(r['E'][1])} GWh/ano. **Saídas:** {cpes(r['S'][0])}, "
                              f"{gwh(-r['S'][1])} GWh/ano."))
    if r["R"][0] and abs(r["R"][1]) >= max(0.002 * k0, 5e4):
        saida.append(("info", f"**A EGASI mudou o consumo anual de {cpes(r['R'][0])} que já cá estavam:** {gwh(r['R'][1], True)} GWh/ano "
                              f"sem ninguém entrar nem sair."))
    if r["S"][0] >= 5:
        s = quem(mov, ini, fim, "S")
        acumulado = s["mwh"].cumsum() / s["mwh"].sum()
        metade = int((acumulado < 0.5).sum()) + 1
        saida.append(("atencao" if metade <= 10 and len(s) >= 20 else "info",
                      f"**{'Um cliente faz' if metade == 1 else f'{metade} clientes fazem'} metade do consumo que saiu** ({n(len(s))} "
                      f"clientes no total). Os maiores: "
                      + ", ".join(f"{x.cliente} ({n(-x.mwh)} MWh/ano)" for x in s.head(3).itertuples()) + "."))
        m = motivos(mov, ini, fim)
        saida.append(("info", f"**Motivo mais frequente das saídas:** {m['motivo'][0][:1].lower() + m['motivo'][0][1:]}, com "
                              f"{_pct(m['gwh'][0], m['gwh'].sum())} do consumo que saiu ({cpes(m['cpes'][0])})."))
    g = grupos(mov, ini, fim, "agente")
    if len(g) > 1 and muda:
        pior, melhor = g.iloc[0], g.iloc[-1]
        partes = [f"{quem_} ({gwh(x['variacao'] * 1e6, True)} GWh/ano, de {gwh(x['inicio'] * 1e6)} para {gwh(x['fim'] * 1e6)})"
                  for quem_, x, vale in ((f"quem mais desceu foi {pior['agente']}", pior, pior["variacao"] < 0),
                                         (f"quem mais subiu foi {melhor['agente']}", melhor, melhor["variacao"] > 0)) if vale]
        if partes:
            saida.append(("info", "**Por agente:** " + "; ".join(partes) + "."))
    marcadas = q["previstas"]
    if not marcadas.empty and str(fim.date()) >= q["meta"].get("ate", ""):
        e, s = marcadas[marcadas["tipo"] == "E"], marcadas[marcadas["tipo"] == "S"]
        saida.append(("info", f"**Já marcado:** {cpes(len(s))} a sair ({gwh(s['kwh'].sum())} GWh/ano) e {cpes(len(e))} com contrato, à "
                              f"espera de entrar ({gwh(e['kwh'].sum())}). Contando com todos, a carteira ficaria em "
                              f"{gwh(k1 + e['kwh'].sum() - s['kwh'].sum())} GWh/ano."))
    return saida


def conferir(q: dict, ini: pd.Timestamp, fim: pd.Timestamp) -> dict | None:
    """A reconstrução contra as listas da EGASI: a última do intervalo e a maior diferença nele. None se não houver nenhuma."""
    c = q["conferencia"]
    c = c[(c["dia"] >= ini) & (c["dia"] <= fim)] if not c.empty else c
    if c.empty:
        return None
    u = c.iloc[-1]
    return {"dias": len(c), "dia": u["dia"], "lista": (int(u["lista_cpes"]), float(u["lista_kwh"])), "nos": (int(u["cpes"]), float(u["kwh"])),
            "max_cpes": int((c["cpes"] - c["lista_cpes"]).abs().max()), "max_kwh": float((c["kwh"] - c["lista_kwh"]).abs().max())}
