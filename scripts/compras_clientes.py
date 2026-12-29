"""
compras_clientes.py — as sub-abas de cada compra, dentro da aba «Compras» do Dashboard Trading
==============================================================================================
Escolhe-se uma compra e vê-se:
  Conclusões       de onde vem o valor dela, o que confirmar e, depois de consumida, quem causou o desvio
  Clientes e CPEs  quem consome menos e quem consome mais, por cliente ou por CPE
  Um cliente       o consumo dele por dia e a curva hora a hora
Chama-as o trading_tab.py, já com a palavra-passe aceite. As contas estão no clientes_dados.py.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import clientes_dados as CD
import trading_dados as TD
from trading_dados import n

SUB_ABAS = ["Conclusões", "Clientes e CPEs", "Um cliente"]
_DIAS = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]
_BARRAS = 12
_ICONE = {"confirmar": "atencao", "saber": "info"}       # os tipos da revisão -> os níveis do dashboard


def _preparar(textos: dict) -> dict:
    q = CD.quadros(textos)
    q["persistencia"] = CD.persistencia(q) if not q["consumo"].empty else {}
    return q


@st.cache_data(show_spinner="A carregar o consumo dos clientes…")
def _claro(assinatura: str) -> dict:
    return _preparar(CD.ler_claro())


@st.cache_data(show_spinner="A abrir o consumo dos clientes…")
def _cifrado(assinatura: str, palavra: str) -> dict:
    return _preparar(CD.ler_cifrado(palavra))


def _obter() -> tuple[dict | None, str]:
    """-> (os dados, ou None e porquê)"""
    origem = CD.origem()
    if origem is None:
        return None, "Ainda não há dados do consumo por cliente neste servidor."
    if origem == "claro":
        q = _claro(CD.assinatura())
    else:
        try:
            q = _cifrado(CD.assinatura(), st.session_state.get("trading_palavra") or "")
        except TD.PalavraErrada:
            return None, "Os dados do consumo por cliente não abriram com esta palavra-passe."
    if q["consumo"].empty or q["compras"].empty:
        return None, "Ainda não há compras com curvas para mostrar."
    return q, ""


def _nome(q: dict, compra: pd.Timestamp) -> str:
    c = q["compras"].loc[compra]
    return f"{_DIAS[compra.weekday()]}, {compra:%d/%m/%Y} · curvas de {c['curvas']:%d/%m}" + ("" if c["feita"] else " · por fazer")


def _escolher(q: dict, onde: str, col) -> pd.Timestamp:
    """A compra, a mesma nas três sub-abas: mudar numa muda nas outras. Por omissão, a última que se fez."""
    lista = list(q["compras"].index)[::-1]
    if st.session_state.get("cmp_compra") not in lista:
        st.session_state["cmp_compra"] = next((c for c in lista if q["compras"].at[c, "feita"]), lista[0])
    chave = f"cmp_compra_{onde}"
    st.session_state[chave] = st.session_state["cmp_compra"]

    def mudou():
        st.session_state["cmp_compra"] = st.session_state[chave]
    return col.selectbox("Compra", lista, format_func=lambda c: _nome(q, c), key=chave, on_change=mudou,
                         help="O dia comprado e o dia de onde vieram as curvas. As compras por fazer aparecem quando já há curvas "
                              "para elas. O período escolhido no topo do dashboard não muda estas sub-abas.")


def _antes(q: dict, curvas: pd.Timestamp) -> pd.Timestamp | None:
    """O dia com que se comparam as curvas da compra: o mesmo da semana anterior, sem feriados."""
    a = q["dias"]["compara"].get(curvas)
    return a if pd.notna(a) else None


def _ativos(q: dict) -> pd.Index:
    f = q["cpes"]
    return f.index[f["estado"] == "Ativo"] if (f["estado"] == "Ativo").any() else f.index


def _dos_dias(per: pd.DataFrame, d: pd.DataFrame, dia: pd.Timestamp) -> dict:
    """O que a REN mediu e o que se ofereceu nesse dia; None no que ainda não há."""
    x, p = d[d["dia"] == dia], per[per["dia"] == dia]
    oferta = p["oferta_mwh"].sum(min_count=1) if len(p) else None
    return {"qv": float(x["qv"].iloc[0]) if len(x) else None, "pos": float(x["pos"].iloc[0]) if len(x) else None,
            "oferta": float(oferta) if oferta is not None and pd.notna(oferta) and oferta > 0 else None}


# ---------------------------------------------------------------------------
# Conclusões
# ---------------------------------------------------------------------------
def _conclusoes(q: dict, per: pd.DataFrame, d: pd.DataFrame, TT) -> None:
    c1, _ = st.columns([1.6, 2])
    compra = _escolher(q, "conc", c1)
    curvas = q["compras"].at[compra, "curvas"]
    rev = q["revisoes"].get(compra)
    if rev and pd.Timestamp(rev.get("dia")) != curvas:       # refez-se a compra com outro dia: a revisão guardada já não é dela
        rev = None
    base, feito = _dos_dias(per, d, curvas), _dos_dias(per, d, compra)
    mwh = lambda v: f"{n(v, 1)} MWh" if v is not None else "—"
    inserido = feito["oferta"]
    m1, m2, m3, m4 = st.columns(4)
    TT._metrica(m1, f"Consumo verificado a {curvas:%d/%m}", mwh(base["qv"]), ajuda="Medido pela REN no dia de onde vieram as curvas. É com ele que a compra se compara, não com o que se comprou nesse dia.")
    valor = inserido if inserido is not None else feito["pos"] if feito["pos"] is not None else (rev or {}).get("compra_es")
    if inserido is None and feito["pos"] is None:
        titulo, ajuda = "Compra calculada", "Sem as margens do arredondamento. A oferta enviada aparece depois das 13:30 do dia seguinte."
    else:
        titulo, ajuda = ("Oferta enviada", "O que foi para o OMIE.") if inserido is not None else ("Compra (posição final)", "A posição na REN.")
    dif = 100 * (valor - base["qv"]) / base["qv"] if valor and base["qv"] else None
    m2.metric(titulo, mwh(valor or None), delta=f"{n(dif, 1, True)} %".replace("−", "-") if dif is not None else None, delta_color="off", help=ajuda)
    TT._metrica(m3, f"Consumo verificado a {compra:%d/%m}", mwh(feito["qv"]), ajuda="Aparece uns três dias depois.")
    desvio = feito["pos"] - feito["qv"] if feito["qv"] else None
    m4.metric("Desvio dessa compra", f"{n(desvio, 1, True)} MWh" if desvio is not None else "—", delta_color="off",
              delta=f"{n(100 * desvio / feito['qv'], 1, True)} %".replace("−", "-") if desvio is not None else None,
              help="Positivo: comprou-se a mais.")

    antes, ativos = _antes(q, curvas), _ativos(q)
    x = CD.comparar(q, curvas, antes, False, ativos) if antes is not None else pd.DataFrame()
    linhas = CD.partes(rev, inserido)
    c1, c2 = st.columns([1, 1.5]) if linhas else (None, st.container())
    if linhas:
        with c1:
            st.markdown("##### De onde vem o valor da compra")
            st.dataframe(pd.DataFrame({"": [a for a, _ in linhas],
                                       "MWh": [n(v, 1, 0 < i < len(linhas) - 1) for i, (_, v) in enumerate(linhas)]}),
                         hide_index=True, **TT._LARGO, column_config={"MWh": st.column_config.TextColumn(width="small")})
            if rev.get("carteira_de"):
                st.caption(f"Não havia a compra de {curvas:%d/%m} guardada: a carteira é a de {pd.Timestamp(rev['carteira_de']):%d/%m}. "
                           "Quem entrou ou saiu entre as duas datas está na linha das perdas.")
    with c2:
        st.markdown("##### Antes de comprar")
        for c in (rev or {}).get("conclusoes", []):
            efeito = f" Se for assim: **{n(c['efeito'], 1, True)} MWh**." if c.get("efeito") else ""
            st.markdown(f"{TT.ICONE[_ICONE.get(c['tipo'], 'info')]} **{c['titulo']}.** {c['texto']}{efeito}")
            if c.get("quem"):
                with st.expander("Ver quais" + (f" (os {len(c['quem'])} maiores de {c['quantos']})" if len(c["quem"]) < c["quantos"] else "")):
                    st.dataframe(pd.DataFrame([{"Cliente": k["nome"], "Na compra (MWh)": round(k["compra"], 2), "Se fechado (MWh)": round(k["se_parado"], 2)}
                                               for k in c["quem"]]), hide_index=True, **TT._LARGO)
        for nivel, texto in CD.conclusoes(x, curvas, antes, q, com_revisao=bool(rev)) if len(x) else []:
            st.markdown(f"{TT.ICONE[nivel]} {texto}")
        if not rev and not len(x):
            st.caption("Não há curvas de uma semana antes para comparar.")
        if rev:
            st.caption(f"As primeiras são as da página da revisão, vista a {rev.get('vista', '—')}.")
        elif q["compras"].at[compra, "feita"]:
            st.caption("Desta compra não há as conclusões da revisão: só se guardam desde 28/12/2026.")
        else:
            st.caption("Ainda por fazer: o resto das conclusões aparece na página da revisão, quando abrires a compra.")

        if len(x):
            st.caption(f"Nas frases que comparam {antes:%d/%m} com {curvas:%d/%m}, os MWh são os do contador (sem perdas) e só dos CPEs que "
                       "hoje estão ativos e têm curvas nos dois dias: por isso são menos do que o consumo verificado. "
                       + CD.nota_persistencia(q))

    st.markdown("##### Depois de consumido")
    if compra not in q["consumo"].columns:
        st.caption(f"Ainda não há as curvas de {compra:%d/%m}. Chegam quando uma compra seguinte as pedir à EGASI.")
        return
    for nivel, texto in CD.depois(CD.comparar(q, compra, curvas, False, ativos), compra, curvas, q):
        st.markdown(f"{TT.ICONE[nivel]} {texto}")
    st.caption("Só com os CPEs que hoje estão ativos e que têm curvas nos dois dias. Cada um está na sub-aba «Clientes e CPEs», em "
               "«O que consumiram no dia». Quem estava no Excel das férias foi comprado com outras curvas, e aqui aparece na mesma.")


# ---------------------------------------------------------------------------
# Clientes e CPEs
# ---------------------------------------------------------------------------
def _barras(x: pd.DataFrame, cor: str, TT) -> go.Figure:
    """Barras deitadas, a maior em cima; o nome completo, o antes e o agora ao passar o rato."""
    x = x.iloc[::-1]
    curto = [c if len(c) <= 34 else c[:33] + "…" for c in x["rotulo"]]
    fig = go.Figure(go.Bar(
        x=x["dif"], y=list(range(len(x))), orientation="h", marker=dict(color=cor, line=dict(color=TT.COR["fundo"], width=1)),
        text=[n(v, 2, True) for v in x["dif"]], textposition="outside", cliponaxis=False, textfont=dict(color=TT.COR["tinta2"]),
        customdata=list(zip(x["rotulo"], x["antes"], x["agora"], [n(p, 0, True) if pd.notna(p) else "—" for p in x["pct"]])),
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]:,.2f} → %{customdata[2]:,.2f} MWh (%{customdata[3]} %)<extra></extra>"))
    fig = TT._fig(fig, 60 + 27 * len(x), legenda=False, unificado=False)
    fig.update_yaxes(tickvals=list(range(len(x))), ticktext=curto, showgrid=False, zeroline=False)
    pior = float(x["dif"].abs().max()) or 1.0           # folga para o valor escrito na ponta da barra
    fig.update_xaxes(showgrid=True, gridcolor=TT.COR["grelha"], title_text="MWh",
                     range=[-1.25 * pior, 0] if x["dif"].iloc[-1] < 0 else [0, 1.25 * pior])
    return fig


def _clientes(q: dict, TT) -> None:
    f = q["cpes"]
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.6, 1.7, 0.8])
        compra = _escolher(q, "quem", c1)
        curvas = q["compras"].at[compra, "curvas"]
        antes, tem_dia = _antes(q, curvas), compra in q["consumo"].columns
        modos = [m for m, ha in ((f"Curvas da compra face a {antes:%d/%m}" if antes is not None else "", antes is not None),
                                 (f"O que consumiram no dia ({compra:%d/%m})", tem_dia)) if ha]
        if not modos:
            st.info("Não há curvas de outro dia para comparar com as desta compra.")
            return
        modo = c2.radio("Comparar", modos, key=f"cmp_modo_{compra:%Y%m%d}",
                        help="A primeira diz quem já vinha a mudar quando se comprou. A segunda, quem gastou no dia comprado diferente do dia que a compra copiou.")
        no_dia = modo.startswith("O que")
        por_cpe = c3.radio("Ver por", ["Cliente", "CPE"], key="cmp_por") == "CPE"
        c4, c5, c6, c7 = st.columns([1.2, 1, 1.4, 1.4])
        estados = c4.multiselect("Estado hoje", sorted(f["estado"].unique()), default=[e for e in ["Ativo"] if (f["estado"] == e).any()],
                                 key="cmp_estado", placeholder="Todos")
        niveis = c5.multiselect("Nível de tensão", sorted(f["nivel"].unique()), key="cmp_nivel", placeholder="Todos")
        agentes = c6.multiselect("Agente", sorted(f["agente"].unique()), key="cmp_agente", placeholder="Todos")
        procura = c7.text_input("Procurar cliente ou CPE", key="cmp_procura").strip().lower()
    for coluna, escolha in (("estado", estados), ("nivel", niveis), ("agente", agentes)):
        if escolha:
            f = f[f[coluna].isin(escolha)]
    if procura:
        f = f[f["cliente"].str.lower().str.contains(procura, regex=False) | f.index.str.lower().str.contains(procura, regex=False)]
    dia, ref = (compra, curvas) if no_dia else (curvas, antes)
    x = CD.comparar(q, dia, ref, por_cpe, f.index)
    if x.empty:
        st.warning("Nenhum cliente com estes filtros tem curvas nos dois dias.")
        return
    x["rotulo"] = x["cliente"] + " · " + x["cpe"].str[-8:] if por_cpe else x["cliente"]
    st.caption(f"{ref:%d/%m} → {dia:%d/%m} · energia no contador, sem perdas · {int(x['n_cpes'].sum())} CPEs com curvas nos dois dias · "
               f"dados de {q['meta'].get('gerado', '—')}")
    t = CD.total(x)
    m1, m2, m3, m4 = st.columns(4)
    TT._metrica(m1, f"{ref:%d/%m}" + (" (o que a compra copiou)" if no_dia else " (semana anterior)"), f"{n(t['antes'], 1)} MWh")
    # o Streamlit só vê que desceu se o sinal for um «-» simples; sem cor, porque descer não é bom nem mau
    m2.metric(f"{dia:%d/%m}" + ("" if no_dia else " (o que a compra copia)"), f"{n(t['agora'], 1)} MWh", delta_color="off",
              delta=f"{n(t['pct'], 1, True)} %".replace("−", "-") if t["pct"] is not None else None)
    quem = "CPEs" if por_cpe else "clientes"
    TT._metrica(m3, "Consomem menos", f"{n(t['descem'], 1)} MWh", ajuda=f"{t['n_descem']} {quem}")
    TT._metrica(m4, "Consomem mais", f"{n(t['sobem'], 1, True)} MWh", ajuda=f"{t['n_sobem']} {quem}")
    desce, sobe = x[x["dif"] < 0].head(_BARRAS), x[x["dif"] > 0].iloc[::-1].head(_BARRAS)
    c1, c2 = st.columns(2)
    for col, quadro, titulo, cor, chave in (
            (c1, desce, f"Gastaram menos do que a {ref:%d/%m}" if no_dia else "Quem mais desceu", TT.COR["exc" if no_dia else "consumo"], "cmp_desce"),
            (c2, sobe, f"Gastaram mais do que a {ref:%d/%m}" if no_dia else "Quem mais subiu", TT.COR["dfc" if no_dia else "consumo"], "cmp_sobe")):
        with col:
            st.markdown(f"##### {titulo}")
            if quadro.empty:
                st.caption("Ninguém.")
            else:
                TT._mostra(_barras(quadro, cor, TT), chave)
    st.markdown("##### Todos")
    st.caption("Por ordem de quem mais desceu; carrega no título de uma coluna para mudar a ordem. A média é a dos quatro "
               f"dias iguais da semana antes de {dia:%d/%m}, sem feriados nem festas.")
    TT._tabela(x, {"cliente": ("Cliente", "texto"), **({"cpe": ("CPE", "texto")} if por_cpe else {"n_cpes": ("CPEs", 0)}),
                   "nivel": ("Nível", "texto"), "agente": ("Agente", "texto"), "antes": (f"{ref:%d/%m} (MWh)", 3),
                   "agora": (f"{dia:%d/%m} (MWh)", 3), "dif": ("Diferença (MWh)", 3), "pct": ("Diferença (%)", 0),
                   "media": ("Média 4 semanas (MWh)", 3), "pct_media": ("Face à média (%)", 0)},
               "cmp_tabela", 420, f"clientes_compra_{compra:%Y-%m-%d}.csv")


# ---------------------------------------------------------------------------
# Um cliente
# ---------------------------------------------------------------------------
def _um_cliente(q: dict, TT) -> None:
    c0, c1, c2 = st.columns([1.6, 0.7, 1.8])
    compra = _escolher(q, "um", c0)
    curvas = q["compras"].at[compra, "curvas"]
    por_cpe = c1.radio("Ver por", ["Cliente", "CPE"], horizontal=True, key="cmp_um_por") == "CPE"
    dias = [d for d in (_antes(q, curvas), curvas, compra if compra in q["consumo"].columns else None) if d is not None]
    # por ordem de quem mais desceu até às curvas da compra; sem semana anterior, todos os que têm curvas nesse dia
    x = CD.comparar(q, curvas, dias[0] if dias[0] != curvas else curvas, por_cpe)
    if x.empty:
        st.info("Não há curvas dos clientes para esta compra.")
        return
    x["rotulo"] = x["cliente"] + " · " + x["cpe"] if por_cpe else x["cliente"]
    nome = c2.selectbox("CPE" if por_cpe else "Cliente", list(x["rotulo"]), key=f"cmp_um_{por_cpe}",
                        help="Escreve para procurar. Por ordem de quem mais desceu.")
    cpes = x[x["rotulo"] == nome].iloc[0]["cpe"].split(", ")
    f = q["cpes"].loc[cpes]
    st.caption(f"{len(cpes)} CPE{'s' if len(cpes) > 1 else ''} · {', '.join(sorted(f['nivel'].unique()))} · agente: {', '.join(sorted(f['agente'].unique()))} · "
               f"{', '.join(sorted(f['estado'].unique()))}")
    h = CD.historico(q, cpes)
    cols = st.columns(4)
    nomes = {curvas: "o que a compra copia"}
    nomes.setdefault(dias[0], "semana anterior")
    nomes.setdefault(compra, "o dia comprado")
    for col, dd in zip(cols, dias):
        TT._metrica(col, f"{dd:%d/%m} ({nomes[dd]})", f"{n(h.at[dd, 'mwh'], 2)} MWh" if dd in h.index else "—")
    c1, c2 = st.columns(2)
    with c1:
        inteiros = h[h["cpes"] == h["cpes"].max()]
        fds = inteiros.index.weekday >= 5
        fig = go.Figure([
            TT._barra(inteiros.index[~fds], inteiros["mwh"][~fds], "Dias úteis", TT.COR["consumo"], "MWh", 2),
            TT._barra(inteiros.index[fds], inteiros["mwh"][fds], "Fim de semana", TT.COR["apagado"], "MWh", 2)])
        fig.update_layout(barmode="overlay")
        TT._eixo_tempo(fig, "Dia")
        fig.update_yaxes(title_text="MWh por dia")
        st.markdown("##### Consumo por dia")
        TT._mostra(TT._fig(fig, 320), "cmp_hist")
        st.caption("Faltam os dias que nenhuma compra pediu à EGASI"
                   + (f" e {len(h) - len(inteiros)} em que não vieram os {len(cpes)} CPEs." if len(inteiros) < len(h) else "."))
    with c2:
        st.markdown("##### Curva hora a hora")
        com = [dd for dd in dias if not CD.horas(q, cpes, [dd]).empty]
        if not com:
            st.info(f"Só há a curva hora a hora dos {q['meta'].get('com_horas', '—')} CPEs que mais consomem, nas últimas três semanas.")
        else:
            cor = {curvas: TT.COR["consumo"], compra: TT.COR["compra"]}
            fig = go.Figure([TT._linha(y.index, y[dd], f"{dd:%d/%m} ({nomes[dd]})", cor.get(dd, TT.COR["neutro"]), "MWh", 3)
                             for dd in com for y in [CD.horas(q, cpes, [dd])]])
            fig.update_xaxes(title_text="Hora (de Portugal)", tickvals=list(range(0, 24, 3)))
            fig.update_yaxes(title_text="MWh por hora", rangemode="tozero")
            TT._mostra(TT._fig(fig, 320), "cmp_horas")


def render(subs: list, per: pd.DataFrame, d: pd.DataFrame) -> None:
    """subs: as sub-abas já criadas, pela ordem de SUB_ABAS; per, d: os períodos e os dias da liquidação, sem o filtro do topo."""
    import trading_tab as TT                            # é ele que nos chama

    q, porque = None, ""
    for sub, desenhar in zip(subs, (lambda: _conclusoes(q, per, d, TT), lambda: _clientes(q, TT), lambda: _um_cliente(q, TT))):
        with sub:
            try:
                if q is None and not porque:
                    q, porque = _obter()
                if q is None:
                    st.info(porque)
                else:
                    desenhar()
            except Exception as e:                      # um defeito aqui não pode parar o resto do dashboard
                st.error(f"Esta sub-aba falhou ({type(e).__name__}: {e}). As outras não dependem dela.")
