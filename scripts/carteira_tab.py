"""
carteira_tab.py — a aba «Carteira» do Dashboard Trading
=======================================================
A carteira de eletricidade do dia X ao dia Y: quanto valia no início e no fim, quem entrou, quem saiu e porquê, por agente,
nível, cliente ou CPE. Tem as suas próprias datas: vai até ao último dia da base da EGASI, e não ao da liquidação da REN.

Chama-a o trading_tab.py, já com a palavra-passe aceite. As contas estão no carteira_dados.py.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import carteira_dados as CA
import trading_dados as TD
from trading_dados import n

_PRESETS = ["Últimos 7 dias", "Últimos 30 dias", "Últimos 90 dias", "Mês corrente", "Mês anterior", "Ano corrente", "Últimos 12 meses",
            "Tudo"]
_GRUPOS = {"Agente": "agente", "Nível de tensão": "nivel", "Concelho": "concelho"}
_GRUPOS_NO_GRAFICO = 14
_LINHAS_ALTAS = 390


@st.cache_data(show_spinner="A abrir a carteira…")
def _quadros(assinatura: str, palavra: str) -> dict:
    return CA.quadros(CA.ler(palavra))


def _obter() -> tuple[dict | None, str]:
    """-> (os dados, ou None e porquê)"""
    origem = CA.origem()
    if origem is None:
        return None, "Ainda não há dados da carteira neste servidor."
    try:
        q = _quadros(CA.assinatura(), "" if origem == "claro" else st.session_state.get("trading_palavra") or "")
    except TD.PalavraErrada:
        return None, "Os dados da carteira não abriram com esta palavra-passe."
    return (None, "Ainda não há movimentos da carteira para mostrar.") if q["mov"].empty else (q, "")


def _filtros(q: dict):
    primeiro, ultimo = (dt.date.fromisoformat(q["meta"][k]) for k in ("desde", "ate"))
    c1, c2, c3, c4, c5 = st.columns([1.5, 1.2, 1.2, 1.6, 1.4])
    preset = c1.selectbox("Período", _PRESETS, index=1, key="car_preset",
                          help=f"Preenche as duas datas, que podes mudar a seguir. Conta a partir do último dia lido da base da EGASI "
                               f"({ultimo:%d/%m/%Y}). Não segue o período do topo.")
    dias = {"Últimos 7 dias": 7, "Últimos 30 dias": 30, "Últimos 90 dias": 90}
    ini, fim = primeiro, ultimo
    if preset in dias:
        ini = ultimo - dt.timedelta(days=dias[preset] - 1)
    elif preset == "Mês corrente":
        ini = ultimo.replace(day=1)
    elif preset == "Mês anterior":
        fim = ultimo.replace(day=1) - dt.timedelta(days=1)
        ini = fim.replace(day=1)
    elif preset == "Ano corrente":
        ini = ultimo.replace(month=1, day=1)
    elif preset == "Últimos 12 meses":
        ini = (pd.Timestamp(ultimo) - pd.DateOffset(years=1) + CA.UM_DIA).date()
    # a chave leva o período e o último dia: mudar de período, ou haver dados novos, repõe as datas
    limites = dict(min_value=primeiro, max_value=ultimo, format="DD/MM/YYYY")
    ini = c2.date_input("Do dia", max(ini, primeiro), key=f"car_de_{preset}_{ultimo}", **limites)
    fim = c3.date_input("Ao dia", fim, key=f"car_a_{preset}_{ultimo}", **limites)
    if ini > fim:
        st.warning("O primeiro dia é depois do segundo: troca as datas.")
        return None
    quantos = (fim - ini).days + 1
    sugerida = 0 if quantos <= 45 else 1 if quantos <= 200 else 2
    grao = c4.radio("Agregação", ["Dia", "Semana", "Mês"], horizontal=True, key=f"car_grao_{sugerida}", index=sugerida)
    medida = c5.radio("Gráficos em", ["GWh/ano", "CPEs"], horizontal=True, key="car_medida",
                      help="GWh/ano é o consumo anual dos CPEs, o que a compra usa: o do operador da rede, senão o comercial, senão 1000 kWh.")
    m = q["mov"]
    c1, c2 = st.columns([1, 3])
    niveis = c1.multiselect("Nível de tensão", sorted(m["nivel"].unique()), key="car_niveis", placeholder="Todos")
    agentes = c2.multiselect("Agente", sorted(m["agente"].unique(), key=str.casefold), key="car_agentes", placeholder="Todos",
                             help="O agente que o CPE tem hoje na EGASI, mesmo que na altura fosse outro.")
    return pd.Timestamp(ini), pd.Timestamp(fim), grao, medida, niveis, agentes


def _numeros(r: dict, ini, fim, TT) -> None:
    cols = st.columns(5)
    TT._metrica(cols[0], f"Início de {ini:%d/%m/%Y}", f"{CA.gwh(r['inicio'][1])} GWh/ano", ajuda="A carteira antes dos movimentos desse dia.")
    TT._metrica(cols[1], "Entradas", f"{CA.gwh(r['E'][1], True)} GWh/ano")
    TT._metrica(cols[2], "Saídas", f"{CA.gwh(r['S'][1], True)} GWh/ano")
    TT._metrica(cols[3], "Revisões do consumo", f"{CA.gwh(r['R'][1], True)} GWh/ano",
                ajuda="Quando a EGASI muda o consumo anual de um CPE, a carteira muda sem ninguém entrar nem sair.")
    TT._metrica(cols[4], f"Fim de {fim:%d/%m/%Y}", f"{CA.gwh(r['fim'][1])} GWh/ano")
    for col, texto in zip(cols, (CA.cpes(r["inicio"][0]), CA.cpes(r["E"][0]), CA.cpes(r["S"][0]), "em " + CA.cpes(r["R"][0]), CA.cpes(r["fim"][0]))):
        col.caption(texto)


def _evolucao(mov, ini, fim, grao, medida, TT) -> None:
    st.subheader("Evolução")
    c1, c2 = st.columns(2)
    d = CA.por_dia(mov, ini, fim)
    em_cpes = medida == "CPEs"
    with c1:
        st.markdown("##### Carteira no fim de cada dia")
        fig = go.Figure(TT._linha(d.index, d["cpes" if em_cpes else "gwh"], "Carteira", TT.COR["consumo"], medida, 0 if em_cpes else 2, line_shape="hv"))
        TT._eixo_tempo(fig, "Dia")
        if len(d) > 200:
            fig.update_xaxes(tickformat="%m/%Y")
        fig.update_yaxes(title_text=medida)
        TT._mostra(TT._fig(fig, 340, legenda=False), "car_linha")
    with c2:
        st.markdown("##### Entradas e saídas por " + {"Dia": "dia", "Semana": "semana", "Mês": "mês"}[grao])
        a = CA.agregar(mov, ini, fim, grao, medida)
        tipos = [("E", "Entradas", "exc"), ("S", "Saídas", "dfc")] + ([] if em_cpes else [("R", "Revisões do consumo", "neutro")])
        fig = go.Figure([TT._barra(a.index, a[t], nome, TT.COR[cor], medida, 0 if em_cpes else 2) for t, nome, cor in tipos])
        fig.update_layout(barmode="relative")
        TT._eixo_tempo(fig, grao)
        fig.update_yaxes(title_text=medida)
        TT._mostra(TT._fig(fig, 340), "car_barras")
    st.caption("O gráfico da esquerda não começa em zero, para se ver a variação. Um CPE conta no dia em que entra e já não conta no dia em que sai.")


def _porque(mov, ini, fim, medida, TT) -> None:
    st.subheader("De onde vem a diferença")
    por = st.radio("Ver por", list(_GRUPOS), horizontal=True, key="car_por")
    g = CA.grupos(mov, ini, fim, _GRUPOS[por])
    em_cpes = medida == "CPEs"
    e, s = ("cpes_e", "cpes_s") if em_cpes else ("entradas", "saidas")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"##### Entradas e saídas por {por.lower()}")
        x = g[(g[e] != 0) | (g[s] != 0)]
        x = x.assign(**{s: -x[s].abs()})                # as saídas para a esquerda, em GWh/ano ou em CPEs
        x = x.assign(mexeu=x[e] - x[s]).sort_values("mexeu").tail(_GRUPOS_NO_GRAFICO)
        if x.empty:
            st.info("Ninguém entrou nem saiu neste intervalo.")
        else:
            casas = 0 if em_cpes else 2
            fig = go.Figure([go.Bar(y=x[_GRUPOS[por]], x=x[c], name=nome, orientation="h", marker=dict(color=TT.COR[cor], line=dict(color=TT.COR["fundo"], width=1)),
                                    hovertemplate=f"%{{x:,.{casas}f}} {medida}") for c, nome, cor in ((e, "Entradas", "exc"), (s, "Saídas", "dfc"))])
            fig.update_layout(barmode="relative")
            fig = TT._fig(fig, 110 + 26 * len(x))
            fig.update_layout(hovermode="y unified")
            fig.update_xaxes(title_text=medida, showgrid=True, gridcolor=TT.COR["grelha"], zeroline=True, zerolinecolor=TT.COR["eixo"])
            fig.update_yaxes(showgrid=False, type="category")
            TT._mostra(fig, "car_grupos")
            if len(g) > len(x) and len(x) == _GRUPOS_NO_GRAFICO:
                st.caption(f"Os {_GRUPOS_NO_GRAFICO} que mais mexeram; os outros estão na tabela.")
    with c2:
        st.markdown("##### Porque saíram")
        m = CA.motivos(mov, ini, fim)
        if m.empty:
            st.info("Ninguém saiu neste intervalo.")
        else:
            TT._tabela(m, {"motivo": ("Motivo na EGASI", "texto"), "cpes": ("CPEs", 0), "gwh": ("GWh/ano", 2)}, "car_motivos")
    TT._tabela(g, {_GRUPOS[por]: (por, "texto"), "inicio": ("Início (GWh/ano)", 2), "entradas": ("Entradas", 2), "saidas": ("Saídas", 2),
                   "revisoes": ("Revisões", 2), "fim": ("Fim (GWh/ano)", 2), "variacao": ("Variação", 2), "cpes_inicio": ("CPEs no início", 0),
                   "cpes_e": ("Entraram", 0), "cpes_s": ("Saíram", 0), "cpes_fim": ("CPEs no fim", 0)}, "car_tabela_grupos",
               altura=_LINHAS_ALTAS if len(g) > 10 else None, baixar=f"carteira_por_{_GRUPOS[por]}_{ini:%Y%m%d}_{fim:%Y%m%d}.csv")


def _clientes(mov, ini, fim, TT) -> None:
    st.subheader("Quem entrou e quem saiu")
    c1, c2, c3 = st.columns([2, 1.3, 2])
    nome = c1.radio("Mostrar", [CA.TIPOS[t] for t in ("S", "E", "R")], horizontal=True, key="car_tipo")
    por_cpe = c2.radio("Uma linha por", ["Cliente", "CPE"], horizontal=True, key="car_linhas") == "CPE"
    procura = c3.text_input("Procurar", key="car_procura", placeholder="cliente ou CPE").strip().casefold()
    tipo = next(t for t, x in CA.TIPOS.items() if x == nome)
    if procura:                                         # antes de juntar por cliente, para se poder procurar um CPE
        mov = mov[mov["cliente"].astype(str).str.casefold().str.contains(procura, regex=False)
                  | mov["cpe"].astype(str).str.casefold().str.contains(procura, regex=False)]
    t = CA.quem(mov, ini, fim, tipo, por_cpe)
    if t.empty:
        st.info("Nada a mostrar neste intervalo" + (" com esta procura." if procura else "."))
        return
    mwh = {"E": "Consumo anual (MWh)", "S": "Consumo anual (MWh)", "R": "Mudança do consumo anual (MWh)"}[tipo]
    if por_cpe:
        colunas = {"dia": ("Dia", "data"), "cliente": ("Cliente", "texto"), "cpe": ("CPE", "texto"), "mwh": (mwh, 1), "motivo": ("Motivo", "texto"),
                   "nivel": ("Nível", "texto"), "agente": ("Agente", "texto"), "concelho": ("Concelho", "texto"), "dia_aprox": ("Nota", "texto")}
    else:
        colunas = {"cliente": ("Cliente", "texto"), "cpes": ("CPEs", 0), "mwh": (mwh, 1), "dia": ("Primeiro dia", "data"), "ultimo": ("Último dia", "data"),
                   "motivo": ("Motivo", "texto"), "nivel": ("Nível", "texto"), "agente": ("Agente", "texto"), "dia_aprox": ("Nota", "texto")}
    if tipo != "S":
        colunas.pop("motivo")
    if not t["dia_aprox"].any():
        colunas.pop("dia_aprox")
    TT._tabela(t, colunas, f"car_quem_{tipo}_{por_cpe}", altura=_LINHAS_ALTAS if len(t) > 10 else None,
               baixar=f"carteira_{ {'E': 'entradas', 'S': 'saidas', 'R': 'revisoes'}[tipo] }_{ini:%Y%m%d}_{fim:%Y%m%d}.csv")
    st.caption(f"{n(len(t))} linhas, {n(t['mwh'].sum() / 1e3, 2, True)} GWh/ano.")


def _marcadas(q, TT) -> None:
    p = q["previstas"]
    if p.empty:
        return
    st.subheader("O que já está marcado")
    c1, c2 = st.columns(2)
    for col, tipo, titulo, nota in (
            (c1, "S", "A sair", "Estão a mudar de comercializador ou nas Próximas Desativações da última compra."),
            (c2, "E", "Com contrato, à espera de entrar", "Contratos feitos na EGASI que ainda não estão ativos.")):
        t = p[p["tipo"] == tipo].assign(mwh=lambda x: x["kwh"] / 1e3).sort_values(["dia", "mwh"], ascending=[True, False])
        t["quando"] = t["dia"].dt.strftime("%d/%m/%Y").fillna("por saber")
        with col:
            st.markdown(f"##### {titulo}: {CA.cpes(len(t))}, {CA.gwh(t['kwh'].sum())} GWh/ano")
            TT._tabela(t, {"quando": ("Dia previsto", "texto"), "cliente": ("Cliente", "texto"), "cpe": ("CPE", "texto"), "mwh": ("MWh/ano", 1),
                           "agente": ("Agente", "texto")}, f"car_marcadas_{tipo}", altura=_LINHAS_ALTAS if len(t) > 10 else None)
            st.caption(nota)


def _fontes(q, ini, fim) -> None:
    meta, c = q["meta"], CA.conferir(q, ini, fim)
    with st.expander("De onde vêm estes números"):
        linhas = [
            f"- **Entradas e saídas:** a base de dados da EGASI, lida a {_quando(meta.get('lido'))}. As saídas têm data desde "
            f"{pd.Timestamp(meta['desde']):%d/%m/%Y}: antes disso não se mostra.",
            "- **Consumo anual:** o que a compra usa — o do operador da rede, senão o comercial, senão 1000 kWh. As mudanças feitas pela EGASI "
            f"conhecem-se desde {pd.Timestamp(meta['consumo_desde']):%d/%m/%Y}; antes conta o primeiro valor conhecido de cada CPE.",
            f"- **Nome, CPE e agente:** a lista de pontos da EGASI de {pd.Timestamp(meta['lista']):%d/%m/%Y}, a que a compra descarrega. O agente é o de hoje.",
            "- **Fica de fora:** o gás e quem nunca chegou a estar ativo. Uma mudança de titular não conta como saída, nem um CPE em "
            "interrupção que depois voltou."]
        if c:
            linhas.append(f"- **Conferência:** a {c['dia']:%d/%m/%Y} a lista da EGASI tinha {n(c['lista'][0])} CPEs ativos e {CA.gwh(c['lista'][1])} GWh/ano; pelas "
                          f"entradas e saídas dão {n(c['nos'][0])} e {CA.gwh(c['nos'][1])}. Nos {c['dias']} dias deste intervalo em que há lista, a maior "
                          f"diferença foi de {n(c['max_cpes'])} CPEs e {CA.gwh(c['max_kwh'])} GWh/ano (toda a carteira, sem filtros).")
        st.markdown("\n".join(linhas))


def _quando(texto: str | None) -> str:
    return f"{pd.Timestamp(texto):%d/%m/%Y às %H:%M}" if texto else "—"


def _desenhar(TT) -> None:
    q, porque = _obter()
    if q is None:
        st.info(porque)
        return
    for a in q["meta"].get("avisos", []):
        st.warning(a)
    escolhas = _filtros(q)
    if escolhas is None:
        return
    ini, fim, grao, medida, niveis, agentes = escolhas
    q = CA.filtrar(q, niveis, agentes)
    mov = q["mov"]
    if mov.empty:
        st.info("Não há clientes nesta seleção.")
        return
    _numeros(CA.resumo(mov, ini, fim), ini, fim, TT)
    for tipo, frase in CA.conclusoes(q, ini, fim):
        st.markdown(f"{TT.ICONE[tipo]} {frase}")
    _evolucao(mov, ini, fim, grao, medida, TT)
    _porque(mov, ini, fim, medida, TT)
    _clientes(mov, ini, fim, TT)
    _marcadas(q, TT)
    _fontes(q, ini, fim)


def render() -> None:
    import trading_tab as TT                            # é ele que nos chama

    try:
        _desenhar(TT)
    except Exception as e:                              # um defeito aqui não pode parar o resto do dashboard
        st.error(f"Esta aba falhou ({type(e).__name__}: {e}). As outras não dependem dela.")
