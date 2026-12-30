"""
pricing_lancamento.py — a aba «Lançamento» do Dashboard Pricing
===============================================================
O lançamento de tarifários de cada mês sem Excel: as cotações do OMIP, os pressupostos, o catálogo (tirar e pôr tarifários), os
preços novos ao lado dos da ficha anterior e, no fim, a Ficha de Produtos e o quadro da ERSE para descarregar. A lógica está no
lancamento.py; aqui só o ecrã.

O que se está a preparar vive na sessão de quem está a ver. Guarda-se num ficheiro ou deixa-se para a equipa no servidor, que o
esquece quando a aplicação reinicia (a cada publicação de dados): por isso o ficheiro é que é a cópia a sério.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ficha_xlsx as FX
import lancamento as LA
import pricing_dados as PD
import tarifas as TF
import trading_tab as TT
from pricing_dados import n

COR = TT.COR
_LARGO = TT._LARGO
_VAZIO = {"placeholder": "—"} if "placeholder" in inspect.signature(st.data_editor).parameters else {}      # o que a célula vazia mostra
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


# ---------------------------------------------------------------------------
# O que se guarda entre cliques
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="A ler a ficha de produtos…", max_entries=6)
def _ficha_lida(marca: str, _dados: bytes) -> dict:
    return FX.ler(_dados)


@st.cache_data(show_spinner="A calcular o custo de cada período…", max_entries=240)
def _custo(assinatura: str, o_que: str, inicio: dt.date, prazo: int, _q: dict) -> dict:
    """O custo do OMIE de um contrato: só depende das cotações, do método e dos períodos horários (`o_que`)."""
    par = {**json.loads(o_que), "ano_regulado": max(TF.REGULADOS), "inicio": inicio.isoformat()}
    return TF.Calculo(_q, par).custo(inicio, prazo)


@st.cache_data(show_spinner="A comparar os métodos…", max_entries=40)
def _passos(assinatura: str, par_json: str, prazo: int, linha: tuple, _q: dict) -> pd.DataFrame:
    return TF.passos(_q, json.loads(par_json), prazo, "MAX", linha)


@st.cache_resource
def _da_equipa() -> dict:
    return {}


def _marca(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()[:16]


def _calculo(q: dict, par: dict, assinatura: str) -> TF.Calculo:
    o_que = json.dumps({k: par.get(k) for k in ("cotacoes", "metodo", "novos_periodos")}, sort_keys=True)
    return TF.Calculo(q, par, lambda inicio, prazo: _custo(assinatura, o_que, inicio, prazo, q))


def _chave(nome: str) -> str:
    return f"lan_{st.session_state.get('lan_rev', 0)}_{nome}"


def _refazer() -> None:
    """Os campos voltam a ler o lançamento (mudou por um botão, e não por quem escreveu neles)."""
    antes = f"lan_{st.session_state.get('lan_rev', 0)}_"
    st.session_state["lan_rev"] = st.session_state.get("lan_rev", 0) + 1
    for k in [k for k in st.session_state if str(k).startswith(antes)]:
        del st.session_state[k]


def _editor(nome: str, tabela: pd.DataFrame, **kw) -> pd.DataFrame:
    """Uma tabela que se muda. Parte sempre da mesma cópia: dar-lhe os valores já mudados desfazia a edição seguinte."""
    ch = _chave(nome)
    if ch not in st.session_state or ch + "_partida" not in st.session_state:
        st.session_state[ch + "_partida"] = tabela
    return st.data_editor(st.session_state[ch + "_partida"], key=ch, hide_index=True, **kw, **_VAZIO, **_LARGO)


def _num(titulo: str, casas: int = 2, ajuda: str | None = None, passo: float | None = None, minimo=None, maximo=None):
    return st.column_config.NumberColumn(titulo, format=f"%.{casas}f", help=ajuda, step=passo or 10 ** -casas, min_value=minimo,
                                         max_value=maximo)


def _data(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


# ---------------------------------------------------------------------------
# Entrada
# ---------------------------------------------------------------------------
def render(q: dict, cot: dict | None, assinatura: str) -> None:
    st.markdown("#### O lançamento de tarifários do mês")
    st.caption("Atualiza as cotações e os pressupostos, tira ou acrescenta tarifários ao catálogo, vê os preços novos ao lado dos da "
               "ficha anterior e descarrega a Ficha de Produtos e o quadro da ERSE já preenchidos.")
    if cot is None:
        st.warning("Não há cotações do OMIP neste servidor.")
        return
    hoje = dt.date.today()
    if "lan" not in st.session_state and q.get("ficha_modelo") and (q.get("lancamento") or {}).get("pressupostos"):
        _comecar(q, cot, hoje, q["ficha_modelo"], (q["lancamento"].get("ficha") or "ficha publicada"))
    if "lan" not in st.session_state:
        st.info("Os pressupostos e a ficha de partida ainda não estão publicados neste servidor. Podes abrir um lançamento guardado.")
        _abrir_ficheiro(1)
        return
    w, dados = st.session_state["lan"], st.session_state["lan_ficha"]
    lida = _ficha_lida(_marca(dados), dados)
    _topo(q, cot, hoje, w, lida)
    abas = st.tabs(["1 · Previsão OMIP", "2 · Pressupostos", "3 · Catálogo", "4 · Preços novos", "5 · Exportar"])
    try:
        with abas[0]:
            _previsao(q, w, cot, assinatura)
        with abas[1]:
            _pressupostos(q, w, lida, assinatura)
        with abas[2]:
            _catalogo(w)
        calc = _calculo(q, w["par"], assinatura)
        comp = LA.comparar(w, calc, lida, q)
        maus, avisos = LA.problemas(w, calc, comp, cot, hoje)
    except (TF.ErroDeTarifa, LA.ErroDoLancamento, FX.ErroDaFicha) as e:
        for a in abas[3:]:
            a.error(f"Não há preços: {e}.")
        return
    with abas[3]:
        _precos(q, w, calc, comp, assinatura)
    with abas[4]:
        _exportar(w, calc, comp, dados, maus, avisos)


def _comecar(q: dict, cot: dict, hoje: dt.date, ficha: bytes, nome: str) -> None:
    st.session_state["lan_ficha"] = ficha
    st.session_state["lan"] = LA.novo(q, cot, LA.mes_por_omissao(hoje), hoje, _ficha_lida(_marca(ficha), ficha), nome)


def _abrir_ficheiro(altura: int) -> None:
    up = st.file_uploader("Abrir um lançamento guardado (.json)", type=["json"], key=_chave("abrir"))
    if up is not None:
        try:
            w, ficha = LA.de_ficheiro(up.getvalue())
        except LA.ErroDoLancamento as e:
            st.error(f"Esse ficheiro {e}.")
        else:
            st.session_state.update(lan=w, lan_ficha=ficha)
            _refazer()
            st.rerun()


def _topo(q: dict, cot: dict, hoje: dt.date, w: dict, lida: dict) -> None:
    mes = _data(w["mes"])
    base = hoje.replace(day=1)
    meses = sorted({TF.mais_meses(base, k) for k in range(-1, 13)} | {mes})
    c = st.columns([1.2, 1.2, 2.4, 1.4])
    novo = c[0].selectbox("Mês do lançamento", meses, index=meses.index(mes), key=_chave("mes"),
                          format_func=lambda d: LA.nome_mes(d).capitalize(),
                          help="Mudar o mês acerta as datas, o início dos contratos, os trimestres das TRUST, as cotações e as TAR. "
                               "O catálogo, as margens e os K ficam.")
    if novo != mes:
        LA.mudar_mes(w, novo, cot, hoje)
        _refazer()
        st.rerun()
    inicios = sorted({TF.mais_meses(mes, k) for k in range(0, 4)} | {_data(w["par"]["inicio"])})
    ini = c[1].selectbox("Início dos contratos", inicios, index=inicios.index(_data(w["par"]["inicio"])),
                         format_func=lambda d: d.strftime("%m/%Y"), key=_chave("inicio"),
                         help="O primeiro mês de fornecimento, de onde se contam os prazos. As TRUST começam nos trimestres delas.")
    w["par"]["inicio"] = ini.isoformat()
    trust = [TF.nome_trimestre(_data(d)) for d in w["par"]["trust"]]
    c[2].markdown(f"**Ficha de partida:** {w['ficha']}  \n**TRUST:** {', '.join(trust) or '—'} · "
                  f"**OMIP de** {_data(w['par']['cotacoes']['data']):%d/%m/%Y}")
    with c[3].popover("Guardar e abrir", **_LARGO):
        nome = f"Lançamento {LA.MESES[mes.month - 1]} {mes.year}.json"
        st.download_button("Guardar num ficheiro", LA.para_ficheiro(w, st.session_state["lan_ficha"]), file_name=nome,
                           mime="application/json", key=_chave("guardar"),
                           help="Leva tudo: cotações, margens, K internos, catálogo e a ficha de partida. É só para uso interno.")
        eq = _da_equipa()
        if st.button("Deixar para a equipa", key=_chave("deixar"),
                     help="Fica no servidor para os colegas abrirem. Perde-se quando a aplicação reinicia."):
            eq.clear()
            eq.update(dados=LA.para_ficheiro(w, st.session_state["lan_ficha"]), quando=dt.datetime.now(), mes=w["mes"])
        if eq:
            st.caption(f"Na equipa: {LA.nome_mes(_data(eq['mes']))}, deixado às {eq['quando']:%H:%M de %d/%m}.")
            if st.button("Abrir o da equipa", key=_chave("equipa")):
                wq, ficha = LA.de_ficheiro(eq["dados"])
                st.session_state.update(lan=wq, lan_ficha=ficha)
                _refazer()
                st.rerun()
        _abrir_ficheiro(1)
        up = st.file_uploader("Partir de outra Ficha de Produtos (.xlsx)", type=["xlsx"], key=_chave("ficha"),
                              help="Por exemplo a do mês passado: o catálogo e os preços de comparação passam a ser os dela.")
        if up is not None:
            try:
                nova = _ficha_lida(_marca(up.getvalue()), up.getvalue())
            except FX.ErroDaFicha as e:
                st.error(f"Essa ficha não se lê: {e}")
            except Exception:
                st.error("Esse ficheiro não é uma Ficha de Produtos em Excel.")
            else:
                LA.trocar_ficha(w, nova, up.name)
                st.session_state["lan_ficha"] = up.getvalue()
                _refazer()
                st.rerun()
        if q.get("ficha_modelo") and st.button("Recomeçar do zero", key=_chave("zero"),
                                               help="Volta à ficha e aos pressupostos publicados e às cotações de hoje."):
            for k in ("lan", "lan_ficha", "lan_pronta"):
                st.session_state.pop(k, None)
            _refazer()
            st.rerun()


# ---------------------------------------------------------------------------
# 1 · A previsão
# ---------------------------------------------------------------------------
def _nome_contrato(tipo: str, k: str) -> str:
    return f"{_data(k):%m/%Y}" if tipo == "mes" else f"{k[-2:]} {k[:4]}" if tipo == "tri" else k


def _previsao(q: dict, w: dict, cot: dict, assinatura: str) -> None:
    par = w["par"]
    c1, c2 = st.columns([1, 2.2])
    with c1:
        st.markdown("**Cotações do OMIP (€/MWh)**")
        linhas = [{"tipo": t, "chave": k, "Contrato": _nome_contrato(t, k), "€/MWh": float(v)}
                  for t in ("mes", "tri", "ano") for k, v in par["cotacoes"][t].items() if t != "ano" or int(k) <= _data(w["mes"]).year + 4]
        ed = _editor("cot", pd.DataFrame(linhas), height=430, disabled=["Contrato"], column_order=["Contrato", "€/MWh"],
                     column_config={"€/MWh": _num("€/MWh", 2, "O fecho do dia. Pode mudar-se à mão.", minimo=0.01, maximo=1000)})
        for r in ed.to_dict("records"):
            if pd.notna(r["€/MWh"]):
                par["cotacoes"][r["tipo"]][r["chave"]] = float(r["€/MWh"])
        iguais = TF.cotacoes_para_json(cot) == par["cotacoes"]
        st.caption(f"Fecho de {_data(par['cotacoes']['data']):%d/%m/%Y}" + (", as mais recentes." if iguais else
                   ", com mudanças à mão." if par["cotacoes"]["data"] == cot["data"].isoformat() else ". Já há mais recentes."))
        if not iguais and st.button(f"Usar as de {cot['data']:%d/%m/%Y}", key=_chave("hoje")):
            par["cotacoes"] = TF.cotacoes_para_json(cot)
            _refazer()
            st.rerun()
    with c2:
        calc = _calculo(q, par, assinatura)
        ini = _data(par["inicio"])
        meses = PD.meses_do_contrato(ini, 36)
        try:
            prev, _ = TF.previsao(calc.cot, q["sazonal"], meses, calc.metodo["conciliar"])
        except TF.ErroDeTarifa as e:
            st.error(f"{e}.")
            return
        horas = np.array([PD._horas(d) for d in prev["mes"]])
        st.markdown(f"**Preço médio previsto do OMIE, a contar de {ini:%m/%Y} (€/MWh)**")
        k = st.columns(len(TF.PRAZOS))
        for col, p in zip(k, TF.PRAZOS):
            TT._metrica(col, f"{p} meses", n(float((prev["preco"][:p] * horas[:p]).sum() / horas[:p].sum()), 1),
                        ajuda=f"De {ini:%m/%Y} a {meses[p - 1]:%m/%Y}, todos os meses do prazo, pesados pelas horas.")
        fig = go.Figure(go.Bar(x=prev["mes"], y=prev["preco"], marker=dict(color=COR["omie"], line=dict(color=COR["fundo"], width=1)),
                               customdata=prev["fonte"], hovertemplate="%{x|%m/%Y}: %{y:,.2f} €/MWh<br>%{customdata}<extra></extra>"))
        fig = TT._fig(fig, 300, legenda=False, unificado=False)
        fig.update_yaxes(title_text="€/MWh")
        fig.update_xaxes(tickformat="%m/%Y", dtick="M3")
        TT._mostra(fig, _chave("g_prev"))
        with st.expander("Mês a mês, e o preço de cada período"):
            a, b = st.columns(2)
            with a:
                TT._tabela(prev.assign(mes=pd.to_datetime(prev["mes"])), {"mes": ("Mês", "data"), "preco": ("€/MWh", 2),
                                                                         "fonte": ("Cotação usada", "texto")}, _chave("t_prev"), 300)
            with b:
                prazo = st.selectbox("Prazo (meses)", TF.PRAZOS, key=_chave("pp"))
                cu = calc.custo(ini, prazo)["nbtn"]
                st.dataframe(pd.DataFrame([{"Linha": TF.NOME_LINHA[ln], **{PD.NOME_PERIODO[p]: round(cu[ln][p], 1) for p in TF.PERIODOS}}
                                           for ln in TF.LINHAS_NBTN]), hide_index=True, key=_chave("t_per"), **_LARGO)
                st.caption("O custo do OMIE em cada período ao longo do contrato, em €/MWh, antes da margem.")


# ---------------------------------------------------------------------------
# 2 · Os pressupostos
# ---------------------------------------------------------------------------
def _pressupostos(q: dict, w: dict, lida: dict, assinatura: str) -> None:
    par = w["par"]
    c = st.columns([1.15, 1])
    with c[0]:
        st.markdown("**K interno de cada produto (€/MWh)**")
        calc = _calculo(q, par, assinatura)
        da_ficha = LA.k_da_ficha(calc, lida)
        t = LA.tabela_dos_k(w, da_ficha)
        # a tabela refaz-se quando os K da ficha mudam com as cotações; o que se escreveu já está no lançamento
        assina = hashlib.md5(t[["nome", "ficha_btn", "ficha_mt"]].to_csv().encode()).hexdigest()[:8] if len(t) else "vazio"
        if len(t):
            ed = _editor(f"k_{assina}", t, disabled=["nome", "ficha_btn", "ficha_mt"], height=min(36 * (len(t) + 1) + 3, 560),
                         column_order=["nome", "k_btn", "k_mt", "ficha_btn", "ficha_mt"],
                         column_config={"nome": st.column_config.TextColumn("Produto"), "k_btn": _num("BTN", 1, passo=0.5),
                                        "k_mt": _num("BTE e MT", 1, passo=0.5),
                                        "ficha_btn": _num("Na ficha: BTN", 1, "O K interno que os preços da ficha de partida deixam aos "
                                                                              "custos de agora."),
                                        "ficha_mt": _num("Na ficha: BTE e MT", 1)})
            LA.aplicar_k(w, ed)
            if st.button("Pôr os K da ficha de partida", key=_chave("kficha"),
                         help="Mantém os preços ao nível dos da ficha de partida: o K passa a ser a diferença média para os custos de agora."):
                LA.aplicar_k(w, t, da_ficha=True)
                _refazer()
                st.rerun()
    with c[1]:
        st.markdown("**Margem sobre o OMIE (%)**")
        ed = _editor("margem", pd.DataFrame([{"Prazo": f"{p} meses", "p": p, "Margem": 100 * float(v)} for p, v in par["margem"].items()]),
                     disabled=["Prazo"], column_order=["Prazo", "Margem"], column_config={"Margem": _num("Margem (%)", 1, minimo=0, maximo=100)})
        for r in ed.to_dict("records"):
            if pd.notna(r["Margem"]):
                par["margem"][r["p"]] = round(float(r["Margem"]) / 100, 6)
        l = st.columns(2)
        for col, seg, nome in ((l[0], "BTN", "CGS em BTN (€/MWh)"), (l[1], "NBTN", "CGS em BTE e MT (€/MWh)")):
            par["cgs"][seg] = col.number_input(nome, 0.0, 200.0, float(par["cgs"][seg]), 0.5, key=_chave(f"cgs{seg}"),
                                               help="Só entra nas PowerFLEX e PowerGO.")
        par["custos_indiretos"] = l[0].number_input("Custos indiretos (€/MWh)", 0.0, 100.0, float(par["custos_indiretos"]), 0.1,
                                                    key=_chave("ci"))
        par["fee"] = l[1].number_input("Fee (€/MWh)", 0.0, 100.0, float(par["fee"]), 0.1, key=_chave("fee"))
        nt = l[0].number_input("Trimestres das TRUST", 1, 4, len(par["trust"]), key=_chave("ntrust"),
                               help="Quantos inícios há para escolher no catálogo, a começar no trimestre a seguir ao do lançamento.")
        if nt != len(par["trust"]):
            par["trust"] = [d.isoformat() for d in TF.trimestres_trust(_data(w["mes"]), int(nt))]
            _refazer()
            st.rerun()
        anos = sorted(TF.REGULADOS)
        ano = l[1].selectbox("TAR e perdas de", anos, index=anos.index(par["ano_regulado"]) if par["ano_regulado"] in anos else len(anos) - 1,
                             key=_chave("ano"))
        if ano != par["ano_regulado"] and par["ano_regulado"] in anos:
            par.update(ano_regulado=ano)
            par.pop("regulado", None)
            _refazer()
            st.rerun()
    with st.expander("Tarifas de acesso às redes e perdas (ERSE)"):
        _regulados(par)
    with st.expander("Potência de BTN: o que a potência recupera e a PowerGO"):
        _potencia(par)
    with st.expander("O método da previsão"):
        st.caption("Por omissão, todas as correções estão ligadas. Desligadas todas, as contas são as do livro «Novos preços», com os "
                   "meses todos de cada prazo.")
        for m, nome in TF.NOME_METODO.items():
            par["metodo"][m] = st.checkbox(nome, value=bool(par["metodo"].get(m, True)), key=_chave(f"m_{m}"))
        l = st.columns(3)
        for col, niv in zip(l, ("MT", "BTE", "BTN")):
            par["novos_periodos"][niv] = col.date_input(f"Períodos de 2027 em {niv} desde", _data(par["novos_periodos"][niv]),
                                                        format="DD/MM/YYYY", key=_chave(f"np_{niv}")).isoformat()


def _regulados(par: dict) -> None:
    reg = par.get("regulado") or TF.regulado_para_json(TF.regulados(int(par["ano_regulado"])))
    novo = json.loads(json.dumps(reg))
    st.caption(f"Fonte: {reg['fonte']}. Quando a ERSE publicar as de um ano novo, escreve-as aqui: valem neste lançamento e no ficheiro "
               "guardado.")
    a, b = st.columns(2)
    with a:
        t = pd.DataFrame([{"Nível": nv, **{PD.NOME_PERIODO[p]: reg["tar"][nv][p] for p in TF.PERIODOS}} for nv in ("MT", "BTE")])
        ed = _editor("tar1", t, disabled=["Nível"], column_config={PD.NOME_PERIODO[p]: _num(PD.NOME_PERIODO[p], 4) for p in TF.PERIODOS})
        for r in ed.to_dict("records"):
            novo["tar"][r["Nível"]] = {p: float(r[PD.NOME_PERIODO[p]]) for p in TF.PERIODOS}
        st.caption("Energia em MT e BTE (€/kWh).")
        ops = [("BTN", o) for o in TF.OPCOES_BTN] + [("BTN>", o) for o in ("ponta", "cheias", "vazio")]
        ed = _editor("tar2", pd.DataFrame([{"s": s, "o": o, "Opção": TF.NOME_OPCAO[o] + ("" if s == "BTN" else " (acima de 20,7 kVA)"),
                                            "€/kWh": reg["tar"][s][o]} for s, o in ops]), disabled=["Opção"],
                     column_order=["Opção", "€/kWh"], column_config={"€/kWh": _num("€/kWh", 4)})
        for r in ed.to_dict("records"):
            novo["tar"][r["s"]][r["o"]] = float(r["€/kWh"])
        st.caption("Energia em BTN (€/kWh).")
    with b:
        ed = _editor("pot1", pd.DataFrame([{"Nível": nv, "Horas de ponta": reg["pot"][nv]["ponta"], "Contratada": reg["pot"][nv]["contratada"]}
                                           for nv in ("MT", "BTE")]), disabled=["Nível"],
                     column_config={x: _num(x, 4) for x in ("Horas de ponta", "Contratada")})
        for r in ed.to_dict("records"):
            novo["pot"][r["Nível"]] = {"ponta": float(r["Horas de ponta"]), "contratada": float(r["Contratada"])}
        st.caption("Potência em MT e BTE (€/kW por dia).")
        ed = _editor("pot2", pd.DataFrame([{"kVA": k, "€/dia": v} for k, v in reg["pot"]["BTN"].items()]), disabled=["kVA"], height=250,
                     column_config={"€/dia": _num("€/dia", 4)})
        novo["pot"]["BTN"] = {r["kVA"]: float(r["€/dia"]) for r in ed.to_dict("records")}
        st.caption("Potência em BTN (€/dia).")
    linhas = [(nv, ci) for nv, x in reg["perdas"].items() for ci in x if nv != "AT"]
    nomes = {"diario": "diário", "semanal": "semanal", "opcional": "semanal opcional"}
    ed = _editor("perdas", pd.DataFrame([{"nv": nv, "ci": ci, "Linha": f"{'BTE e BTN' if nv == 'BT' else nv} · {nomes[ci]}",
                                          **{PD.NOME_PERIODO[p]: reg["perdas"][nv][ci][p] for p in TF.PERIODOS}} for nv, ci in linhas]),
                 disabled=["Linha"], column_order=["Linha", *PD.NOME_PERIODO.values()],
                 column_config={PD.NOME_PERIODO[p]: _num(PD.NOME_PERIODO[p], 5) for p in TF.PERIODOS})
    for r in ed.to_dict("records"):
        novo["perdas"][r["nv"]][r["ci"]] = {p: float(r[PD.NOME_PERIODO[p]]) for p in TF.PERIODOS}
    st.caption("Fatores de perdas. Um ciclo que não apareça leva os do semanal.")
    de_origem = TF.regulado_para_json(TF.regulados(int(par["ano_regulado"])))
    if novo == {**de_origem, "fonte": novo["fonte"]}:
        par.pop("regulado", None)
        return
    try:
        TF.regulado_de_json(novo)
    except (TF.ErroDeTarifa, TypeError, ValueError) as e:
        st.error(f"Estes valores não se usam: {e}.")
        return
    novo["fonte"] = de_origem["fonte"].rstrip(".") + " — com valores mudados à mão"
    par["regulado"] = novo
    if st.button("Repor os da ERSE", key=_chave("repor")):
        par.pop("regulado", None)
        _refazer()
        st.rerun()


def _potencia(par: dict) -> None:
    pot = par["potencia"]
    campos = {"fixo_ano": ("Parte fixa (€/ano)", 0.5), "risco_ano": ("Risco a 1,15 kVA (€/ano)", 0.01),
              "pagamentos_dia": ("Pagamento e fatura (€/dia)", 0.001), "amigo_dia": ("Tarifa amigo (€/dia)", 0.001),
              "minimo_max": ("Mínimo da PowerMAX (€/dia)", 0.001), "go_k_dia": ("PowerGO: K (€/dia)", 0.001)}
    l = st.columns(3)
    for k, (c, (nome, passo)) in enumerate(campos.items()):
        pot[c] = l[k % 3].number_input(nome, 0.0, 1000.0, float(pot[c]), passo, format="%.4f", key=_chave(f"p_{c}"))
    a, b = st.columns([1, 2])
    with a:
        ed = _editor("cons", pd.DataFrame([{"kVA": k, "kWh/dia": float(v)} for k, v in pot["consumos"].items()]), disabled=["kVA"],
                     height=300, column_config={"kWh/dia": _num("Consumo médio (kWh/dia)", 2, minimo=0.01)})
        for r in ed.to_dict("records"):
            if pd.notna(r["kWh/dia"]):
                pot["consumos"][r["kVA"]] = float(r["kWh/dia"])
        st.caption("Reparte o risco pelas potências.")
    with b:
        kvas = list(next(iter(pot["go_comissao"].values())))
        ed = _editor("go", pd.DataFrame([{"kVA": k, **{f"GO {e}": float(x[k]) for e, x in pot["go_comissao"].items()}} for k in kvas]),
                     disabled=["kVA"], height=300, column_config={f"GO {e}": _num(f"PowerGO {e}", 2) for e in pot["go_comissao"]})
        for r in ed.to_dict("records"):
            for e in pot["go_comissao"]:
                if pd.notna(r[f"GO {e}"]):
                    pot["go_comissao"][e][r["kVA"]] = float(r[f"GO {e}"])
        st.caption("PowerGO: a comissão do ano de cada escalão (€), que se paga na potência.")


# ---------------------------------------------------------------------------
# 3 · O catálogo
# ---------------------------------------------------------------------------
def _catalogo(w: dict) -> None:
    cat = w["catalogo"]
    nomes = {e["folha"]: e for e in cat}
    if (dito := st.session_state.pop("lan_dito", None)):
        st.success(dito)
    ficam = st.multiselect("Tarifários no catálogo", list(nomes), default=[f for f, e in nomes.items() if not e.get("fora")],
                           key=_chave("ficam"), placeholder="Nenhum",
                           help="Tira os que acabam: deixam de aparecer na ficha exportada, com as folhas e os preços deles. Para os trazer "
                                "de volta, escolhe-os outra vez.")
    for f, e in nomes.items():
        e["fora"] = f not in ficam
    fora = [f for f in nomes if f not in ficam]
    if fora:
        st.caption("Saem da ficha: " + ", ".join(fora) + ".")
    t = LA.tabela_do_catalogo(w)
    if t.empty:
        st.warning("O catálogo está vazio.")
    else:
        assina = hashlib.md5("|".join(f"{r.i}.{r.j}.{r.titulo}" for r in t.itertuples()).encode()).hexdigest()[:8]
        ajuda = "O K do agente, em €/MWh, que a ficha soma ao preço."
        ed = _editor(f"cat_{assina}", t, disabled=["titulo", "calculo"], height=min(36 * (len(t) + 1) + 3, 620),
                     column_order=["fica", "titulo", "calculo", "k_btn", "k_mt", "ki_btn", "ki_mt"],
                     column_config={"fica": st.column_config.CheckboxColumn("Na ficha", width="small"),
                                    "titulo": st.column_config.TextColumn("Tarifário", width="large"),
                                    "calculo": st.column_config.TextColumn("Cálculo"), "k_btn": _num("K BTN", 1, ajuda, 0.5),
                                    "k_mt": _num("K BTE e MT", 1, ajuda, 0.5),
                                    "ki_btn": _num("K indexada BTN", 1, "A parte indexada da Misto.", 0.5),
                                    "ki_mt": _num("K indexada BTE e MT", 1, "A parte indexada da Misto.", 0.5)})
        LA.aplicar_tabela(w, ed)
    st.markdown("**Acrescentar**")
    pares = [(i, j) for i, e in enumerate(cat) for j, c in enumerate(e["cartoes"]) if not e.get("fora")]
    if not pares:
        return
    trust = w["par"]["trust"]
    l = st.columns([2.2, 1.6, 1])
    de = l[0].selectbox("A partir de", pares, format_func=lambda x: LA.titulo(cat[x[0]], cat[x[0]]["cartoes"][x[1]], trust),
                        key=_chave("de"), help="O tarifário novo leva a folha, o formulário e as contas deste.")
    c = cat[de[0]]["cartoes"][de[1]]
    o_que = l[1].radio("O que é", ["Mais um prazo ou trimestre", "Um tarifário novo"], key=_chave("oque"))
    novo = o_que == "Um tarifário novo"
    prazos = sorted({int(p) for p in w["par"]["margem"]} | {int(c["prazo"])})
    prazo = l[2].selectbox("Prazo (meses)", prazos, index=prazos.index(int(c["prazo"])), key=_chave(f"prazo_{de}"))
    l = st.columns([2.2, 1, 1, 1.6])
    nome = l[0].text_input("Nome", key=_chave("nome"), disabled=not novo, placeholder="PowerNOVO")
    ka = dict(zip((LA.COLUNA_K[r] for r in c["k_rotulos"]), c["k"]))
    kb = l[1].number_input("K BTN", value=float(ka.get("k_btn", 0.0)), step=0.5, key=_chave(f"kb_{de}"), disabled="k_btn" not in ka)
    km = l[2].number_input("K BTE e MT", value=float(ka.get("k_mt", 0.0)), step=0.5, key=_chave(f"km_{de}"), disabled="k_mt" not in ka)
    tri = c["trimestre"]
    if tri is not None:
        tri = l[3].selectbox("Início", range(len(trust)), index=min(tri, len(trust) - 1), key=_chave(f"tri_{de}"),
                             format_func=lambda k: TF.nome_trimestre(_data(trust[k])))
    ki = None
    if novo and c["energia"]:
        l = st.columns([2.2, 1, 1, 1.6])
        if l[0].checkbox("Com K interno próprio", key=_chave("kp"), help=f"Senão leva o da {TF.PRODUTOS[c['produto']]}."):
            tab = w["par"]["k_interno"][c["produto"]]
            k0 = tab.get(str(prazo)) or tab["omissao"]
            ki = (l[1].number_input("Interno BTN", value=float(k0[0]), step=0.5, key=_chave("kib")),
                  l[2].number_input("Interno BTE e MT", value=float(k0[1]), step=0.5, key=_chave("kim")))
    if st.button("Acrescentar ao catálogo", key=_chave("mais")):
        if novo and not nome.strip():
            st.error("Falta o nome do tarifário.")
            return
        try:
            entrou = LA.acrescentar(w, de[0], de[1], prazo, nome if novo else None, tri, kb if "k_btn" in ka else None,
                                    km if "k_mt" in ka else None, ki)
        except LA.ErroDoLancamento as e:
            st.error(f"Não entrou: {e}.")
            return
        st.session_state["lan_dito"] = f"Entrou no catálogo: {entrou}."
        _refazer()
        st.rerun()


# ---------------------------------------------------------------------------
# 4 · Os preços
# ---------------------------------------------------------------------------
def _precos(q: dict, w: dict, calc: TF.Calculo, comp: pd.DataFrame, assinatura: str) -> None:
    if comp.empty:
        st.warning("O catálogo não tem tarifários com preço de energia.")
        return
    st.markdown("**Os preços novos e quanto mudam face à ficha de partida** — débito direto e fatura eletrónica, já com o K do agente")
    v = comp.assign(**{f"{x}_pc": 100 * comp[f"{x}_muda"] for x in ("simples", "bte", "mt")})
    pct = {f"{x}_pc": st.column_config.NumberColumn("muda", format="%+.1f %%") for x in ("simples", "bte", "mt")}
    st.dataframe(v, hide_index=True, **_VAZIO, key=_chave("comp"), height=min(36 * (len(v) + 1) + 3, 780),
                 column_order=["titulo", "simples", "simples_pc", "bte", "bte_pc", "mt", "mt_pc", "com"],
                 column_config={"titulo": st.column_config.TextColumn("Tarifário", width="large"),
                                "simples": _num("BTN simples, 6,9 kVA (€/kWh)", 4), "bte": _num("BTE diário, média (€/kWh)", 4),
                                "mt": _num("MT semanal, média (€/kWh)", 4),
                                "com": st.column_config.TextColumn("Nota", help="Numa TRUST com um início que a ficha de partida não tinha, com "
                                                                              "que início se compara."), **pct}, **_LARGO)
    st.caption("As médias são pesadas pelo consumo do perfil A da ERSE.")
    if grandes := len(LA.mudam_muito(comp)):
        st.warning(f"{grandes} tarifários mudam mais de {n(100 * LA.MUDANCA_GRANDE)}% face à ficha de partida. Em «Pressupostos», a tabela dos "
                   "K mostra o K interno que essa ficha tinha aos custos de agora.")
    st.markdown("**Um tarifário por inteiro**")
    l = st.columns([2, 2])
    rot = {(r.i, r.j): r.titulo for r in comp.itertuples()}
    i, j = l[0].selectbox("Tarifário", list(rot), format_func=rot.get, key=_chave("qual"))
    mod = l[1].radio("Pagamento", list(LA.MODALIDADES), horizontal=True, key=_chave("mod"),
                     help=" · ".join(f"{a}: {b.lower()}" for a, b in LA.MODALIDADES.items()))
    e, c = w["catalogo"][i], w["catalogo"][i]["cartoes"][j]
    kb, km = LA._k_do_cartao(c)
    p = calc.da_chave(LA.chave(e, c))
    btn, _ = TF.tabela_do_preco(p, kb)
    _, nb = TF.tabela_do_preco(p, km)
    f = TF.MODALIDADES[mod]
    a, b = st.columns([1.5, 1])
    with a:
        t = btn.assign(**{x: btn[x] * f for x in btn.columns if x != "kVA"}).rename(columns=TF.NOME_OPCAO)
        st.dataframe(t, hide_index=True, **_VAZIO, key=_chave("d_btn"), height=36 * 14 + 3,
                     column_config={"kVA": _num("kVA", 2), "€/dia": _num("Potência (€/dia)", 4),
                                    **{x: _num(x, 4) for x in TF.NOME_OPCAO.values()}}, **_LARGO)
        st.caption(f"BTN, em €/kWh, com K do agente de {n(kb, 1)} €/MWh.")
    with b:
        t = nb.assign(**{x: nb[x] * f for x in TF.PERIODOS}).rename(columns={"linha": "Linha", **PD.NOME_PERIODO})
        st.dataframe(t, hide_index=True, **_VAZIO, key=_chave("d_nb"),
                     column_config={x: _num(x, 4) for x in PD.NOME_PERIODO.values()}, **_LARGO)
        st.caption(f"BTE e MT, em €/kWh, com K do agente de {n(km, 1)} €/MWh. As TAR de potência faturam-se à parte.")
        kib, kin = calc.k(c["produto"], int(c["prazo"]), e.get("proprio") or None)
        st.caption(f"K interno: {n(kib, 1)} €/MWh em BTN e {n(kin, 1)} em BTE e MT · margem de "
                   f"{n(100 * w['par']['margem'][str(c['prazo'])], 1)}% sobre o OMIE.")
    with st.expander("Do livro «Novos preços» ao método daqui: o que cada correção muda no custo do OMIE"):
        l = st.columns(2)
        prazo = l[0].selectbox("Prazo (meses)", TF.PRAZOS, key=_chave("pas_p"))
        ln = l[1].selectbox("Linha da ficha", TF.LINHAS_NBTN, format_func=TF.NOME_LINHA.get, key=_chave("pas_l"))
        par = {k: v for k, v in w["par"].items() if k != "metodo"}
        ps = _passos(assinatura, json.dumps(par, sort_keys=True), prazo, ln, q)
        st.dataframe(ps.rename(columns={"passo": "Passo", **PD.NOME_PERIODO}), hide_index=True, key=_chave("passos"),
                     column_config={"Passo": st.column_config.TextColumn(width="large"),
                                    **{x: _num(x, 1) for x in PD.NOME_PERIODO.values()}}, **_LARGO)
        st.caption("Em €/MWh, sem margem nem K. Cada linha junta uma correção às de cima.")


# ---------------------------------------------------------------------------
# 5 · Exportar
# ---------------------------------------------------------------------------
def _exportar(w: dict, calc: TF.Calculo, comp: pd.DataFrame, ficha: bytes, maus: list[str], avisos: list[str]) -> None:
    st.markdown("**As datas da ficha**")
    l = st.columns(4)
    for k, (c, nome) in enumerate(LA.DATAS.items()):
        w["datas"][c] = l[k % 4].date_input(nome, _data(w["datas"][c]), format="DD/MM/YYYY", key=_chave(f"d_{c}")).isoformat()
    # as datas mudaram agora: os problemas delas conferem-se outra vez
    maus2, _ = LA.problemas(w, calc, comp, None, dt.date.today())
    maus = list(dict.fromkeys([m for m in maus if m in maus2] + maus2))
    for m in maus:
        st.error(m)
    visto = True
    if avisos:
        with st.expander(f"⚠️ A confirmar antes de exportar ({len(avisos)})", expanded=True):
            for a in avisos:
                st.markdown(f"- {a}")
        visto = st.checkbox("Vi estes avisos e os preços estão certos", key=_chave("visto_" + hashlib.md5("|".join(avisos).encode()).hexdigest()[:8]))
    marca = _marca(json.dumps(w, sort_keys=True, default=str).encode() + _marca(ficha).encode())
    pronta = st.session_state.get("lan_pronta") or {}
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Ficha de Produtos**")
        cat = LA.ativo(w)
        st.caption(f"{sum(len(e['cartoes']) for e in cat)} tarifários em {len(cat)} folhas. O ficheiro relê-se e confere-se com os preços antes de "
                   "ficar pronto; não leva margens nem K internos.")
        if st.button("Preparar a Ficha de Produtos", key=_chave("preparar"), disabled=bool(maus) or not visto, type="primary"):
            try:
                with st.spinner("A escrever e a conferir a ficha…"):
                    pronta = {"marca": marca, "ficha": LA.exportar_ficha(w, calc, ficha), "contas": LA.folha_de_calculo(w, calc, comp)}
            except (FX.ErroDaFicha, TF.ErroDeTarifa) as e:
                st.error(f"A ficha não se escreveu: {e}")
                pronta = {}
            st.session_state["lan_pronta"] = pronta
        if pronta.get("marca") == marca:
            nome = LA.nome_do_ficheiro(w)
            st.success("A ficha está pronta e conferida.")
            st.download_button(f"Descarregar «{nome}.xlsx»", pronta["ficha"], file_name=f"{nome}.xlsx", mime=XLSX, key=_chave("dl_ficha"))
            st.download_button("Descarregar as contas (uso interno)", pronta["contas"], mime=XLSX, key=_chave("dl_contas"),
                               file_name=f"Contas do lançamento {LA.nome_mes(_data(w['mes']))}.xlsx",
                               help="Cotações, previsão, custos, K e comparação, para arquivo. Tem margens: não é para enviar.")
        elif pronta:
            st.info("Alguma coisa mudou desde que a ficha se preparou: prepara-a outra vez.")
    with c2:
        st.markdown("**Quadro da ERSE**")
        if comp.empty:
            st.caption("Sem tarifários com preço de energia.")
            return
        rot = {(r.i, r.j): r.titulo for r in comp.itertuples()}
        i, j = st.selectbox("Tarifário a comunicar", list(rot), format_func=rot.get, key=_chave("erse"))
        k0 = LA._k_do_cartao(w["catalogo"][i]["cartoes"][j])[0]
        k = st.number_input("K do agente em BTN (€/MWh)", value=k0, step=0.5, key=_chave(f"erse_k_{i}_{j}"))
        if not maus and visto:
            nome = rot[(i, j)].replace("·", "-").replace(":", "")
            st.download_button("Descarregar o quadro da ERSE", LA.exportar_erse(w, calc, i, j, k), mime=XLSX, key=_chave("dl_erse"),
                               file_name=f"Tabela ERSE {nome}.xlsx")
        st.caption("A energia e a potência de BTN nas quatro formas de pagamento, como na tabela que se envia todos os meses.")
