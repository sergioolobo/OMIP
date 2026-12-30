"""
omip_tab.py — a aba «OMIP»: os futuros de eletricidade de Portugal e de Espanha
==============================================================================
Quanto custa hoje a eletricidade a entregar nos próximos meses, trimestres e anos; como esses
preços mudaram; se o mercado acertou no que o OMIE veio a dar; e, em Espanha, o solar ao lado da carga base.

Chama-a o 07_dashboard.py. As contas estão no omip_dados.py; os dados chegam todos os dias às 19:00 (omip_publico.py), cifrados
com a palavra-passe da equipa. Cada secção é um fragmento: mudar um filtro só refaz essa secção, e não o dashboard todo.
"""
from __future__ import annotations

import html
from functools import partial
from urllib.parse import quote

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import omip_dados as OD
import tema
import trading_dados as TD
import trading_publico as TP
import trading_tab as TT
from trading_dados import n

# Verde e vermelho têm um só sentido em toda a aba: mais barato e mais caro, para quem compra energia. Por isso não são de nenhuma zona nem do OMIE.
COR = tema.Cores({"pt": ("#2a78d6", "#338ced"), "es": ("#eb6834", "#e76624"), "omie": ("#2D2D2D", "#E6E3E1"), "barato": ("#0a7a2f", "#4cbf6b"), "caro": ("#c73231", "#f0807c"),
                  "tenue": ("#6b6a66", "#a5a2a0"), "legenda": ("rgba(255,255,255,.85)", "rgba(26,23,24,.85)")})
AREA = tema.Cores({"barato": ("rgba(26,152,80,.20)", "rgba(76,191,107,.24)"), "caro": ("rgba(215,48,39,.18)", "rgba(240,128,124,.24)")})
FUNDO = tema.Cores({"barato": ("#1a9850", "#2fa858"), "caro": ("#d73027", "#d9534c")})
CHEIO = 50                                          # % de desvio a partir da qual a célula já não carrega mais
# a ordem é fixa: as vizinhas distinguem-se
LINHAS = tema.Escala(("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#e34948"), ("#338ced", "#e76624", "#00a888", "#d28e05", "#9887ef", "#eb6263"))
FAIXAS = tema.Escala(("rgba(232,97,26,.07)", "rgba(120,120,120,.05)"), ("rgba(242,140,82,.08)", "rgba(255,255,255,.035)"))
CONTRATOS_MAX = 36
QUADROS = {"sol": "Espanha, solar", "es": "Espanha, baseload"}
PARADO = 5                                          # dias sem uma sessão nova: o normal são três, e cinco na Páscoa
_PERIODOS = {"1 mês": 1, "3 meses": 3, "6 meses": 6, "12 meses": 12, "Tudo": None}
_INDICE = "Índice 12 meses"
_ESTILO = """<style>
.omip-cartoes{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:2px 0 6px}
.omip-cartao{background:var(--n-painel);border:1px solid var(--n-painel-borda);border-radius:8px;padding:12px 14px;position:relative}
.omip-cartao h6{margin:0;font-size:.8rem;font-weight:600;color:var(--n-destaque);padding:0}
.omip-cartao .quem{font-size:.78rem;color:var(--n-tinta2)}
.omip-cartao .valor{font-size:1.55rem;font-weight:650;color:var(--n-tinta);line-height:1.35;white-space:nowrap}
.omip-cartao .valor small{font-size:.8rem;font-weight:400;color:var(--n-tinta2)}
.omip-cartao .muda{font-size:.78rem;white-space:nowrap}
.omip-cartao img{width:100%;height:34px;display:block;margin-top:6px}
.omip-duas{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(540px,100%),1fr));gap:6px 32px}
.omip-duas h5{margin:6px 0 4px;font-size:1.05rem;font-weight:600}
@media (max-width:640px){.omip-t :is(th,td):nth-child(n+5):not([colspan]){display:none}}
.omip-t{width:100%;border-collapse:collapse;font-size:.82rem;font-variant-numeric:tabular-nums}
.omip-t th{text-align:right;font-weight:600;color:var(--n-tinta2);border-bottom:1px solid var(--n-linha-forte);padding:6px;font-size:.76rem;white-space:nowrap}
.omip-t td{text-align:right;border-bottom:1px solid var(--n-linha);padding:5px 6px;white-space:nowrap}
.omip-t th:nth-child(-n+2),.omip-t td:nth-child(-n+2){text-align:left}
.omip-t td:nth-child(2){white-space:normal;color:var(--n-tinta2)}
.omip-t tr.tipo td{background:var(--n-painel);color:var(--n-destaque);font-weight:650;border-bottom:1px solid var(--n-painel-borda)}
.omip-t tr:not(.tipo):hover td{background:var(--n-realce)}
.omip-t .v{font-weight:650;color:var(--n-tinta)}
.omip-t .min{color:var(--n-tenue);font-size:.74rem}
.omip-t img{width:84px;height:22px;vertical-align:middle}
.omip-regra{margin:0;font-size:.88rem;color:var(--n-tinta)}
.omip-regra b{display:inline-block;width:11px;height:11px;border-radius:50%;margin:0 5px 0 8px;vertical-align:-1px}
.omip-faixa{display:block;position:relative;height:4px;margin:4px 4px 3px;border-radius:2px;background:var(--n-regua)}
.omip-faixa i{position:absolute;top:-2px;width:2px;height:8px;margin-left:-1px;background:var(--n-regua-traco)}
.omip-faixa b{position:absolute;top:-3px;width:10px;height:10px;margin-left:-5px;border-radius:50%;box-shadow:0 0 0 1.5px var(--n-pagina)}
.omip-dica{position:relative;cursor:help}
.omip-dica>.balao{display:none;position:absolute;z-index:50;right:0;top:100%;background:var(--n-balao);color:var(--n-tinta);border:1px solid var(--n-balao-borda);border-radius:6px;
 padding:8px 10px;font-size:.76rem;font-weight:400;line-height:1.45;text-align:left;white-space:normal;width:250px;box-shadow:0 4px 14px var(--n-sombra)}
.omip-cartao.omip-dica>.balao{left:0;right:auto;width:290px}
.omip-cartao.omip-dica:last-child>.balao{left:auto;right:0}
.omip-dica:hover>.balao,.omip-dica:focus>.balao{display:block}
</style>"""

FAQ = [
    ("O que é o OMIP?", "É a bolsa de derivados do mercado ibérico de eletricidade (MIBEL). Enquanto o OMIE faz o preço da energia para o dia seguinte, no OMIP "
     "negoceia-se hoje a energia a entregar daqui a meses ou anos."),
    ("O que é um futuro de eletricidade?", "Um compromisso de comprar ou vender energia num período futuro a um preço fixado agora. Na prática serve para fixar um "
     "custo: se o OMIE ficar mais caro do que o preço do contrato, quem comprou o futuro recebe a diferença; se ficar mais barato, paga-a."),
    ("O que quer dizer carga base?", "A mesma potência em todas as horas do período, de dia e de noite, dias úteis e fins de semana (em inglês, baseload). Todos os preços desta "
     "página são de carga base, menos os da tabela solar. Um cliente com outro perfil paga mais ou menos do que isto, conforme as horas em que consome."),
    ("O que são os contratos solares?", "São futuros sobre a energia que uma central solar de 1 MW entregaria em Espanha: muita ao meio do dia e no verão, nenhuma à noite. O preço é a média do "
     "mercado nessas horas, pesada pela produção esperada em cada uma. Com muita energia solar no mercado fica abaixo do da carga base, porque é quando há mais sol que a energia vale "
     "menos, e a distância entre os dois diz quanto o mercado espera que o sol desvalorize essas horas. O OMIP só os tem para Espanha."),
    ("Como se leem os nomes dos contratos?", "M é um mês (M Jan-27), Q um trimestre (Q1-27) e YR um ano (YR-27). "
     "O número no fim é o ano da entrega."),
    ("De onde vem o preço, se nesse dia ninguém negociou?", "É o preço de fecho que o OMIP publica no fim de cada sessão para todos os contratos abertos, com ou sem negócios. "
     "É com ele que se valorizam as posições de quem os tem. Num contrato com pouca liquidez é mais uma avaliação do que um preço a que se consiga comprar."),
    ("O que é a curva forward?", "Os preços de hoje postos por ordem de entrega. Na vista contínua, cada dia dos 12 meses a seguir leva o preço do contrato mais curto que o "
     "cobre: primeiro os mensais, depois os trimestrais e o anual. Os degraus são as passagens de um contrato ao seguinte."),
    ("O que é o índice de 12 meses?", "Um só número para «quanto custa o próximo ano»: o preço médio dos 12 meses a seguir ao da sessão, contando os dias de cada mês. Usa o "
     "contrato trimestral quando o trimestre cabe inteiro nesses 12 meses e o mensal nos meses soltos; um mês ainda sem cotação leva a do trimestre em que está. A janela "
     "anda um mês no início de cada mês, e o índice pode dar um salto nesse dia sem o mercado se ter mexido."),
    ("Os futuros são uma previsão do OMIE?", "Não exatamente. São o preço a que hoje se aceita comprar e vender, e levam também o prémio de quem quer deixar de correr o risco. "
     "A secção «Expectativa e realizado» mostra quanto erraram: mais quanto mais longe está a entrega."),
    ("O que quer dizer um desvio positivo na expectativa?", "Que o futuro esteve mais caro do que o OMIE veio a dar: quem fixou o preço nessa altura pagou mais do que pagaria "
     "no mercado diário, e a célula está a vermelho. Negativo, a verde, é o contrário: fixar compensou. Quanto maior o desvio, mais carregada a cor."),
    ("Porque é que Portugal e Espanha têm preços diferentes?", "São dois contratos, um para cada zona. O OMIE dá quase sempre o mesmo preço às duas, e só as separa quando a "
     "ligação entre os países não chega para a energia que quer passar. A diferença entre os futuros é o que o mercado espera dessas horas."),
    ("Porque é que faltam contratos?", "Os diários, os semanais, os de fim de semana, os de longo prazo do tipo PPA e os de ponta também existem no OMIP, mas não "
     "entram aqui. O mês, o trimestre e o ano que já começaram também não aparecem: o OMIP deixa de os cotar quando a entrega começa."),
    ("Quando é que isto se atualiza?", "Todos os dias às 19:00. O OMIP publica o boletim quase sempre entre as 18:00 e as 19:00; se se atrasar, a página volta a tentar de meia em "
     "meia hora. Aos fins de semana e nos feriados do OMIP não há sessão."),
]


# ---------------------------------------------------------------------------
# Dados e entrada
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="A abrir as cotações do OMIP…", max_entries=2)
def _quadros(assinatura: str, palavra: str) -> dict:
    return OD.quadros(OD.ler(palavra))


@st.cache_data(show_spinner=False, max_entries=6)
def _expectativa(assinatura: str, tipo: str, _q: dict) -> pd.DataFrame:
    return OD.expectativa(_q, tipo)


def _obter() -> dict | None:
    origem = OD.origem()
    if origem is None:
        st.info("Ainda não há cotações do OMIP neste servidor.")
        return None
    assinatura = OD.assinatura()
    if origem == "claro":
        return _quadros(assinatura, "")
    for chave in ("omip_palavra", "trading_palavra", "pricing_palavra"):        # a palavra-passe da equipa é a mesma em todas as abas
        if st.session_state.get(chave):
            try:
                return _quadros(assinatura, st.session_state[chave])
            except TD.PalavraErrada:
                if chave == "omip_palavra":
                    st.session_state.pop(chave)
    st.markdown("#### 🔒 Área reservada à equipa da NOSSA Energia")
    st.caption("As cotações do OMIP só se abrem com a palavra-passe da equipa (a mesma do Dashboard Trading).")
    with st.form("omip_entrada"):
        tentativa = st.text_input("Palavra-passe", type="password")
        if st.form_submit_button("Entrar") and tentativa:
            try:
                _quadros(assinatura, tentativa)
            except TD.PalavraErrada:
                st.error("Palavra-passe errada.")
            else:
                st.session_state["omip_palavra"] = tentativa
                st.session_state.setdefault("trading_palavra", tentativa)
                st.rerun()
    return None


# ---------------------------------------------------------------------------
# Peças
# ---------------------------------------------------------------------------
def _traco(s: pd.Series, cor: str, largura: int, altura: int) -> str:
    """A tendência numa linha pequena."""
    v = list(s)
    if len(v) < 2:
        return ""
    menor, amplo = min(v), (max(v) - min(v)) or 1
    x = [3 + i * (largura - 6) / (len(v) - 1) for i in range(len(v))]
    y = [3 + (altura - 6) * (1 - (k - menor) / amplo) for k in v]
    pontos = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {largura} {altura}" preserveAspectRatio="none"><polyline points="{pontos}" fill="none" '
           f'stroke="{cor}" stroke-width="1.6" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>')
    return f'<img alt="" src="data:image/svg+xml,{quote(svg)}">'      # o Streamlit tira os <svg> das páginas, mas não as imagens


def _cor(muda: float) -> str:
    """Para quem compra energia, subir é mau."""
    return COR["caro"] if muda > OD.IGUAL else COR["barato"] if muda < -OD.IGUAL else COR["tenue"]


def _seta(muda: float) -> str:
    return "▲" if muda > OD.IGUAL else "▼" if muda < -OD.IGUAL else "="


def _fundo(pct: float) -> str:
    """O fundo de uma célula: verde se o desvio é negativo, vermelho se é positivo, mais carregado quanto maior."""
    if pd.isna(pct) or abs(pct) < 0.05:
        return ""
    forca = 0.10 + 0.38 * min(abs(pct) / CHEIO, 1)
    papel, cor = ([int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (tema.PAGINA["pagina"], FUNDO["caro" if pct > 0 else "barato"]))
    return "background-color: #" + "".join(f"{round(p + (c - p) * forca):02x}" for p, c in zip(papel, cor))


def _pinta(fig: go.Figure, x, baixo, cima, base, barato: str, caro: str, **kw) -> None:
    """A área entre a linha e a base: verde onde a linha está por baixo, vermelho onde está por cima. Chama-se antes de desenhar as linhas."""
    nada = dict(mode="lines", line=dict(width=0), hoverinfo="skip", **kw)
    for lado, y, nome in (("barato", baixo, barato), ("caro", cima, caro)):
        if (abs(pd.Series(y).to_numpy(float) - pd.Series(base).to_numpy(float)) > OD.IGUAL).any():
            fig.add_trace(go.Scatter(x=x, y=base, showlegend=False, **nada))
            fig.add_trace(go.Scatter(x=x, y=y, name=nome, fill="tonexty", fillcolor=AREA[lado], **nada))


def _balao(*linhas: str) -> str:
    return '<span class="balao">' + "<br>".join(html.escape(l) for l in linhas) + "</span>"


def _eixos(fig: go.Figure, altura: int, legenda: bool = True) -> go.Figure:
    fig = TT._fig(fig, altura, legenda)
    fig.update_yaxes(title_text="€/MWh", tickformat=",.0f")
    fig.update_xaxes(tickformat="%d/%m/%y", hoverformat="%d/%m/%Y")
    return fig


def _so(fig: go.Figure, chave: str) -> None:
    TT._mostra(fig, chave)


# ---------------------------------------------------------------------------
# Os números do topo
# ---------------------------------------------------------------------------
def _cartoes(q: dict, hoje: pd.Timestamp) -> None:
    st.markdown("##### Portugal, carga base")
    saida = []
    for c in OD.cartoes(q, hoje):
        cor = _cor(c["muda"])
        saida.append(
            f'<div class="omip-cartao omip-dica" tabindex="0"><h6>{html.escape(c["titulo"])}</h6><div class="quem">{html.escape(c["curto"])}</div>'
            f'<div class="valor">{n(c["valor"], 2)} <small>€/MWh</small></div>'
            f'<div class="muda" style="color:{cor}">{_seta(c["muda"])} {n(c["muda"], 2, True)} €/MWh em {c["sessoes"]} sessões</div>'
            f'{_traco(c["serie"], cor, 200, 34)}{_balao(c["ajuda"])}</div>')
    st.html(_ESTILO + f'<div class="omip-cartoes">{"".join(saida)}</div>')


# ---------------------------------------------------------------------------
# Curva forward
# ---------------------------------------------------------------------------
@st.fragment
def _curva(q: dict, hoje: pd.Timestamp) -> None:
    st.subheader("Curva forward: quanto custa cada período")
    sessao = q["sessoes"][-1]
    c1, c2 = st.columns([3, 2])
    vistas = {"Contínua (12 meses)": None, **{v: k for k, v in OD.TIPOS.items()}}
    vista = c1.segmented_control("Ver", list(vistas), default="Contínua (12 meses)", key="omip_vista") or "Contínua (12 meses)"
    com = c2.segmented_control("Comparar com há", ["Não comparar", *OD.COMPARAR], default="Não comparar", key="omip_comparar") or "Não comparar"
    antes = OD.sessao_ate(q, sessao - OD.COMPARAR[com]) if com in OD.COMPARAR else None
    if vista == "Contínua (12 meses)":
        fig, nota, mudou = _continua(q, sessao, hoje, antes)
    else:
        fig, nota, mudou = _por_tipo(q, sessao, hoje, antes, vistas[vista])
    if fig is None:
        st.info(nota)
        return
    if mudou:
        st.markdown(f"Face a {antes:%d/%m/%Y}, em Portugal: {mudou}.")
    _so(fig, "omip_curva")
    st.caption(nota + (f" Tracejado: a sessão de {antes:%d/%m/%Y}." if antes is not None else ""))


def _continua(q, sessao, hoje, antes):
    de = OD.inicio_da_curva(sessao, hoje)
    agora = OD.curva(q, sessao, de)
    if agora["pt"].notna().sum() == 0:
        return None, "A última sessão não tem contratos por entregar.", ""
    fig = go.Figure()

    def linha(c, z, nome, **kw):
        return go.Scatter(x=c.index, y=c[z], name=nome, mode="lines", line=dict(color=COR[z], width=2, **kw), line_shape="hv", connectgaps=False,
                          customdata=[q["contratos"].at[k, "curto"] if k else "" for k in c["contrato"]],
                          hovertemplate="%{y:,.2f} €/MWh (%{customdata})")

    mudou = ""
    if antes is not None:
        velha = OD.curva(q, antes, de)
        a, b = agora["pt"], velha["pt"].where(agora["pt"].notna())
        a = a.where(b.notna())
        _pinta(fig, a.index, a.clip(upper=b), a.clip(lower=b), b, "Mais barato agora", "Mais caro agora", line_shape="hv")
        muda = (a - b).mean()
        if pd.notna(muda):
            mudou = "estes 12 meses estão em média " + OD.colorido(muda, f"{n(abs(muda), 2)} €/MWh mais {'caros' if muda > 0 else 'baratos'}")
    fig.add_trace(linha(agora, "es", "Espanha"))
    if antes is not None:
        fig.add_trace(linha(velha, "pt", f"Portugal a {antes:%d/%m/%Y}", dash="dot"))
    fig.add_trace(linha(agora, "pt", "Portugal"))
    fig = _eixos(fig, 400)
    for k, (a, b, tipo) in enumerate(OD.trocos(agora)):
        fig.add_vrect(x0=a, x1=b + OD.UM_DIA, fillcolor=FAIXAS[k % 2], line_width=0, layer="below")
        if (b - a).days >= 20:                          # numa faixa estreita o nome não cabe; está no texto por cima de cada ponto
            fig.add_annotation(x=a + (b - a) / 2, y=1, yref="paper", yanchor="top", text=OD.TIPOS[tipo], showarrow=False, font=dict(size=11, color=COR["tenue"]))
    fig.update_layout(legend_traceorder="reversed")
    return fig, "Cada dia leva o preço do contrato mais curto que o cobre: o mensal, senão o trimestral, senão o anual.", mudou


def _por_tipo(q, sessao, hoje, antes, tipo):
    d = OD.por_entregar(OD.na_sessao(q, sessao), sessao, hoje)
    d = d[d["tipo"] == tipo]
    if d.empty:
        return None, f"Não há contratos {OD.TIPOS[tipo].lower()} por entregar nesta sessão.", ""
    nomes = d["curto"]
    fig = go.Figure()
    velha = OD.na_sessao(q, antes).reindex(d.index) if antes is not None else None
    for z in ("pt", "es"):
        fig.add_trace(TT._linha(nomes, d[z], OD.ZONAS[z], COR[z], "€/MWh", 2, mode="lines+markers"))
        if velha is not None and velha[z].notna().any():
            fig.add_trace(TT._linha(nomes, velha[z], f"{OD.ZONAS[z]} a {antes:%d/%m/%Y}", COR[z], "€/MWh", 2, tracejado="dot"))
    mudou = ""
    if velha is not None:
        muda = (d["pt"] - velha["pt"]).dropna()
        if len(muda):                                   # por baixo do ponto se desceu e por cima se subiu, para não tapar a linha antiga
            for c, m in muda.items():
                fig.add_annotation(x=nomes[c], y=d.at[c, "pt"], text=f"<b>{_seta(m)} {n(abs(m), 2)}</b>", showarrow=False, yshift=20 if m > 0 else -22,
                                   bgcolor=COR["legenda"], borderpad=1, font=dict(size=12, color=_cor(m)))
            desceram, subiram = int((muda < -OD.IGUAL).sum()), int((muda > OD.IGUAL).sum())
            mudou = " e ".join(OD.colorido(lado, f"{k} {'contrato' if k == 1 else 'contratos'} mais {'caro' if lado > 0 else 'barato'}{'' if k == 1 else 's'}")
                               for lado, k in ((-1, desceram), (1, subiram)) if k) or "nenhum contrato mudou de preço"
    fig = _eixos(fig, 400)
    fig.update_xaxes(type="category", tickformat=None, hoverformat=None)
    return fig, f"Preço de fecho dos contratos {OD.TIPOS[tipo].lower()} na sessão de {sessao:%d/%m/%Y}, por ordem de entrega.", mudou


# ---------------------------------------------------------------------------
# Evolução
# ---------------------------------------------------------------------------
def _cores(escolhidos: list[str]) -> dict[str, str]:
    """A cor de cada contrato não muda quando se tira ou se junta outro."""
    lugares = {c: k for c, k in st.session_state.get("omip_cores", {}).items() if c in escolhidos}
    for c in escolhidos:
        if c not in lugares:
            lugares[c] = next(k for k in range(len(LINHAS)) if k not in lugares.values())
    st.session_state["omip_cores"] = lugares
    return {c: LINHAS[k] for c, k in lugares.items()}


@st.fragment
def _evolucao(q: dict, hoje: pd.Timestamp) -> None:
    st.subheader("Evolução: como os preços mudaram")
    sessao = q["sessoes"][-1]
    c1, c2, c3 = st.columns([3, 1.6, 1.5])
    tipos = {_INDICE: None, **{v: k for k, v in reversed(OD.TIPOS.items())}}
    tipo = c1.segmented_control("Contrato", list(tipos), default="Anuais", key="omip_ev_tipo") or "Anuais"
    zona = c2.segmented_control("Zona", ["Portugal", "Espanha", "Ambas"], default="Portugal", key="omip_ev_zona") or "Portugal"
    zonas = {"Portugal": ["pt"], "Espanha": ["es"], "Ambas": ["pt", "es"]}[zona]
    quais = "Em negociação"
    if tipo != _INDICE:
        quais = c3.selectbox("Mostrar contratos", ["Em negociação", "Terminados", "Todos"], key="omip_ev_quais")
    periodo = st.segmented_control("Período das sessões", list(_PERIODOS), default="Tudo" if quais == "Terminados" else "6 meses",
                                   key=f"omip_ev_periodo_{quais == 'Terminados'}") or "Tudo"
    desde = sessao - pd.DateOffset(months=_PERIODOS[periodo]) if _PERIODOS[periodo] else q["sessoes"][0]

    linhas = []                                         # (série, nome, cor, tracejado)
    if tipo == _INDICE:
        for z in zonas:
            linhas.append((q["indice"][z], OD.ZONAS[z], COR[z], None))
        nota = "O preço médio dos 12 meses civis a seguir ao de cada sessão, pesado pelos dias. No início de cada mês a janela anda um mês."
    else:
        escolhidos = _escolher(q, tipos[tipo], quais, hoje)
        if not escolhidos:
            return
        cores, todas = _cores(escolhidos), OD.series(q, escolhidos)
        for c in escolhidos:
            for z in zonas:
                linhas.append((todas[c][z], q["contratos"].at[c, "curto"] + (" (ES)" if zona == "Ambas" and z == "es" else ""), cores[c],
                               "dot" if zona == "Ambas" and z == "es" else None))
        nota = "O preço de fecho de cada contrato em cada sessão, até a entrega começar."
    fig = go.Figure()
    for s, nome, cor, tracejado in linhas:
        s = s[s.index >= desde].dropna()
        if len(s):
            fig.add_trace(TT._linha(s.index, s, nome, cor, "€/MWh", 2, tracejado=tracejado, mode="lines" if len(s) > 1 else "markers"))
    if not fig.data:
        st.info("Estes contratos não tiveram cotação no período escolhido: alarga o período das sessões.")
        return
    _so(_eixos(fig, 400), "omip_evolucao")
    st.caption(nota + (" Tracejado: Espanha." if zona == "Ambas" and tipo != _INDICE else ""))


def _escolher(q, tipo, quais, hoje) -> list[str]:
    c = OD.disponiveis(q, tipo, quais, hoje)
    if c.empty:
        st.info("Não há contratos destes.")
        return []
    primeiro, ultimo = c["inicio"].min().date(), c["fim"].max().date()
    c1, c2, _ = st.columns([1, 1, 3])
    chave = f"{tipo}_{quais}_{ultimo}"
    limites = dict(min_value=primeiro, max_value=ultimo, format="DD/MM/YYYY")
    de = pd.Timestamp(c1.date_input("Entrega de", primeiro, key=f"omip_ev_de_{chave}", **limites))
    ate = pd.Timestamp(c2.date_input("Até", ultimo, key=f"omip_ev_ate_{chave}", **limites))
    c = c[(c["fim"] >= de) & (c["inicio"] <= ate)]
    if c.empty:
        st.info("Não há contratos com entrega nesse intervalo.")
        return []
    total, c = len(c), c.tail(CONTRATOS_MAX) if quais != "Em negociação" else c.head(CONTRATOS_MAX)
    omissao = list(c.index[:4] if quais == "Em negociação" else c.index[-4:])
    escolhidos = st.pills(f"Contratos (até {len(LINHAS)})", list(c.index), selection_mode="multi", default=omissao, format_func=c["curto"].to_dict().get,
                          key=f"omip_ev_contratos_{chave}_{de:%Y%m%d}_{ate:%Y%m%d}")
    if total > len(c):
        st.caption(f"{n(total)} contratos no intervalo; estão aqui os {len(c)} mais recentes. Para os outros, muda as datas de entrega.")
    if len(escolhidos) > len(LINHAS):
        st.caption(f"No gráfico estão os primeiros {len(LINHAS)}: tira algum para ver os outros.")
    if not escolhidos:
        st.info("Escolhe pelo menos um contrato.")
    return sorted(escolhidos, key=list(c.index).index)[:len(LINHAS)]


# ---------------------------------------------------------------------------
# Expectativa e realizado
# ---------------------------------------------------------------------------
def _da_tabela(tabela: str, caixa: str, nomes: list[str]) -> None:
    linhas = st.session_state[tabela].selection.rows
    if linhas:
        st.session_state[caixa] = nomes[linhas[0]]


@st.fragment
def _acerto(q: dict, assinatura: str) -> None:
    st.subheader("Expectativa e realizado: o OMIP acertou?")
    st.caption("Só períodos já fechados, em Portugal: o que o mercado pedia antes da entrega contra a média do OMIE nesses dias.")
    c1, c2, c3 = st.columns([2, 2, 2])
    nome = c1.segmented_control("Períodos", ["Mensais", "Trimestrais", "Anuais"], default="Mensais", key="omip_ac_tipo") or "Mensais"
    tipo = next(k for k, v in OD.TIPOS.items() if v == nome)
    t = _expectativa(assinatura, tipo, q)
    if t.empty:
        st.info("Ainda não há períodos fechados deste tipo.")
        return
    quantos = c3.segmented_control("Mostrar na tabela", ["6", "12", "24", "Todos"], default="12", key="omip_ac_quantos") or "12"
    caixa = f"omip_ac_periodo_{tipo}"
    if st.session_state.get(caixa) not in set(t["contrato"]):
        st.session_state[caixa] = t["contrato"].iloc[0]
    escolhido = c2.selectbox("Período", list(t["contrato"]), format_func=t.set_index("contrato")["periodo"].to_dict().get, key=caixa)
    l = t[t["contrato"] == escolhido].iloc[0]
    st.markdown(OD.frase(l))

    s = OD.serie(q, escolhido)["pt"].dropna()
    s = s[s.index < l["inicio"]]
    fig, (baixo, cima) = go.Figure(), OD.areas(s, l["real"])
    _pinta(fig, baixo.index, baixo, cima, [l["real"]] * len(baixo), "Mais barato do que o OMIE", "Mais caro do que o OMIE")
    fig.add_trace(TT._linha(s.index, s, "Cotação no OMIP", COR["pt"], "€/MWh", 2, mode="lines" if len(s) > 1 else "markers"))
    fig.add_trace(TT._linha([s.index[0], l["fim"]], [l["real"]] * 2, "Média do OMIE no período", COR["omie"], "€/MWh", 2, tracejado="dash"))
    fig = _eixos(fig, 360)
    fig.add_vline(x=l["inicio"], line=dict(color=COR["tenue"], width=1, dash="dot"))
    fig.add_annotation(x=l["inicio"], y=1, yref="paper", yanchor="bottom", text="início da entrega", showarrow=False,
                       font=dict(size=11, color=COR["tenue"]))
    _so(fig, "omip_acerto")

    v = t if quantos == "Todos" else t.head(int(quantos))
    b = OD.balanco(v)
    st.markdown("Última cotação contra o OMIE: " + " ".join(
        f":{cor}-background[**{quantas}** {'período' if quantas == 1 else 'períodos'} {texto}]" for cor, quantas, texto in (
            ("green", b["abaixo"], "em que o futuro ficou mais barato: fixar compensou"), ("red", b["acima"], "em que ficou mais caro: compensou o OMIE")) if quantas))
    numero = st.column_config.NumberColumn                  # o formato vem do _colorir: o das colunas só sabe escrever com ponto
    tabela = f"omip_ac_tabela_{tipo}_{quantos}"
    st.dataframe(_colorir(v), hide_index=True, key=tabela, selection_mode="single-row", on_select=partial(_da_tabela, tabela, caixa, list(v["contrato"])),
                 height=min(38 + 35 * len(v), 460),
                 column_config={
                     "periodo": st.column_config.TextColumn("Período"),
                     "final": numero("Última cotação (€/MWh)", help="O preço de fecho da última sessão antes de a entrega começar. Verde: abaixo do OMIE. Vermelho: acima."),
                     "real": numero("OMIE realizado (€/MWh)", help="A média de todas as horas do período em Portugal."),
                     "desvio": numero("Desvio da última", help="Última cotação menos o OMIE. Positivo: o futuro estava caro."),
                     "desvio_pct": numero("Em %", help="O desvio da última cotação em percentagem do OMIE. É ele que dá a força da cor."),
                     "medio": numero("Desvio médio", help="A média de todas as cotações do contrato menos o OMIE."),
                     "sessoes": numero("Sessões")}, **TT._LARGO)
    onde = f"{n(abs(b['medio']), 2)} €/MWh {'acima' if b['medio'] > 0 else 'abaixo'} do OMIE"
    st.caption(("Neste período" if b["n"] == 1 else f"Nestes {b['n']} períodos") + f", a última cotação ficou em média {onde}, com um erro médio de "
               f"{n(b['absoluto'], 2)} €/MWh para um lado ou para o outro: {b['abaixo']} abaixo e {b['acima']} acima. Escolhe uma linha para ver o percurso desse "
               "período no gráfico.")


def _colorir(v: pd.DataFrame):
    """A tabela da expectativa com os números à portuguesa e a cor em cada desvio. A da última cotação é a do desvio dela."""
    ultima, medio = v["desvio_pct"].map(_fundo), (100 * v["medio"] / v["real"]).map(_fundo)
    fundos = pd.DataFrame({"final": ultima, "desvio": ultima, "desvio_pct": ultima, "medio": medio})
    v = v[["periodo", "final", "real", "desvio", "desvio_pct", "medio", "sessoes"]]
    com_sinal = partial(n, casas=2, sinal=True)
    return (v.style.format({"final": partial(n, casas=2), "real": partial(n, casas=2), "desvio": com_sinal, "medio": com_sinal, "sessoes": n,
                            "desvio_pct": lambda p: n(p, 1, True) + " %"})
            .apply(lambda _: fundos.reindex(columns=v.columns, fill_value=""), axis=None))


# ---------------------------------------------------------------------------
# As tabelas
# ---------------------------------------------------------------------------
def _faixa(l) -> str:
    """O preço de hoje (ponto) entre o mínimo e o máximo dos 12 meses, com a média (traço)."""
    amplo = l.maximo - l.minimo
    if amplo <= OD.IGUAL:
        return ""
    onde = lambda v: 100 * min(max((v - l.minimo) / amplo, 0), 1)
    return (f'<span class="omip-faixa"><i style="left:{onde(l.media):.1f}%"></i><b style="left:{onde(l.valor):.1f}%;background:{_cor(l.valor - l.media)}"></b></span>')


def _tabela(q: dict, zona: str, hoje: pd.Timestamp) -> str:
    t = OD.quadro(q, zona, hoje)
    if t.empty:
        return '<p class="omip-regra">O boletim desta sessão não trouxe estes preços, ou não se conseguiram ler.</p>'
    linhas = []
    for tipo, titulo in OD.TIPOS.items():
        g = t[t["tipo"] == tipo]
        if g.empty:
            continue
        linhas.append(f'<tr class="tipo"><td colspan="6">{titulo}</td></tr>')
        for l in g.itertuples():
            if pd.isna(l.var):
                var = '<td title="Não teve cotação na sessão anterior">—</td>'
            else:
                var = (f'<td><span class="omip-dica" tabindex="0" style="color:{_cor(l.var)}">{_seta(l.var)} {n(abs(l.var), 2)}'
                       + _balao(f"{n(l.var, 2, True)} €/MWh face à sessão anterior ({n(l.valor - l.var, 2)} €/MWh)") + "</span></td>")
            if pd.isna(l.media):
                doze = f'<td title="Menos de {OD.SESSOES_MINIMO_12M} sessões">—</td>'
            else:
                longe = l.valor - l.media
                doze = (f'<td><span class="omip-dica" tabindex="0">{n(l.media, 2)} <span class="min">{n(l.minimo, 2)}–{n(l.maximo, 2)}</span>{_faixa(l)}'
                        + _balao(f"Média, mínimo e máximo das {n(l.sessoes)} sessões deste contrato desde {l.desde:%d/%m/%Y}.",
                                 f"Hoje está {n(abs(longe), 2)} €/MWh {'acima' if longe > 0 else 'abaixo'} da média ({n(100 * longe / l.media, 1, True)} %).")
                        + "</span></td>")
            s = l.tendencia
            muda = s.iloc[-1] - s.iloc[0]
            tend = "—" if len(s) < 2 else (
                f'<span class="omip-dica" tabindex="0">{_traco(s, _cor(muda), 84, 22)}'
                + _balao(f"Últimas {len(s)} sessões: entre {n(s.min(), 2)} e {n(s.max(), 2)} €/MWh.",
                         f"Numa semana: {_ou(l.semana)}. Num mês: {_ou(l.mes)}.") + "</span>")
            linhas.append(f'<tr><td>{l.contrato}</td><td>{l.descricao}</td><td class="v">{n(l.valor, 2)}</td>{var}{doze}<td>{tend}</td></tr>')
    return ('<table class="omip-t"><thead><tr><th>Contrato</th><th>Entrega</th><th>€/MWh</th><th>Variação</th><th>12 meses: média, mín–máx</th>'
            f'<th>Tendência</th></tr></thead><tbody>{"".join(linhas)}</tbody></table>')


def _ou(v: float) -> str:
    return "ainda não cotava" if pd.isna(v) else f"{n(v, 2, True)} €/MWh"


def _tabelas(q: dict, hoje: pd.Timestamp) -> None:
    st.subheader(f"Todos os contratos na sessão de {q['sessoes'][-1]:%d/%m/%Y}")
    st.html(_ESTILO + '<div class="omip-duas">' + "".join(f"<div><h5>{nome}</h5>{_tabela(q, z, hoje)}</div>" for z, nome in QUADROS.items()) + "</div>")
    st.caption("Preço de fecho em €/MWh. Solar: a energia entregue nas horas e nas quantidades de uma central solar; o OMIP só o cota para Espanha. Baseload: a mesma potência "
               "em todas as horas. Variação face à sessão anterior: verde desceu, vermelho subiu. Na barra dos 12 meses, o ponto é o preço de hoje entre o "
               "mínimo e o máximo e o traço é a média: verde está abaixo da média, vermelho acima. Passa o rato por cima dos números para ver mais.")


def _explicacoes(q: dict) -> None:
    st.subheader("Perceber os futuros")
    for pergunta, resposta in FAQ:
        with st.expander(pergunta):
            st.markdown(resposta)
    with st.expander("De onde vêm estes números"):
        meta = q["meta"]
        omie = q["omie"].index[-1] if len(q["omie"]) else None
        st.markdown("\n".join([
            f"- **Cotações:** o preço de fecho dos futuros de carga base de Portugal (FPB) e de Espanha (FTB) e dos solares de Espanha (FTS) no boletim de mercado diário do OMIP, de "
            f"{pd.Timestamp(meta['desde']):%d/%m/%Y} a {pd.Timestamp(meta['sessao']):%d/%m/%Y}: {n(meta['sessoes'])} sessões.",
            f"- **OMIE realizado:** o preço do mercado diário em Portugal, dos ficheiros públicos do OMIE" + (f", até {omie:%d/%m/%Y}." if omie is not None else "."),
            f"- **Última atualização:** {pd.Timestamp(meta['gerado']):%d/%m/%Y às %H:%M}, por um servidor da empresa. Não depende de nenhum computador do escritório.",
            "- Estes dados são para uso interno: o OMIP não permite republicá-los sem autorização."]))


# ---------------------------------------------------------------------------
def render() -> None:
    q = _obter()
    if q is None:
        return
    if q["cot"].empty:
        st.warning("O ficheiro das cotações do OMIP está vazio.")
        return
    hoje, sessao = pd.Timestamp(TP._agora().date()), q["sessoes"][-1]
    st.markdown("### Futuros de eletricidade no OMIP")
    st.caption(f"Preços de fecho da sessão de {sessao:%d/%m/%Y} ({OD.DIAS[sessao.weekday()]}). Atualiza todos os dias às 19:00.")
    st.html(_ESTILO + f'<p class="omip-regra">Em toda a página: <b style="background:{COR["barato"]}"></b>mais barato <b style="background:{COR["caro"]}"></b>mais caro, '
            "para quem compra energia.</p>")
    if (hoje - sessao).days > PARADO:
        st.warning(f"A última sessão é de {sessao:%d/%m/%Y}, há {(hoje - sessao).days} dias: a atualização das 19:00 pode estar parada.")
    _cartoes(q, hoje)
    _curva(q, hoje)
    _evolucao(q, hoje)
    _acerto(q, OD.assinatura())
    _tabelas(q, hoje)
    _explicacoes(q)
