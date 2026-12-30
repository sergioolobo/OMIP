"""
tema.py — o modo escuro e o modo claro do dashboard
===================================================
O dashboard abre em escuro; quem preferir claro muda no botão do cabeçalho, e o browser dessa pessoa fica a lembrar-se.
Cada pessoa vê o seu: a escolha é da sessão, nunca do servidor.

As cores estão todas aqui e nas paletas das abas, sempre aos pares (claro, escuro). As escuras não são as claras viradas ao
contrário: foram escolhidas para o fundo escuro e conferidas para daltonismo e contraste. Quem precisar de uma cor nova põe
as duas; o teste_tema.py pára se uma aba tiver uma cor solta.

  Cores     um dicionário de cores que dá a do tema de quem está a ver
  Escala    o mesmo, para uma lista de cores por ordem
  css()     o estilo da página. As cores são variáveis (--n-…), por isso a página muda logo que se carrega no botão; os
            gráficos, que são desenhados no servidor, mudam a seguir
  botao()   o botão do cabeçalho

O tema das peças do Streamlit (campos, tabelas, menus) é o do .streamlit/config.toml, [theme.light] e [theme.dark]. O botão
muda-o pelo menu do próprio Streamlit, que é o único caminho sem recarregar a página: recarregar perdia a palavra-passe e os
filtros. Se uma versão nova mudar o menu, o botão grava a escolha e recarrega.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

import streamlit as st

CLARO, ESCURO = "claro", "escuro"
OMISSAO = ESCURO                            # o de quem ainda não escolheu


def atual() -> str:
    """O tema de quem está a ver: o que o botão viu no browser; senão, o que o browser disse ao abrir a página."""
    if (visto := st.session_state.get("tema")) in (CLARO, ESCURO):
        return visto
    tipo = getattr(getattr(st.context, "theme", None), "type", None)
    return {"light": CLARO, "dark": ESCURO}.get(tipo, OMISSAO)


def escuro() -> bool:
    return atual() == ESCURO


class Cores(Mapping):
    """{nome: (claro, escuro)}: cada consulta dá a cor do tema de quem está a ver. Nunca guardar o resultado numa variável do módulo."""

    def __init__(self, pares: Mapping[str, tuple[str, str]]):
        self.pares = {nome: tuple(par) for nome, par in pares.items()}
        if mal := [nome for nome, par in self.pares.items() if len(par) != 2]:
            raise ValueError(f"cores sem as duas versões: {mal}")

    def __getitem__(self, nome: str) -> str:
        return self.pares[nome][escuro()]

    def __iter__(self) -> Iterator[str]:
        return iter(self.pares)

    def __len__(self) -> int:
        return len(self.pares)


class Escala(Sequence):
    """Uma lista de cores por ordem, com uma versão para cada tema. Para o plotly passa-se `list(escala)`."""

    def __init__(self, claro: Sequence[str], escuro: Sequence[str]):
        if len(claro) != len(escuro):
            raise ValueError("as duas versões têm de ter o mesmo número de cores")
        self.pares = (tuple(claro), tuple(escuro))

    def __getitem__(self, k):
        return self.pares[escuro()][k]

    def __len__(self) -> int:
        return len(self.pares[0])


# ---------------------------------------------------------------------------
# A página
# ---------------------------------------------------------------------------
# O escuro é o da página da compra (central.html, no projeto «Compra OMIE»), com o texto um pouco menos branco: branco puro
# sobre preto também cansa.
PAGINA = Cores({
    "pagina": ("#FFFFFF", "#1A1718"),
    "campo": ("#FFF3EB", "#2E2A2B"),        # as peças do Streamlit
    "painel": ("#FFF3EB", "#231F20"),       # os cartões dos números
    "painel-borda": ("#F28C52", "#4D3A31"),
    "separador": ("#FFFFFF", "#231F20"),
    "separador-borda": ("#DDDDDD", "#3F3A3B"),
    "ativo": ("#E8611A", "#C2500F"),        # o separador escolhido e as etiquetas: letra branca por cima
    "ativo-texto": ("#FFFFFF", "#FFFFFF"),
    "botao": ("#E8611A", "#C2500F"),
    "botao-rato": ("#F28C52", "#D65F1C"),
    "barra": ("#E8611A", "#231F20"),        # a faixa do Streamlit, no topo
    "titulo": ("#E8611A", "#F07A3C"),
    "subtitulo": ("#F28C52", "#C9A48F"),
    "destaque": ("#B8470F", "#F28C52"),     # títulos pequenos dentro de um painel
    "tinta": ("#2D2D2D", "#E6E3E1"),
    "tinta2": ("#5C5B57", "#B9B6B4"),
    "tenue": ("#6B6A66", "#A5A2A0"),
    "linha": ("#EFEEEA", "#2E2A2B"),
    "linha-forte": ("#D9D8D2", "#4A4546"),
    "realce": ("#FAF9F6", "#262223"),       # a linha por baixo do rato
    "regua": ("#E4E2DC", "#453F40"),
    "regua-traco": ("#8A8983", "#A5A2A0"),
    "balao": ("#FFFFFF", "#2E2A2B"),
    "balao-borda": ("#C3C2B7", "#5A5455"),
    "sombra": ("rgba(0,0,0,.14)", "rgba(0,0,0,.55)"),
})


def _variaveis(k: int) -> str:
    return "".join(f"--n-{nome}:{par[k]};" for nome, par in PAGINA.pares.items())


def css() -> str:
    """O estilo da página inteira. Vale o tema que o servidor conhece até o botão dizer, no browser, qual é (data-tema)."""
    return f"""<style>
:root{{{_variaveis(escuro())}}}
:root[data-tema="{CLARO}"]{{{_variaveis(0)}}}
:root[data-tema="{ESCURO}"]{{{_variaveis(1)}}}
.nossa-a-mudar [data-testid="stMainMenuPopover"]{{visibility:hidden!important}}
.stApp{{background-color:var(--n-pagina)}}
header[data-testid="stHeader"]{{background-color:var(--n-barra)!important}}
section[data-testid="stSidebar"]{{background-color:var(--n-campo)!important;border-right:3px solid var(--n-ativo)}}
section[data-testid="stSidebar"] .stMarkdown :is(h2,h3){{color:var(--n-titulo)!important}}
.stTabs [role="tablist"]{{gap:8px;border-bottom:2px solid var(--n-ativo)}}
.stTabs [role="tab"]{{background-color:var(--n-separador);color:var(--n-tinta);border-radius:8px 8px 0 0;border:1px solid var(--n-separador-borda);padding:8px 20px}}
.stTabs [role="tab"][aria-selected="true"]{{background-color:var(--n-ativo)!important;color:var(--n-ativo-texto)!important;border:1px solid var(--n-ativo)}}
[data-testid="stMetric"]{{background-color:var(--n-painel);border:1px solid var(--n-painel-borda);border-radius:8px;padding:12px}}
[data-testid="stMetricLabel"]{{color:var(--n-titulo)!important}}
h1,h2,h3{{color:var(--n-titulo)!important}}
.stDataFrame{{border:1px solid var(--n-painel-borda);border-radius:8px}}
.stButton>button{{background-color:var(--n-botao);color:var(--n-ativo-texto);border:none;border-radius:6px}}
.stButton>button:hover{{background-color:var(--n-botao-rato);color:var(--n-ativo-texto)}}
:is(span[data-baseweb="tag"],[data-testid="stMultiSelectTagsContainer"] [data-tag]){{background-color:var(--n-ativo)!important;color:var(--n-ativo-texto)!important}}
.nossa-subtitulo{{color:var(--n-subtitulo);margin-top:0}}
.footer-text{{color:var(--n-titulo);font-size:.85em}}
</style>"""


# ---------------------------------------------------------------------------
# O botão
# ---------------------------------------------------------------------------
_HTML = '<button type="button"></button>'
_CSS = """
:host{display:block}
button{display:block;margin:6px 0 0 auto;font:inherit;font-size:.875rem;line-height:1.4;cursor:pointer;color:var(--st-text-color);background:transparent;
 border:1px solid color-mix(in srgb,var(--st-text-color) 35%,transparent);border-radius:999px;padding:6px 14px;white-space:nowrap}
button:hover{border-color:var(--st-primary-color);color:var(--st-primary-color)}
button:focus-visible{outline:2px solid var(--st-primary-color);outline-offset:2px}
"""
_JS = """
const MEU = "nossa-tema";                                                   // a escolha de quem usa este browser
const DELES = `stActiveTheme-${window.location.pathname}-v2`;               // onde o Streamlit guarda o tema dele
const NOME = {claro: "Light", escuro: "Dark"};
const raiz = document.documentElement;
const app = () => document.querySelector(".stApp");
const agora = () => getComputedStyle(app()).colorScheme.includes("dark") ? "escuro" : "claro";
const guardar = (chave, valor) => { try { localStorage.setItem(chave, valor); } catch {} };
const guardado = () => { try { return localStorage.getItem(MEU); } catch { return null; } };

async function espera(ver, ms) {                                             // a página pára um ou dois segundos a redesenhar-se: olha sempre depois do prazo
  for (const fim = Date.now() + ms; ; await new Promise((r) => setTimeout(r, 25))) {
    const acabou = Date.now() >= fim, x = ver();
    if (x || acabou) return x || null;
  }
}

async function mudar(para) {
  if (raiz.classList.contains("nossa-a-mudar")) return;
  raiz.classList.add("nossa-a-mudar");                                      // o menu abre e fecha sem se ver
  const lista = () => document.querySelector('[data-testid="stMainMenuList"]');
  try {
    const menu = await espera(() => document.querySelector('[data-testid="stMainMenu"] button, button[data-testid="stMainMenuButton"]'), 5000);
    if (menu && !lista()) menu.click();
    const opcao = await espera(() => document.querySelector(`[data-testid="stMainMenuItem-theme-${NOME[para]}"]`), 5000);
    if (opcao) opcao.click();
    const mudou = opcao && await espera(() => agora() === para, 15000);
    if (lista() && menu) menu.click();
    await espera(() => !lista(), 2000);
    if (mudou) return;
  } finally {
    raiz.classList.remove("nossa-a-mudar");
  }
  guardar(DELES, JSON.stringify(NOME[para]));                               // o menu mudou de forma: fica gravado e recarrega, uma vez
  if (sessionStorage.getItem("nossa-tema-recarregou") === para) return;
  sessionStorage.setItem("nossa-tema-recarregou", para);
  window.location.reload();
}

export default function ({data, parentElement, setTriggerValue}) {
  const botao = parentElement.querySelector("button");
  let dito = data.tema;                                                     // o tema com que o servidor desenhou os gráficos
  const ver = () => {
    const tema = agora();
    raiz.dataset.tema = tema;
    botao.textContent = tema === "escuro" ? "\\u2600\\uFE0F Modo claro" : "\\uD83C\\uDF19 Modo escuro";
    botao.title = tema === "escuro" ? "Mudar para fundo claro" : "Mudar para fundo escuro";
    if (window.nossaTema?.pronto && !raiz.classList.contains("nossa-a-mudar")) guardar(MEU, tema);     // também o que se escolher no menu do Streamlit
    if (tema !== dito) { dito = tema; setTriggerValue("tema", tema); }
  };
  botao.onclick = async () => {
    const para = agora() === "escuro" ? "claro" : "escuro";
    guardar(MEU, para);
    await mudar(para);
    ver();
  };
  window.nossaTema?.olho?.disconnect();
  const olho = new MutationObserver(ver);
  olho.observe(app(), {attributes: true, attributeFilter: ["class"]});
  const pronto = window.nossaTema?.pronto;
  window.nossaTema = {olho, pronto};
  ver();
  if (!pronto) {                                                            // uma vez por página aberta: a escolha da pessoa, ou o de omissão
    const quero = guardado() || data.omissao;
    (quero === agora() ? Promise.resolve() : mudar(quero)).then(() => { window.nossaTema.pronto = true; });
  }
}
"""


def _viu() -> None:
    st.session_state["tema"] = st.session_state["tema_botao"].tema


def botao() -> None:
    """O botão do cabeçalho. É também ele que diz ao servidor em que tema a página está."""
    if not hasattr(st.components, "v2"):    # Streamlit anterior ao 1.51: fica o menu dele
        return
    st.components.v2.component("nossa_tema", html=_HTML, css=_CSS, js=_JS)(
        key="tema_botao", data={"tema": atual(), "omissao": OMISSAO}, on_tema_change=_viu)
