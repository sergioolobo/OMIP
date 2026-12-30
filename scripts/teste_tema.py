"""O modo escuro e o modo claro (tema.py): as cores aos pares, a legibilidade, e cada pessoa a ver o seu. Sem rede.

    python scripts/teste_tema.py        # tem de dar 0 falhas
"""
import ast
import json
import re
import sys
import tempfile
import tomllib
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import streamlit as st
from streamlit.testing.v1 import AppTest

import omip_dados as OD
import omip_publico as OP
import omip_tab
import pricing_tab
import tema
import teste_omip
import trading_tab
import trading_publico as TP

falhas = 0


def confere(nome, ok, detalhe=""):
    global falhas
    falhas += not ok
    print("%-4s %s %s" % ("OK" if ok else "FAIL", nome, "" if ok else detalhe))


COR = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b|rgba?\([^)]*\)")
SEM_COR = "rgba(0,0,0,0)"


def rgb(cor):
    return [int(cor[i:i + 2], 16) for i in (1, 3, 5)]


def contraste(a, b):
    luz = [sum(p * ((c / 255 / 12.92) if c / 255 <= 0.03928 else ((c / 255 + 0.055) / 1.055) ** 2.4) for p, c in zip((0.2126, 0.7152, 0.0722), rgb(x))) for x in (a, b)]
    return (max(luz) + 0.05) / (min(luz) + 0.05)


# ------------------------------------------------------------------------------ as paletas
PALETAS = {f"{m.__name__}.{n}": v for m in (tema, trading_tab, pricing_tab, omip_tab) for n, v in vars(m).items() if isinstance(v, (tema.Cores, tema.Escala))}
pares = [par for p in PALETAS.values() for par in (p.pares.values() if isinstance(p, tema.Cores) else zip(*p.pares))]
confere("há paletas nas três abas", len(PALETAS) >= 12, sorted(PALETAS))
confere("todas as cores são cores", not [c for par in pares for c in par if not COR.fullmatch(c)], pares)
SO_CLARO, SO_ESCURO = ({par[k].lower() for par in pares} - {par[1 - k].lower() for par in pares} for k in (0, 1))
for nome, faz in {"Cores com uma versão só": lambda: tema.Cores({"a": ("#fff",)}), "Escala com tamanhos diferentes": lambda: tema.Escala(["#fff"], [])}.items():
    try:
        faz()
        confere(nome, False, "aceitou")
    except ValueError:
        confere(nome, True)

# ------------------------------------------------------------------------------ a legibilidade
P = {k: {n: par[k] for n, par in tema.PAGINA.pares.items()} for k in (0, 1)}
for k, nome in enumerate((tema.CLARO, tema.ESCURO)):
    p = P[k]
    textos = [("tinta", f) for f in ("pagina", "painel", "separador", "campo", "balao", "realce")] + [(t, f) for t in ("tinta2", "tenue", "destaque") for f in ("pagina", "painel")]
    mal = {par: round(contraste(p[par[0]], p[par[1]]), 2) for par in textos if contraste(p[par[0]], p[par[1]]) < 4.5}
    confere(f"{nome}: o texto lê-se (4,5:1)", not mal, mal)
    # o laranja da marca com letra branca dá 3,4 no claro, como sempre foi: só o escuro, que é novo, tem de chegar a 4,5 nas letras pequenas
    grandes = {(t, f): round(contraste(p[t], p[f]), 2) for t, f in (("titulo", "pagina"), ("titulo", "painel"), ("ativo-texto", "ativo"), ("ativo-texto", "botao"))}
    minimo = (3.0, 4.5)[k]
    confere(f"{nome}: títulos, separador escolhido e botões ({minimo}:1)", min(grandes.values()) >= minimo, grandes)
    omip = {n: round(contraste(omip_tab.COR.pares[n][k], p["pagina"]), 2) for n in ("barato", "caro", "tenue")}
    confere(f"{nome}: o verde e o vermelho do OMIP leem-se", min(omip.values()) >= 4.5, omip)
    fundo = trading_tab.COR.pares["fundo"][k]
    confere(f"{nome}: o fundo dos gráficos é o da página", fundo.lower() == p["pagina"].lower(), fundo)
claras = [n for n, par in tema.PAGINA.pares.items() if n in ("pagina", "campo", "painel", "separador", "realce", "linha", "balao", "barra") and max(rgb(par[1])) > 0x40]
confere("no escuro não há nenhuma superfície clara", not claras, claras)
series = {n: round(contraste(trading_tab.COR.pares[n][1], P[1]["pagina"]), 2) for n in ("compra", "consumo", "exc", "dfc", "omie", "desvios", "encargos", "neutro")}
confere("no escuro as linhas e as barras destacam-se do fundo (3:1)", min(series.values()) >= 3, series)

# ------------------------------------------------------------------------------ nenhuma cor solta nas abas
soltas, em_cache = [], []
for f in sorted(AQUI.glob("*_tab.py")) + [AQUI / "compras_clientes.py"]:
    arvore = ast.parse(f.read_text(encoding="utf-8"))
    aos_pares = {id(x) for no in ast.walk(arvore) if isinstance(no, ast.Call) and ast.unparse(no.func) in ("tema.Cores", "tema.Escala") for x in ast.walk(no)}
    soltas += [f"{f.name}:{no.lineno} {c}" for no in ast.walk(arvore) if isinstance(no, ast.Constant) and isinstance(no.value, str) and id(no) not in aos_pares
               for c in COR.findall(no.value) if c.replace(" ", "") != SEM_COR]
    # o que está em cache é igual para toda a gente: uma cor lá dentro ficava com o tema de quem abriu primeiro
    em_cache += [f"{f.name}:{no.lineno} {no.name}" for no in ast.walk(arvore) if isinstance(no, ast.FunctionDef) and any("cache" in ast.unparse(d) for d in no.decorator_list)
                 and re.search(r"\bCOR\w*\[|\btema\.|\bLINHAS\b|\bRAMPA_|\bSEQUENCIAL\b|\bDIVERGENTE\b", ast.unparse(no))]
confere("nenhuma cor solta nas abas", not soltas, soltas)
confere("nenhuma cor dentro do que está em cache", not em_cache, em_cache)
variaveis = set(re.findall(r"var\(--n-([\w-]+)\)", tema.css() + omip_tab._ESTILO))
confere("todas as variáveis do estilo existem", variaveis <= set(tema.PAGINA), variaveis - set(tema.PAGINA))
confere("e nenhuma sobra", set(tema.PAGINA) <= variaveis, set(tema.PAGINA) - variaveis)

# ------------------------------------------------------------------------------ as peças do Streamlit
cfg = tomllib.loads((AQUI.parent / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
for k, seccao in enumerate(("light", "dark")):
    quero = {"backgroundColor": P[k]["pagina"], "secondaryBackgroundColor": P[k]["campo"], "textColor": P[k]["tinta"], "primaryColor": P[k]["titulo"]}
    tenho = {n: (cfg[seccao].get(n) or cfg.get(n, "")).upper() for n in quero}
    confere(f"config.toml, [theme.{seccao}]: as cores da página", tenho == {n: v.upper() for n, v in quero.items()}, tenho)
confere("os logótipos existem", all((AQUI / "assets" / n).exists() for n in ("logo.jpg", "logo_escuro.png")))

# ------------------------------------------------------------------------------ cada pessoa vê o seu
MINI = f"import sys; sys.path.insert(0, {str(AQUI)!r})\nimport streamlit as st, tema, trading_tab\nst.text(tema.atual() + ' ' + trading_tab.COR['fundo'])\ntema.botao()"
sem_nada = AppTest.from_string(MINI).run()
if st.__version__.split(".")[:2] < ["1", "68"] and sem_nada.exception:      # o AppTest das versões anteriores à do servidor não monta componentes v2
    print(f"(Streamlit {st.__version__}: os ecrãs seguem sem o botão, que só se confere na versão do servidor)")
    tema.botao = lambda: None
    sem_nada = AppTest.from_string(MINI).run()
confere("o botão monta-se", not sem_nada.exception, [e.message for e in sem_nada.exception])
confere("quem ainda não escolheu vê em escuro", sem_nada.text[0].value == "escuro #1a1718", sem_nada.text[0].value)


def cores_dos_graficos(app):
    return [json.loads(g.proto.spec or g.proto.figure.spec) for g in app.get("plotly_chart")]


def ve_se(nome, app, tem_de_ter_graficos=True):
    """O que está desenhado é do tema da sessão: o fundo de cada gráfico e nenhuma cor que só exista no outro."""
    qual = app.session_state["tema"]
    outro, fundo = (SO_ESCURO, "#ffffff") if qual == tema.CLARO else (SO_CLARO, "#1a1718")
    confere(f"{nome}, {qual}: sem erros", not app.exception, [e.message for e in app.exception])
    graficos = cores_dos_graficos(app)
    confere(f"{nome}, {qual}: há gráficos" if tem_de_ter_graficos else f"{nome}, {qual}: {len(graficos)} gráficos com os dados deste PC", bool(graficos) or not tem_de_ter_graficos)
    fundos = {str(g["layout"].get("paper_bgcolor")).lower() for g in graficos}
    confere(f"{nome}, {qual}: o fundo dos gráficos", fundos <= {fundo}, fundos)
    texto = " ".join(json.dumps({k: v for k, v in g.items() if k != "config"} | {"layout": {k: v for k, v in g["layout"].items() if k != "template"}}) for g in graficos)
    texto += " ".join(str(h.proto.body) for h in app.get("html"))
    trocadas = {c for c in COR.findall(texto) if c.lower() in outro}
    confere(f"{nome}, {qual}: nenhuma cor do outro tema", not trocadas, trocadas)


sessoes, omie = teste_omip.exemplo()
with tempfile.TemporaryDirectory() as t:
    sal = b"0123456789abcdef"
    OP.escrever(OP.para_textos(sessoes, omie, "2026-12-29 19:05"), TP._derivar("ensaio", sal), sal, Path(t))
    abertas = {}
    for qual in (tema.ESCURO, tema.CLARO):
        abertas[qual] = app = AppTest.from_string(teste_omip._PAGINA.format(pasta=str(AQUI), raiz=t), default_timeout=60)
        app.session_state["tema"] = qual
        app.run()
        app.text_input[0].set_value("ensaio")
        app.button[0].click().run()
    for volta in ("à primeira", "outra vez, com as duas abertas"):          # duas pessoas ao mesmo tempo, cada uma com o seu
        for qual, app in abertas.items():
            ve_se(f"OMIP, {volta}", app.run())
    app = abertas[tema.ESCURO]
    app.session_state["tema"] = tema.CLARO                                  # o que o botão faz
    ve_se("OMIP, depois de mudar", app.run())
    confere("mudar de tema não pede outra vez a palavra-passe", len(app.text_input) == 0)

for qual in (tema.ESCURO, tema.CLARO):
    app = AppTest.from_file(str(AQUI / "07_dashboard.py"), default_timeout=120)
    app.session_state["tema"] = qual
    app.run()
    ve_se("o dashboard inteiro", app, tem_de_ter_graficos=False)
    estilo = next((m.value for m in app.markdown if ":root{" in m.value), "")
    confere(f"o dashboard inteiro, {qual}: o estilo da página", f":root{{--n-pagina:{P[qual == tema.ESCURO]['pagina']};" in estilo, estilo[:120])

print(f"\n{falhas} falha(s)")
sys.exit(bool(falhas))
