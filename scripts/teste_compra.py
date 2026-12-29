"""
teste_compra.py — confere a tab «Compra» sem rede: python scripts/teste_compra.py (tem de dar 0 falhas)
A página da compra, que corre no computador da empresa, tem o teste dela no projeto «Compra OMIE» (teste_central.py).
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))

import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import compra_tab  # noqa: E402
import trading_dados as TD  # noqa: E402

falhas = 0
MOLDURA = "moldura: http://127.0.0.1:8785/ 900"


def confere(nome, obtido, esperado):
    global falhas
    bem = obtido == esperado
    falhas += not bem
    print(f"{'OK' if bem else 'FALHA':5s}{nome}" + ("" if bem else f"\n      {obtido!r}\n      em vez de {esperado!r}"))


def abrir(origem="cifrado", sessao=None, endereco=None):
    TD.origem = lambda: origem
    at = AppTest.from_string("import compra_tab\ncompra_tab.render()", default_timeout=60)
    for k, v in (sessao or {}).items():
        at.session_state[k] = v
    for k, v in (endereco or {}).items():
        at.query_params[k] = v
    return at.run()


def vista(at):
    return [t.value for t in at.text], [b.label for b in at.button], [i.value[:22] for i in at.info], len(at.exception)


PEDE = ["Escreve primeiro a pal"]
verdadeira = compra_tab._moldura
compra_tab._moldura = lambda url, altura: st.text(f"moldura: {url} {altura}")

confere("sem a palavra-passe não há botão nem moldura", vista(abrir()), ([], [], PEDE, 0))
confere("nem com o endereço já guardado", vista(abrir(endereco={"compra": "1"})), ([], [], PEDE, 0))
for chave in ("trading_palavra", "pricing_palavra"):
    confere(f"com a palavra-passe ({chave}) só o botão: não se pede licença ao browser sem se querer comprar",
            vista(abrir(sessao={chave: "x"})), ([], ["Abrir a compra"], [], 0))
at = abrir(sessao={"trading_palavra": "x"})
at.button[0].click().run()
confere("depois do botão, só a moldura", vista(at), ([MOLDURA], [], [], 0))
confere("e fica no endereço", [str(x) for x in at.query_params["compra"]] if isinstance(at.query_params["compra"], list)
        else [at.query_params["compra"]], ["1"])
at.run()
confere("e fica igual na corrida seguinte da página", vista(at), ([MOLDURA], [], [], 0))
confere("no computador da empresa, com os dados em claro, não há palavra-passe",
        vista(abrir("claro", endereco={"compra": "1"})), ([MOLDURA], [], [], 0))

# a moldura é a do Streamlit, com o endereço deste computador e a altura certa, na versão que houver
chamadas = []
if hasattr(st, "iframe"):
    st.iframe = lambda url, **k: chamadas.append((url, k["height"]))
else:
    import streamlit.components.v1 as components
    components.iframe = lambda url, **k: chamadas.append((url, k["height"]))
verdadeira("http://127.0.0.1:8785/", 900)
confere("a moldura do Streamlit", chamadas, [("http://127.0.0.1:8785/", 900)])

print(f"\n{falhas} falha(s)")
sys.exit(1 if falhas else 0)
