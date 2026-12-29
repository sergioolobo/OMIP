"""
compra_tab.py — a tab «Compra»
==============================
Corre a compra diária do OMIE a partir do dashboard. A compra não corre neste servidor, que não tem memória, disco nem
acesso para isso: corre no computador da empresa, no programa `central.py` do projeto «Compra OMIE», que arranca com o
Windows. Esta tab só mostra a página desse programa, que é o próprio browser de quem a abre que vai buscar ao computador
dele (127.0.0.1). Por isso:

  - só funciona no computador onde o programa está instalado; nos outros não aparece nada;
  - nada da compra passa por este servidor nem fica nele;
  - o Chrome e o Edge pedem uma vez licença para o dashboard aceder ao computador, e o programa pede uma vez para
    autorizar o endereço do dashboard.

A palavra-passe da equipa aqui só evita mostrar a tab a quem não é da equipa: quem protege a compra é o programa, que só
atende o próprio computador e os dashboards que lá foram autorizados.

Chamado pelo 07_dashboard.py dentro de `with tab_compra:` — sai-se com `return`, nunca com `st.stop()`.
"""
from __future__ import annotations

import streamlit as st

import trading_dados as TD

ENDERECO = "http://127.0.0.1:8785"          # a porta do CENTRAL_PORTA do config.py do projeto «Compra OMIE»
ALTURA = 900
ABERTA = "compra"                           # ?compra=1 no endereço: a tab abre logo a compra (fica nos favoritos)


def _entrou() -> bool:
    if TD.origem() != "cifrado":            # no computador da empresa, com os dados em claro, não há palavra-passe
        return True
    for chave in ("trading_palavra", "pricing_palavra"):
        if st.session_state.get(chave):     # as outras tabs só a guardam depois de abrir os dados com ela
            return True
    st.info("Escreve primeiro a palavra-passe da equipa na tab «Dashboard Trading».")
    return False


def _moldura(url: str, altura: int) -> None:
    if hasattr(st, "iframe"):               # Streamlit 1.56 em diante; o de components.v1 vai desaparecer
        st.iframe(url, height=altura)
    else:
        import streamlit.components.v1 as components
        components.iframe(url, height=altura, scrolling=True)


def _ajuda() -> None:
    with st.expander("A compra não aparece aqui em baixo?"):
        st.markdown(
            f"""
- **O browser perguntou se este site pode aceder a este computador** (ou à rede local): responde **Permitir**. Se
  recusaste, carrega no ícone à esquerda do endereço, muda essa permissão e recarrega a página.
- **Estás noutro computador:** a compra só abre no computador onde o programa está instalado.
- **O programa está parado:** arranca sozinho quando se inicia a sessão no Windows. Para o ligar à mão, abre o Agendador
  de Tarefas e executa «Compra OMIE - central».
- **Se não resultar,** [abre a compra numa janela própria]({ENDERECO}/central) — é a mesma página, fora do dashboard. No
  terminal continua tudo como antes.
""")


def _abrir() -> None:
    # antes de a página se redesenhar: a moldura fica logo no sítio onde vai estar sempre, senão recarregava a meio
    st.query_params[ABERTA] = "1"


def render() -> None:
    if not _entrou():
        return
    if st.query_params.get(ABERTA) != "1":
        st.markdown("#### Fazer a compra")
        st.caption("Escolhes os dias, a compra corre no computador da empresa e a revisão abre aqui no fim, para mudares o "
                   "arredondamento e os preços e gerares o XML. Só funciona nesse computador, no Chrome ou no Edge.")
        st.button("Abrir a compra", type="primary", key="compra_abrir", on_click=_abrir)
        return
    _moldura(ENDERECO + "/", ALTURA)
    _ajuda()
