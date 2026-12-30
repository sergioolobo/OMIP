"""Contas e ecrã da aba «Carteira» do Dashboard Trading, com números feitos à mão, sem rede.

    python scripts/teste_carteira.py        # tem de dar 0 falhas
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

import carteira_dados as CA
import trading_dados as TD

falhas = 0
T = pd.Timestamp


def confere(nome, ok, detalhe=""):
    global falhas
    falhas += not ok
    print("%-4s %s %s" % ("OK" if ok else "FAIL", nome, "" if ok else detalhe))


# A1 está desde 2024; A2 (do mesmo cliente) sai a 01/12; B1 entra a 05/12 com 3 GWh; C1 sai a 10/12 e volta a 20/12; a 15/12 o A1
# passa de 10 para 9 GWh; o ponto sem nome entra a 30/12
TEXTOS = {
    "pontos.csv": "cpe,cliente,nivel,agente,concelho,estado\nA1,\"Alfa, S.A.\",MT,Norte,Porto,Ativo\nA2,\"Alfa, S.A.\",BTN,Norte,Porto,Desativo\n"
                  "B1,Beta,MT,Sul,Faro,Ativo\nC1,Gama,BTE,Sul,Loulé,Ativo\nD1,Delta,BTN,Sul,Faro,Contrato\npor identificar 7,por identificar,BTN,—,—,Ativo\n"
                  "por identificar 8,por identificar,BTN,—,—,Ativo\n",
    "movimentos.csv": "cpe,dia,tipo,kwh,motivo,aproximado\nA1,2024-05-01,E,10000000,,0\nA2,2025-01-01,E,2000000,,0\nC1,2025-06-01,E,500000,,0\n"
                      "A2,2026-12-01,S,-2000000,Mudou para outro comercializador,0\nB1,2026-12-05,E,3000000,,0\nC1,2026-12-10,S,-500000,Instalação desligada,1\n"
                      "A1,2026-12-15,R,-1000000,,0\nC1,2026-12-20,E,600000,,0\npor identificar 7,2026-12-30,E,1000,,0\npor identificar 8,2026-12-30,E,1000,,0\n",
    "previstas.csv": "cpe,tipo,dia,kwh\nC1,S,,600000\nD1,E,2027-01-05,40000\n",
    "conferencia.csv": "dia,lista_cpes,lista_kwh,cpes,kwh\n2026-11-30,3,12500000,3,12500000\n2026-12-12,3,13000000,2,13000000\n2026-12-29,3,12500000,3,12600000\n",
    "meta.json": '{"ate": "2026-12-30", "desde": "2025-01-01", "lido": "2026-12-30 08:26", "consumo_desde": "2026-09-14", "lista": "2026-12-29", "avisos": []}',
}
q = CA.quadros(TEXTOS)
m = q["mov"]
DEZ, FIM = T("2026-12-01"), T("2026-12-30")

# ------------------------------------------------------------------------------ contas
r = CA.resumo(m, DEZ, FIM)
confere("o primeiro dia conta: a saída de 01/12 é do intervalo", r == {
    "inicio": (3, 12.5e6), "E": (4, 3602000.0), "S": (2, -2.5e6), "R": (1, -1e6), "fim": (5, 12602000.0)}, r)
confere("início + entradas − saídas + revisões = fim", r["inicio"][1] + r["E"][1] + r["S"][1] + r["R"][1] == r["fim"][1]
        and r["inicio"][0] + r["E"][0] - r["S"][0] == r["fim"][0])
x = CA.resumo(m, T("2026-12-02"), T("2026-12-04"))
confere("sem movimentos, o fim é o início", x["inicio"] == x["fim"] == (2, 10.5e6) and x["E"] == x["S"] == x["R"] == (0, 0.0), x)
d = CA.por_dia(m, DEZ, FIM)
confere("dia a dia, desde a véspera", len(d) == 31 and d.index[0] == T("2026-11-30") and d["gwh"].iloc[0] == 12.5 and d.at[T("2026-12-04"), "gwh"] == 10.5
        and d.at[T("2026-12-12"), "cpes"] == 2 and abs(d["gwh"].iloc[-1] - 12.602) < 1e-9 and d["cpes"].iloc[-1] == 5, d)
confere("antes de haver carteira é zero", list(CA.por_dia(m, T("2024-04-30"), T("2024-05-02"))["cpes"]) == [0, 0, 1, 1])
a = CA.agregar(m, DEZ, FIM, "Semana")
confere("por semana, de segunda a segunda, sem saltar nenhuma", list(a.index) == [T("2026-11-30"), T("2026-12-07"), T("2026-12-14"), T("2026-12-21"), T("2026-12-28")]
        and a["S"].tolist() == [-2.0, -0.5, 0, 0, 0] and a["R"].tolist() == [0, 0, -1.0, 0, 0] and a["E"].iloc[:4].tolist() == [3.0, 0, 0.6, 0], a)
a = CA.agregar(m, T("2026-11-01"), FIM, "Mês", "CPEs")
confere("por mês, em CPEs, com o mês vazio", a["E"].tolist() == [0, 4] and a["S"].tolist() == [0, -2], a)
confere("a soma dos períodos é o total", abs(CA.agregar(m, DEZ, FIM, "Dia").to_numpy().sum() - (r["fim"][1] - r["inicio"][1]) / 1e6) < 1e-9)
g = CA.grupos(m, DEZ, FIM, "agente").set_index("agente")
confere("por agente: início, entradas, saídas, revisões e fim", g.loc["Norte", ["inicio", "entradas", "saidas", "revisoes", "fim", "variacao"]].tolist() == [12, 0, -2, -1, 9, -3]
        and g.loc["Sul", ["cpes_inicio", "cpes_e", "cpes_s", "cpes_fim"]].tolist() == [1, 2, 1, 2] and g.index[0] == "Norte", g)
confere("a soma dos agentes é a carteira", abs(g["fim"].sum() - r["fim"][1] / 1e6) < 1e-9 and g["cpes_fim"].sum() == r["fim"][0])
confere("quem não tinha ninguém e não mexeu não aparece", "BTN" not in set(CA.grupos(m, T("2026-12-05"), T("2026-12-29"), "nivel")["nivel"]))
t = CA.motivos(m, DEZ, FIM)
confere("os motivos, do maior para o menor", t.values.tolist() == [["Mudou para outro comercializador", 1, 2.0], ["Instalação desligada", 1, 0.5]], t)
s = CA.quem(m, DEZ, FIM, "S")
confere("quem saiu, por cliente", s["cliente"].tolist() == ["Alfa, S.A.", "Gama"] and s["mwh"].tolist() == [-2000, -500] and s["dia_aprox"].tolist() == ["", "dia aproximado"], s)
e = CA.quem(m, DEZ, FIM, "E")
confere("os pontos sem nome não se juntam como se fossem um cliente", len(e) == 4 and (e["cliente"] == "por identificar").sum() == 2, e)
confere("quem entrou, por CPE", CA.quem(m, DEZ, FIM, "E", True)["cpe"].tolist()[:2] == ["B1", "C1"])
confere("as revisões", CA.quem(m, DEZ, FIM, "R", True)[["cpe", "mwh"]].values.tolist() == [["A1", -1000.0]])
f = CA.filtrar(q, niveis=["MT"], agentes=["Sul"])
confere("os filtros", CA.resumo(f["mov"], DEZ, FIM)["fim"] == (1, 3e6) and f["previstas"].empty and CA.filtrar(q)["mov"].equals(m), f["mov"])
c = CA.conferir(q, DEZ, FIM)
confere("a conferência: a última lista e a maior diferença do intervalo", c["dias"] == 2 and c["dia"] == T("2026-12-29") and c["max_cpes"] == 1 and c["max_kwh"] == 1e5, c)
confere("sem listas no intervalo não há conferência", CA.conferir(q, T("2025-01-01"), T("2025-02-01")) is None)

# ------------------------------------------------------------------------------ conclusões
f = [x for _, x in CA.conclusoes(q, DEZ, FIM)]
confere("a carteira, com os números", f[0] == "**A carteira cresceu:** de 12,5 para 12,6 GWh/ano (+0,10; +1 %) e de 3 para 5 CPEs.", f[0])
confere("entradas, saídas, revisões e o que está marcado", any("**Entradas:** 4 CPEs, 3,60 GWh/ano. **Saídas:** 2 CPEs, 2,50 GWh/ano." == x for x in f) and any("1 CPE que já cá estavam" in x and "−1,00" in x for x in f)
        and any("**Já marcado:** 1 CPE a sair (0,60 GWh/ano) e 1 CPE com contrato" in x and "em 12,0 GWh/ano" in x for x in f), f)
f = CA.conclusoes(q, DEZ, T("2026-12-04"))
confere("a encolher muito é atenção, e num intervalo antigo não se fala do que está marcado", f[0][0] == "atencao" and not any("marcado" in x for _, x in f), f)
confere("sem mudanças", CA.conclusoes(q, T("2026-12-02"), T("2026-12-04")) == [("info", "**A carteira ficou igual:** 10,5 GWh/ano e 2 CPEs.")], CA.conclusoes(q, T("2026-12-02"), T("2026-12-04")))
confere("numa seleção vazia", CA.conclusoes(CA.filtrar(q, agentes=["Norte"], niveis=["BTE"]), DEZ, FIM)[0][1].startswith("Não há clientes"))
muitos = "".join(f"X{i},2025-01-01,E,{1000 * (i + 1)},,0\nX{i},2026-12-03,S,-{1000 * (i + 1)},Outro motivo,0\n" for i in range(24)) + "X99,2025-01-01,E,900000,,0\nX99,2026-12-03,S,-900000,Outro motivo,0\n"
q2 = CA.quadros({**TEXTOS, "movimentos.csv": "cpe,dia,tipo,kwh,motivo,aproximado\n" + muitos, "pontos.csv": "cpe,cliente,nivel,agente,concelho,estado\n"
                 + "".join(f"X{i},Cliente {i},BTN,Norte,Faro,Desativo\n" for i in [*range(24), 99])})
f = CA.conclusoes(q2, DEZ, FIM)
confere("um só cliente com metade das saídas é atenção", any(tp == "atencao" and "Um cliente faz metade" in x and "Cliente 99 (900 MWh/ano)" in x for tp, x in f), f)

# ------------------------------------------------------------------------------ leitura e ecrã
with tempfile.TemporaryDirectory() as pasta:
    raiz = Path(pasta)
    confere("sem ficheiros não há origem", CA.origem(raiz) is None)
    import base64, hashlib, io, zipfile
    from cryptography.fernet import Fernet
    sal, b = b"0123456789abcdef", io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for nome, texto in TEXTOS.items():
            z.writestr(nome, texto)
    (raiz / "pub").mkdir()
    chave = base64.urlsafe_b64encode(hashlib.pbkdf2_hmac("sha256", b"palavra certa", sal, TD.PBKDF2))
    (raiz / "pub" / "base.bin").write_bytes(TD.MARCA + sal + Fernet(chave).encrypt(b.getvalue()))
    confere("cifrado, com a palavra-passe", CA.origem(raiz) == "cifrado" and CA.ler("palavra certa", raiz) == TEXTOS)
    try:
        CA.ler("errada", raiz)
        confere("com outra, não abre", False)
    except TD.PalavraErrada:
        confere("com outra, não abre", True)

    from streamlit.testing.v1 import AppTest
    APP = "import carteira_dados as CA, carteira_tab as CT\nfrom pathlib import Path\nr = Path(%r)\n" \
          "CT.CA.origem.__defaults__ = CT.CA.assinatura.__defaults__ = (r,)\nCT.CA.ler.__defaults__ = ('', r)\nCT.render()\n"
    antes = [f_.__defaults__ for f_ in (CA.origem, CA.assinatura, CA.ler)]
    at = AppTest.from_string(APP % str(raiz), default_timeout=60).run()
    confere("no servidor, sem palavra-passe certa diz porquê", not at.exception and not at.error and any("não abriram" in i.value for i in at.info), [i.value for i in at.info])
    at.session_state["trading_palavra"] = "palavra certa"
    at.run()
    numeros = {x.label: x.value for x in at.metric}
    confere("os cinco números do intervalo", not at.exception and not at.error and numeros == {
        "Início de 01/12/2026": "12,5 GWh/ano", "Entradas": "+3,60 GWh/ano", "Saídas": "−2,50 GWh/ano", "Revisões do consumo": "−1,00 GWh/ano", "Fim de 30/12/2026": "12,6 GWh/ano"},
        (numeros, [e_.value for e_ in at.error]))
    (raiz / "dados").mkdir()
    for nome, texto in TEXTOS.items():
        (raiz / "dados" / nome).write_text(texto, encoding="utf-8")
    del at.session_state["trading_palavra"]
    ruins = []

    def corre(o_que):
        at.run()
        if at.exception or at.error:
            ruins.append((o_que, [x.value for x in at.error], [x.value for x in at.exception]))
    corre("em claro")
    from carteira_tab import _GRUPOS, _PRESETS
    for p in _PRESETS:
        at.selectbox(key="car_preset").set_value(p)
        corre(p)
    at.selectbox(key="car_preset").set_value("Mês corrente")
    corre("Mês corrente")
    import datetime as dt
    de, a_ = (f"car_{x}_Mês corrente_2026-12-30" for x in ("de", "a"))
    at.date_input(key=de).set_value(dt.date(2026, 12, 5))
    at.date_input(key=a_).set_value(dt.date(2026, 12, 12))
    corre("do dia X ao dia Y")
    confere("do dia X ao dia Y, com as datas escolhidas", {x.label: x.value for x in at.metric} == {
        "Início de 05/12/2026": "10,5 GWh/ano", "Entradas": "+3,00 GWh/ano", "Saídas": "−0,50 GWh/ano", "Revisões do consumo": "+0,00 GWh/ano", "Fim de 12/12/2026": "13,0 GWh/ano"},
        {x.label: x.value for x in at.metric})
    at.date_input(key=de).set_value(dt.date(2026, 12, 20))
    corre("datas trocadas")
    confere("datas trocadas dizem-se", any("troca as datas" in w.value for w in at.warning) and not at.metric)
    at.selectbox(key="car_preset").set_value("Últimos 30 dias")
    corre("outro período repõe as datas")
    confere("mudar de período repõe as datas", "Início de 01/12/2026" in {x.label for x in at.metric})
    for v in ("CPEs", "GWh/ano"):
        at.radio(key="car_medida").set_value(v)
        for g_ in _GRUPOS:
            at.radio(key="car_por").set_value(g_)
            corre((v, g_))
    for tipo in CA.TIPOS.values():
        for l in ("CPE", "Cliente"):
            at.radio(key="car_tipo").set_value(tipo)
            at.radio(key="car_linhas").set_value(l)
            corre((tipo, l))
    at.text_input(key="car_procura").set_value("a1")
    corre("procurar um CPE")
    at.text_input(key="car_procura").set_value("ninguém")
    corre("procurar quem não há")
    confere("uma procura sem ninguém diz-se", any("com esta procura" in i.value for i in at.info))
    at.multiselect(key="car_agentes").set_value(["Norte"])
    corre("um agente")
    at.multiselect(key="car_niveis").set_value(["BTE"])
    corre("um agente sem ninguém nesse nível")
    confere("uma seleção vazia diz-se", any("Não há clientes" in i.value for i in at.info))
    confere("todos os períodos, medidas, grupos e listas, sem erros", not ruins, ruins)
    for f_, d_ in zip((CA.origem, CA.assinatura, CA.ler), antes):
        f_.__defaults__ = d_

print(f"\n{falhas} falha(s)")
sys.exit(1 if falhas else 0)
