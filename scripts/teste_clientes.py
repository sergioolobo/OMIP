"""Contas das sub-abas de cada compra (aba «Compras» do Dashboard Trading), com números feitos à mão, sem rede nem Streamlit.

    python scripts/teste_clientes.py        # tem de dar 0 falhas
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

import clientes_dados as CD
import trading_dados as TD

falhas = 0
T = pd.Timestamp


def confere(nome, ok, detalhe=""):
    global falhas
    falhas += not ok
    print("%-4s %s %s" % ("OK" if ok else "FAIL", nome, "" if ok else detalhe))


perto = lambda a, b, tol=1e-9: abs(a - b) <= tol
TEXTOS = {
    # quartas: 25/11, 02/12, 09/12, 16/12; e a terça 08/12 (feriado). Em kWh
    "consumo_2026-11.csv": "cpe,2026-11-25\nA1,1000\nB1,1000\nZ1,10\n",
    "consumo_2026-12.csv": "cpe,2026-12-02,2026-12-08,2026-12-09,2026-12-16\nA1,1000,1,800,600\nA2,,,200,100\nB1,1000,1,1000,1500\n"
                           "F1,900,1,900,50\nN1,,,,700\nZ1,10,1,10,0\n",
    "cpes.csv": 'cpe,cliente,nivel,agente,estado,concelho,consumo_mwh\nA1,"Alfa, S.A.",MT,X,Ativo,Faro,1\nA2,"Alfa, S.A.",BTN,X,Ativo,Faro,1\n'
                "B1,Beta,MT,Y,Ativo,Faro,1\nF1,Fecha,BTE,Y,Desativo,Faro,1\nN1,Novo,BTN,,Ativo,Faro,\nZ1,,,,,,\n",
    "dias.csv": "dia,cpes,mwh,compara,especial\n2026-11-25,3,2,,\n2026-12-02,4,2.9,2026-11-25,\n2026-12-08,4,0,,feriado: Imaculada Conceição\n"
                "2026-12-09,5,2.9,2026-12-02,\n2026-12-16,6,2.95,2026-12-09,\n",
    "horas.csv": "cpe,dia," + ",".join("h%d" % h for h in range(24)) + "\n" + "".join(
        "%s,%s,%s\n" % (c, d, ",".join([v] * 24)) for c, d, v in (("A1", "2026-12-09", "10"), ("A1", "2026-12-16", "5"),
                                                                   ("A2", "2026-12-09", "1"), ("B1", "2026-12-16", "2"))),
    "meta.json": '{"gerado": "2026-12-20 13:31"}',
}
q = CD.quadros(TEXTOS)
DIA, ANTES = T("2026-12-16"), T("2026-12-09")
confere("os meses juntam-se numa tabela só", list(q["consumo"].columns) == [T("2026-11-25"), T("2026-12-02"), T("2026-12-08"), ANTES, DIA]
        and q["consumo"].at["A1", T("2026-11-25")] == 1000 and pd.isna(q["consumo"].at["A2", T("2026-12-02")]))
confere("um CPE sem nome mostra-se pelo CPE", q["cpes"].at["Z1", "cliente"] == "Z1" and q["cpes"].at["N1", "agente"] == "—")
confere("os mesmos dias da semana, sem feriados", CD.dias_iguais(q, DIA) == [ANTES, T("2026-12-02"), T("2026-11-25")] and CD.dias_iguais(q, T("2026-12-15")) == [])
x = CD.comparar(q, DIA, ANTES)
confere("por cliente, por ordem de quem mais desceu, e só quem tem os dois dias", list(x["cliente"]) == ["Fecha", "Alfa, S.A.", "Z1", "Beta"], x)
a = x[x["cliente"] == "Alfa, S.A."].iloc[0]
confere("os CPEs do cliente somam-se", perto(a["antes"], 1.0) and perto(a["agora"], 0.7) and perto(a["pct"], -30.0) and a["n_cpes"] == 2 and a["cpe"] == "A1, A2"
        and a["nivel"] == "BTN, MT", a)
c = CD.comparar(q, DIA, ANTES, True)
confere("por CPE", list(c["cpe"]) == ["F1", "A1", "A2", "Z1", "B1"] and perto(c.iloc[1]["media"], (1.0 + 1.0 + 0.8) / 3) and perto(c.iloc[1]["pct_antes"], -20.0), c)
confere("com filtro", list(CD.comparar(q, DIA, ANTES, True, pd.Index(["B1"]))["cpe"]) == ["B1"])
t = CD.total(x)
confere("os totais", perto(t["antes"], 2.91) and perto(t["agora"], 2.25) and perto(t["descem"], -1.16) and perto(t["sobem"], 0.5) and t["n_descem"] == 3, t)
f = [y for _, y in CD.conclusoes(x, DIA, ANTES, q)]
confere("as frases: o total, quem fechou e quem subiu", "22,7 % menos" in f[0] and any("1 podem estar fechados" in y and "Fecha" in y for y in f)
        and any(y.startswith("Quem mais subiu: Beta") for y in f), f)
confere("quem desce há duas semanas seguidas", any("1 descem há duas semanas" in y and "A1" not in y for y in [z for _, z in CD.conclusoes(c, DIA, ANTES, q)]), f)
confere("um dia especial diz-se logo no início", "Imaculada" in CD.conclusoes(CD.comparar(q, T("2026-12-08"), T("2026-12-02")), T("2026-12-08"), T("2026-12-02"), q)[0][1])
confere("sem ninguém não há frases", CD.conclusoes(x.iloc[0:0], DIA, ANTES, q) == [])
h = CD.historico(q, ["A1", "A2"])
confere("o histórico diz quantos CPEs tem cada dia", perto(h.at[DIA, "mwh"], 0.7) and h.at[T("2026-12-02"), "cpes"] == 1 and h.at[DIA, "cpes"] == 2, h)
confere("a curva hora a hora, só se houver a de todos nos dois dias", perto(CD.horas(q, ["A1"], [ANTES, DIA])[DIA].sum(), 0.12)
        and CD.horas(q, ["A1", "A2"], [ANTES, DIA]).empty and CD.horas(q, ["X"], [ANTES, DIA]).empty)
confere("com poucos casos não se diz quanto se mantém", CD.persistencia(q) == {})
muitos = {"consumo_2026-12.csv": "cpe,2026-12-02,2026-12-09,2026-12-16\n" + "".join("C%d,1000,500,700\n" % i for i in range(40)),
          "dias.csv": "dia,cpes,mwh,compara,especial\n2026-12-02,40,40,,\n2026-12-09,40,20,2026-12-02,\n2026-12-16,40,28,2026-12-09,\n"}
p = CD.persistencia(CD.quadros(muitos))
confere("desceu 500 e voltaram 200: mantém-se 60 %", p["descida"]["casos"] == 40 and perto(p["descida"]["mantem"], 60.0) and "fecho" not in p, p)
confere("e diz-se numa nota, não nas conclusões", "60 % da descida" in CD.nota_persistencia({"persistencia": p}) and CD.nota_persistencia(q) == "")
vazio = CD.quadros({})
confere("sem dados não rebenta", vazio["consumo"].empty and vazio["compras"].empty and vazio["revisoes"] == {})
r = [y for _, y in CD.conclusoes(c, DIA, ANTES, q, com_revisao=True)]
confere("ao lado das conclusões da revisão, só o que elas não dizem", len(r) == 1 and "duas semanas" in r[0], r)

# de onde vem o valor da compra, a partir do que a revisão guardou
rev = {"dia": "2026-12-09", "compra": "2026-12-16", "verificado": 100.0, "compra_es": 90.0, "conclusoes": [],
       "partes": {"ferias": {"cpes": 2, "mwh": -8.0}, "sairam": {"cpes": 3, "mwh": -4.0}, "entraram": {"cpes": 1, "mwh": 0.01},
                  "outro_dia": {"cpes": 0, "mwh": 0.0}, "resto": {"mwh": 1.99}}}
l = CD.partes(rev)
confere("o caminho soma o valor da compra", [a for a, _ in l] == ["Consumo verificado a 09/12", "Clientes de férias (2)", "CPEs que saíram (3)",
        "Perdas, CPEs sem curvas e a 1.ª hora", "Compra calculada, sem as margens"] and perto(sum(v for _, v in l[:-1]), 90.0, 0.05) and l[-1][1] == 90.0, l)
l = CD.partes(rev, 93.5)
confere("com a oferta enviada sai o arredondamento", l[-2:] == [("Arredondamento (as margens)", 3.5), ("Oferta enviada", 93.5)], l)
natal = {**rev, "compra_es": 95.6, "partes": {**rev["partes"], "natal": {"cpes": 1591, "mwh": 5.6}}}
l = CD.partes(natal)
confere("a proporção do Natal e do Ano Novo tem linha própria, e a soma dá a compra", ("Proporção do Natal e do Ano Novo (1591)", 5.6) in l
        and perto(sum(v for _, v in l[:-1]), 95.6, 0.05) and l[-1][1] == 95.6, l)
confere("sem a revisão, ou sem o consumo verificado, não há caminho", CD.partes(None) == [] and CD.partes({"dia": "2026-12-09", "sem_verificado": "x"}) == [])

# depois de consumido: a compra de 16/12 copiou 09/12
d = [y for _, y in CD.depois(x, DIA, ANTES, q)]
confere("quem empurrou o desvio para cada lado", "22,7 % menos" in d[0] and "3 gastaram menos" in d[1] and "−1,2 MWh" in d[1] and "excesso" in d[1] and "Fecha" in d[1]
        and "1 gastaram mais" in d[2] and "Beta" in d[2] and "defeito" in d[2], d)
confere("um dia especial diz-se primeiro", "Imaculada" in CD.depois(CD.comparar(q, T("2026-12-08"), ANTES), T("2026-12-08"), ANTES, q)[0][1] and CD.depois(x.iloc[0:0], DIA, ANTES, q) == [])
com = CD.quadros({**TEXTOS, "compras.csv": "compra,curvas,feita\n2026-12-16,2026-12-09,1\n2026-12-23,2026-12-16,0\n", "revisoes.json": '{"2026-12-16": {"dia": "2026-12-09"}}'})
confere("as compras e as revisões leem-se por data", com["compras"].at[DIA, "curvas"] == ANTES and list(com["compras"]["feita"]) == [1, 0] and com["revisoes"][DIA]["dia"] == "2026-12-09")

with tempfile.TemporaryDirectory() as pasta:
    raiz = Path(pasta)
    confere("sem ficheiros não há origem", CD.origem(raiz) is None)
    (raiz / "dados").mkdir()
    for nome, texto in TEXTOS.items():
        (raiz / "dados" / nome).write_text(texto, encoding="utf-8")
    confere("em claro", CD.origem(raiz) == "claro" and CD.ler_claro(raiz) == TEXTOS and "dias.csv" in CD.assinatura(raiz))

    # cifrado como o clientes_dados.py do projeto «Compra OMIE» o escreve
    import base64, hashlib, io, zipfile
    from cryptography.fernet import Fernet
    cif, sal = raiz / "outra", b"0123456789abcdef"
    (cif / "pub").mkdir(parents=True)
    chave = base64.urlsafe_b64encode(hashlib.pbkdf2_hmac("sha256", b"palavra certa", sal, TD.PBKDF2))
    for nome, fich in (("2026-11", ["consumo_2026-11.csv"]), ("2026-12", ["consumo_2026-12.csv"]), ("horas", ["horas.csv"]), ("base", ["cpes.csv", "dias.csv", "meta.json"])):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            for n_ in fich:
                z.writestr(n_, TEXTOS[n_])
        (cif / "pub" / f"{nome}.bin").write_bytes(TD.MARCA + sal + Fernet(chave).encrypt(b.getvalue()))
    confere("cifrado, com a palavra-passe", CD.origem(cif) == "cifrado" and CD.ler_cifrado("palavra certa", cif) == TEXTOS)
    try:
        CD.ler_cifrado("errada", cif)
        confere("com outra, não abre", False)
    except TD.PalavraErrada:
        confere("com outra, não abre", True)

print("\n%d falha(s)" % falhas)
sys.exit(1 if falhas else 0)
