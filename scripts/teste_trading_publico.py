"""
teste_trading_publico.py — os dados públicos da REN que se juntam ao Dashboard Trading
===========================================================================================
    python scripts/teste_trading_publico.py        # tem de dar 0 falhas

Sem rede e sem dados verdadeiros: exportações da REN e ficheiros do OMIE imitados, as contas de um dia feitas à mão,
os dias que têm de esperar, a cifra (e a palavra-passe errada), a junção com o que o computador da empresa publica
e, com um repositório git de ensaio, a publicação com o ramo a andar.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trading_dados as TD  # noqa: E402
import trading_publico as P  # noqa: E402

falhas = 0
PALAVRA = "palavra-de-ensaio"
DIA = dt.date(2026, 12, 15)
calado = lambda *a, **k: None


def confere(o_que: str, certo: bool, extra="") -> None:
    global falhas
    if not certo:
        falhas += 1
        print(f"FALHOU: {o_que} {extra}")


def recusa(o_que: str, funcao, parte: str) -> None:
    try:
        funcao()
    except P.Erro as e:
        confere(o_que, parte in str(e), f"-> {e}")
    else:
        confere(o_que, False, "-> não parou")


# ---------------------------------------------------------------------------
def dia_imitado(dia=DIA):
    """Em cada período: mercado de 1000 MWh (encargos de 4000 €, 4 €/MWh); a NOVAE consome 1,51 e compra 1,5 (6 MW)."""
    ps = range(1, P.periodos_do_dia(dia) + 1)
    novae = 1.51 * 4                                 # € de encargos
    desvios = {p: {"NOVAE": -0.01, "OUTRA": 2.0} for p in ps}
    precos = {p: (40.0, 70.0) for p in ps}
    erc = {p: {"NOVAE": novae, "OUTRA": 1000.0, "RESTO": 3000.0 - novae} for p in ps}
    isp = {p: (4000.0, [(4000.0, 4.0), (10.0, 0.01), (None, None)]) for p in ps}
    return [desvios, precos, erc, isp, {p: 50.0 for p in ps}]


def testar_contas():
    motivo, linhas, agentes = P.calcular_dia(DIA, *dia_imitado())
    l = linhas[1]
    confere("sem motivo", motivo == "", motivo)
    confere("96 períodos", len(linhas) == 96)
    confere("posição, quantidade e encargos", (l["pos"], l["qv"], l["enc"]) == (1.5, 1.51, 6.04), l)
    ag = {a[0]: a[1:] for a in agentes}
    # 0,01 MWh em falta × (70 − 50) = 0,20 € por período; ÷ 1,51 MWh
    confere("custo da NOVAE", abs(ag["NOVAE"][0] - 0.2 / 1.51) < 1e-9 and abs(ag["NOVAE"][1] - 1.51 * 96) < 1e-6, ag["NOVAE"])
    # 2 MWh a mais × (50 − 40) = 20 € por período; consome 1000/4000 × 1000 = 250 MWh
    confere("custo de outro agente", abs(ag["OUTRA"][0] - 20 / 250) < 1e-9 and abs(ag["OUTRA"][1] - 250 * 96) < 1e-6, ag["OUTRA"])

    x = dia_imitado()
    x[0][5]["NOVAE"] = -1.51                          # sem compra nesse período: não há posição, e não é zero
    l = P.calcular_dia(DIA, *x)[1][5]
    confere("período sem compra", l["pos"] is None and l["qv"] == 1.51, l)
    x = dia_imitado()
    for p in x[0]:
        x[0][p]["NOVAE"] = -0.02                      # 1,49: não é múltiplo de 0,1 MW, por isso não se acerta
    confere("sem múltiplos de 0,1 MW não se inventa", P.calcular_dia(DIA, *x)[1][1]["pos"] == 1.49)

    longo, curto = dt.date(2026, 10, 25), dt.date(2027, 3, 28)
    confere("dias da mudança da hora", (P.periodos_do_dia(longo), P.periodos_do_dia(curto), P.periodos_do_dia(DIA)) == (100, 92, 96))
    confere("dia de 100 períodos", len(P.calcular_dia(longo, *dia_imitado(longo))[1]) == 100)

    def estraga(i, f):
        y = dia_imitado()
        f(y[i])
        return P.calcular_dia(DIA, *y)[0]
    confere("falta um período", "faltam desvios" in estraga(0, lambda t: t.pop(96)))
    confere("preço por publicar", "preços de desvio" in estraga(1, lambda t: t.update({3: (None, 70.0)})))
    confere("encargos que não somam", "não somam" in estraga(2, lambda t: t[4].update(OUTRA=1001.0)))
    confere("custos unitários por publicar", "custos unitários" in estraga(3, lambda t: t.update({9: (4000.0, [(4000.0, None)])})))
    confere("OMIE em falta", "OMIE" in P.calcular_dia(DIA, *dia_imitado()[:4], None)[0])
    y = dia_imitado()
    for p in y[2]:
        y[2][p]["RESTO"] += y[2][p].pop("NOVAE")
    confere("sem a nossa unidade", "nossa unidade" in P.calcular_dia(DIA, *y)[0])


def conjunto_publico(agora="2026-12-22 15:00", dias=(DIA, DIA + dt.timedelta(1))):
    lidos = {f: {} for f in P.FONTES}
    omie = {}
    for d in dias:
        *t, omie[d] = dia_imitado(d)
        for f, x in zip(P.FONTES, t):
            lidos[f][d] = x
    omie[dias[-1] + dt.timedelta(1)] = {p: 90.0 for p in range(1, 97)}
    return P.calcular(lidos, omie, dias[-1], dias[-1] + dt.timedelta(3), agora, calado)


def testar_calcular():
    c = conjunto_publico()
    confere("linhas dos dois dias", len(c["periodos.csv"].splitlines()) == 1 + 192)
    confere("preços do dia por publicar", c["mercado.csv"].splitlines()[1] == "2026-12-17,1,90.0")
    confere("até", json.loads(c["meta.json"])["ate"] == "2026-12-16")
    ditos = []
    lidos = {f: {DIA: x} for f, x in zip(P.FONTES, dia_imitado())}
    lidos["erc_isp"][DIA] = {p: (4000.0, [(4000.0, None)]) for p in range(1, 97)}
    recusa("nenhum dia completo pára", lambda: P.calcular(lidos, {DIA: dia_imitado()[4]}, DIA, DIA, "", ditos.append), "nenhum dia completo")
    confere("diz porque espera", any("custos unitários" in x for x in ditos), ditos)


def testar_leituras():
    pasta = tempfile.mkdtemp()
    try:
        def xlsx(linhas):
            wb = openpyxl.Workbook()
            for l in linhas:
                wb.active.append(l)
            f = os.path.join(pasta, "x.xlsx")
            wb.save(f)
            return f
        cab = ["Hora", "Dia Mercado", "Unidade Liquidação", "Período Mercado", "Energia Desvio [MWh]"]
        f = xlsx([cab, ["x", "2026-12-15", "NOVAE", 1, -0.5], ["x", "2026-12-15", "NOVAE", 1, 0.25], ["x", "2026-12-15", "B", 1, None]])
        confere("desvios pelo nome da coluna", P.ler_exportacao(f, "desvios") == {DIA: {1: {"NOVAE": -0.25, "B": 0.0}}})
        recusa("coluna que mudou de nome", lambda: P.ler_exportacao(f, "erc"), "o site mudou")
        recusa("número em texto", lambda: P.ler_exportacao(xlsx([cab, ["x", "2026-12-15", "B", 1, "1,5"]]), "desvios"), "não é número")
        f = xlsx([["Dia Mercado", "Período Mercado", "ERC Total - Valor [€]", "Banda - Valor [€]", "Banda - Custo Unitário [€/MWh]"],
                  ["2026-12-15", 1, 4000.0, 3900.0, 3.9]])
        confere("encargos por período", P.ler_exportacao(f, "erc_isp") == {DIA: {1: (4000.0, [(3900.0, 3.9)])}})
        recusa("exportação sem um dia", lambda: P.conferir_exportacao({DIA: {1: 0}}, "erc", DIA, DIA), "não traz os 96")
    finally:
        shutil.rmtree(pasta)

    quartos = ";".join(f"H{(i // 4) + 1}Q{i % 4 + 1}" for i in range(96))
    pt = ";".join(f"{1000 + i},50".replace("1", "1.", 1) for i in range(96))
    rapido = (f"OMIE - Mercado;Fecha Emisión :14/12/2026;;15/12/2026;\n;{quartos};\n"
              f"Precio marginal en el sistema español (EUR/MWh);{pt.replace('1.0', '2.0')};\n"
              f"Precio marginal en el sistema portugués (EUR/MWh);{pt};\n")
    r = P.ler_omie_rapido(rapido, DIA)
    confere("OMIE: a série de Portugal", r and (r[1], r[96]) == (1000.5, 1095.5), r and r[1])
    confere("OMIE: ficheiro de outro dia", P.ler_omie_rapido(rapido, DIA + dt.timedelta(1)) is None)
    tabela = "MARGINALPDBC;\n" + "".join(f"2026;12;15;{p};{p}.5;99;\n" for p in range(1, 97)) + "*\n"
    ditos = []

    def pedir(url):
        return {"INT_PBC": respostas[0], "marginal": respostas[1]}["INT_PBC" if "INT_PBC" in url else "marginal"]
    respostas = ("outra coisa qualquer", tabela)
    confere("OMIE: o de reserva se o rápido não se ler", P.precos_omie([DIA], ditos.append, pedir)[DIA][96] == 96.5 and not ditos)
    respostas = (None, None)
    confere("OMIE: por publicar não avisa", P.precos_omie([DIA], ditos.append, pedir) == {} and not ditos)
    respostas = ("lixo", None)
    confere("OMIE: ilegível avisa", P.precos_omie([DIA], ditos.append, pedir) == {} and "não se lê" in ditos[0], ditos)

    class Resposta(io.BytesIO):
        pass
    for codigo in ("utf-8", "latin-1"):
        with mock.patch.object(P.urllib.request, "urlopen", lambda *a, **k: Resposta("português".encode(codigo))):
            confere(f"OMIE em {codigo}", P._pedir("https://x") == "português")


# ---------------------------------------------------------------------------
CAB = "dia,periodo,versao,estado,pos,qv,p_omie,p_exc,p_def,enc,val_exc,val_def,oferta_mw,preco_lim\n"


def do_computador(gerado="2026-12-22 13:30", ultimo_estado=""):
    """14/12 com documentos da liquidação; 15/12 só com a oferta (ou com os dados públicos de outra leitura)."""
    per = CAB + "".join(f"2026-12-14,{p},1,P,1.0,1.1,50.0,40.0,70.0,5.0,0.0,2.0,4.0,315.0\n" for p in range(1, 97))
    per += "".join(f"2026-12-15,{p},{'0,E,9.0,9.0,9.0,9.0,9.0,9.0' if ultimo_estado else ',,,,,,,'},,,6.0,315.0\n" for p in range(1, 97))
    mer = "dia,periodo,p_omie,p_exc,p_def\n" + "".join(f"2026-12-{d},{p},50.0,,\n" for d in (14, 15) for p in range(1, 97))
    return {"periodos.csv": per, "mercado.csv": mer,
            "agentes_dia.csv": "dia,unidade,eur_mwh,consumo,desvios,encargos\n2026-12-14,NOVAE,1.0,1.0,1.0,1.0\n2026-12-14,OUTRA,1.0,1.0,1.0,1.0\n",
            "agentes.csv": 'unidade,nome,ranking\nNOVAE,Nossa,1.0\nOUTRA,"Outra, Lda",2.0\n', "ofertas.csv": "dia\n", "versoes.csv": "dia,k,estado,emitida\n2026-12-14,1,P,2026-12-16\n",
            "meta.json": json.dumps({"gerado": gerado, "avisos": ["7 dia(s), de x, vêm dos dados públicos da REN: …", "outro"],
                                     "liquidacao": {"de": "2026-12-14", "ate": "2026-12-14", "dias": 1}})}


def testar_juntar():
    pub = conjunto_publico()
    x = P.juntar(do_computador(), pub)
    q = TD.quadros(x)
    per = q["periodos"].set_index(["dia", "periodo"])
    l = lambda d, p=1: per.loc[(d, p)]
    confere("o documento da liquidação fica", l("2026-12-14")["qv"] == 1.1 and l("2026-12-14")["estado"] == "P")
    confere("o dia em falta entra com a oferta", (l("2026-12-15")["qv"], l("2026-12-15")["pos"], l("2026-12-15")["oferta_mw"],
                                                  l("2026-12-15")["estado"]) == (1.51, 1.5, 6.0, "E"))
    confere("o dia que o computador nem tinha", l("2026-12-16", 96)["qv"] == 1.51 and len(per) == 288)
    m = q["mercado"].set_index(["dia", "periodo"])
    confere("preços", (m.loc[("2026-12-15", 1), "p_omie"], m.loc[("2026-12-15", 1), "p_def"], m.loc[("2026-12-17", 1), "p_omie"])
            == (50.0, 70.0, 90.0) and len(m) == 384)
    ag = q["agentes_dia"]
    confere("agentes: só os do livro e os dias a seguir", sorted(set(ag["unidade"])) == ["NOVAE", "OUTRA"] and len(ag) == 6)
    meta = q["meta"]
    confere("meta", (meta["liquidacao"]["ate"], meta["publico"]["dias"], meta["publico"]["documentos_ate"], meta["gerado"])
            == ("2026-12-16", 2, "2026-12-14", "2026-12-22 15:00"), meta)
    confere("um só aviso dos dados públicos", len(meta["avisos"]) == 2 and "15/12/2026 a 16/12/2026" in meta["avisos"][0], meta["avisos"])

    # dados públicos dos dois lados: vale a leitura mais recente
    for gerado, qv in (("2026-12-22 13:30", 1.51), ("2026-12-22 16:00", 9.0)):
        y = P.juntar(do_computador(gerado, "E"), pub)
        v = TD.quadros(y)["periodos"].set_index(["dia", "periodo"]).loc[("2026-12-15", 1), "qv"]
        confere(f"a leitura mais recente ({gerado})", v == qv, v)
        confere("a hora dos dados é a da leitura mais recente", json.loads(y["meta.json"])["gerado"] == max(gerado, "2026-12-22 15:00"))
    # o documento chega depois: os públicos não o tapam, mesmo mais recentes
    com_doc = do_computador()
    com_doc["periodos.csv"] = com_doc["periodos.csv"].replace("2026-12-15,1,,,,,,,,,,,6.0,315.0", "2026-12-15,1,1,P,2.0,2.2,50.0,40.0,70.0,5.0,,,6.0,315.0")
    y = TD.quadros(P.juntar(com_doc, pub))["periodos"].set_index(["dia", "periodo"])
    confere("o documento vale sempre mais", y.loc[("2026-12-15", 1), "qv"] == 2.2 and y.loc[("2026-12-15", 2), "qv"] == 1.51)
    antes = do_computador()
    confere("sem dados públicos fica tudo igual", P.juntar(antes, {}) == antes)


def testar_cifra():
    raiz = Path(tempfile.mkdtemp())
    try:
        (raiz / "pub").mkdir()
        sal = bytes(range(20, 36))
        chave = P._derivar(PALAVRA, sal)
        for nome, f in P.partir(do_computador() | {}).items():
            (raiz / "pub" / f"{nome}.bin").write_bytes(P._fechar(f, chave, sal))
        antes = {p.name: p.read_bytes() for p in (raiz / "pub").iterdir()}
        recusa("palavra-passe errada", lambda: P.escrever(conjunto_publico(), "outra", raiz, calado), "não é a do dashboard")
        confere("e não escreveu nada", not (raiz / "publico").exists())
        a1 = TD.assinatura(raiz)
        confere("escreve o mês e a base", P.escrever(conjunto_publico(), PALAVRA, raiz, calado) == ["2026-12.bin", "base.bin"])
        confere("a cache do dashboard dá pela mudança", TD.assinatura(raiz) != a1)
        confere("sem dados novos não escreve", P.escrever(conjunto_publico("2026-12-22 18:00"), PALAVRA, raiz, calado) == [])
        confere("com mais um dia escreve", len(P.escrever(conjunto_publico(dias=(DIA, DIA + dt.timedelta(1), DIA + dt.timedelta(2))), PALAVRA, raiz, calado)) == 2)
        confere("trading/pub não se toca", antes == {p.name: p.read_bytes() for p in (raiz / "pub").iterdir()})
        textos = TD.ler_cifrado(PALAVRA, raiz)
        confere("o dashboard lê as duas pastas juntas", TD.quadros(textos)["meta"]["liquidacao"]["ate"] == "2026-12-17")
        confere("nada em claro nos ficheiros", all(b"NOVAE" not in p.read_bytes() and b"2026-12-1" not in p.read_bytes()
                                                  for p in (raiz / "publico").iterdir()))
        with contextlib.suppress(TD.PalavraErrada):
            TD.ler_cifrado("outra", raiz)
            confere("o dashboard recusa outra palavra-passe", False)
        # ficheiros de trading/publico com outra palavra-passe (mudou no dashboard e não lá): mostra os do computador e di-lo
        for p in (raiz / "publico").iterdir():
            p.write_bytes(P._fechar({"meta.json": "{}"}, P._derivar("antiga", sal), sal))
        meta = json.loads(TD.ler_cifrado(PALAVRA, raiz)["meta.json"])
        confere("sem eles, o aviso", "não se leram" in meta["avisos"][0] and meta["liquidacao"]["ate"] == "2026-12-14", meta["avisos"])
    finally:
        shutil.rmtree(raiz)


def testar_blocos():
    d = dt.date
    confere("blocos de dez dias, seguidos e sem buracos", P.blocos(d(2026, 11, 1), d(2026, 12, 20)) == [
        (d(2026, 11, 1), d(2026, 11, 10)), (d(2026, 11, 11), d(2026, 11, 20)), (d(2026, 11, 21), d(2026, 11, 30)),
        (d(2026, 12, 1), d(2026, 12, 10)), (d(2026, 12, 11), d(2026, 12, 20))])
    confere("um dia só", P.blocos(d(2026, 12, 1), d(2026, 12, 1)) == [(d(2026, 12, 1), d(2026, 12, 1))])


def testar_comando():
    saida = io.StringIO()
    with mock.patch.dict(os.environ), contextlib.redirect_stdout(saida), mock.patch.object(P, "preparar", side_effect=AssertionError):
        os.environ.pop(P.SEGREDO, None)
        confere("sem a palavra-passe pára antes de descarregar", P.principal(["--gerar"]) == 1)
    confere("e diz onde o pôr", "variável de ambiente TRADING_PALAVRA_PASSE" in saida.getvalue(), saida.getvalue())
    raiz = Path(tempfile.mkdtemp())
    try:
        (raiz / "pub").mkdir()
        sal = bytes(range(20, 36))
        (raiz / "pub" / "base.bin").write_bytes(P._fechar({"meta.json": "{}"}, P._derivar(PALAVRA, sal), sal))
        original = P.conferir_palavra
        for palavra, args, codigo in ((PALAVRA, "--conferir-palavra", 0), ("outra", "--conferir-palavra", 1),
                                      ("", "--conferir-palavra", 1), ("outra", "--gerar", 1)):
            saida = io.StringIO()
            with mock.patch.dict(os.environ, {P.SEGREDO: palavra}), contextlib.redirect_stdout(saida), \
                    mock.patch.object(P, "conferir_palavra", lambda x: original(x, raiz)), \
                    mock.patch.object(P, "preparar", side_effect=AssertionError):
                confere(f"{args} com {palavra or 'nenhuma'}", P.principal([args]) == codigo, saida.getvalue())
                confere("a palavra-passe sai do ambiente antes de se abrir o browser", P.SEGREDO not in os.environ)
            confere("e nunca se mostra", not palavra or palavra not in saida.getvalue().replace("outra que", ""), saida.getvalue())
    finally:
        shutil.rmtree(raiz)
    pasta = tempfile.mkdtemp()
    try:
        for hoje, codigo in (("2026-12-22", 0), ("2026-12-23", 1)):
            saida = io.StringIO()
            with mock.patch.object(P.tempfile, "gettempdir", lambda: pasta), contextlib.redirect_stdout(saida), \
                    mock.patch.object(P, "preparar", conjunto_publico), \
                    mock.patch.object(P, "_agora", lambda: dt.datetime.fromisoformat(hoje)):
                confere("sondar", P.principal(["--sondar"]) == 0)
                confere(f"em dia a {hoje}?", P.principal(["--conferir"]) == codigo, saida.getvalue())
            confere("nenhum valor da empresa no registo", not any(v in saida.getvalue() for v in ("1.51", "1,51", "6.04", "NOVAE")), saida.getvalue())
    finally:
        shutil.rmtree(pasta)


def testar_enviar():
    """O script de publicação, com o git a sério: outro commit entra no ramo pelo meio."""
    bash = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"
    if os.name == "nt":                               # no Windows, o bash do PATH pode ser o do WSL
        bash = r"C:\Program Files\Git\bin\bash.exe"
    if not os.path.exists(bash):
        print("(sem bash: a publicação não se ensaiou)")
        return
    script = (Path(__file__).resolve().parent / "servidor_publico" / "enviar.sh").read_bytes().replace(b"\r\n", b"\n")
    base = Path(tempfile.mkdtemp())
    try:
        def git(onde, *a):
            r = subprocess.run(["git", "-C", str(onde), "-c", "user.name=t", "-c", "user.email=t@t", *a], capture_output=True, text=True, encoding="utf-8")
            confere(f"git {a[0]}", r.returncode == 0, r.stderr)
            return r.stdout.strip()

        def enviar():
            return subprocess.run([bash, str(base / "enviar.sh")], cwd=base / "robo", capture_output=True, text=True, encoding="utf-8",
                                  env=dict(os.environ, ESPERA_ENVIO="0"))
        (base / "enviar.sh").write_bytes(script)
        git(base, "init", "-q", "--bare", "-b", "main", "remoto.git")
        for quem in ("pc", "robo"):
            git(base, "clone", "-q", "remoto.git", quem)
            git(base / quem, "config", "user.name", "t"), git(base / quem, "config", "user.email", "t@t")
            if quem == "pc":
                git(base / "pc", "checkout", "-q", "-b", "main")
                (base / "pc" / "trading" / "pub").mkdir(parents=True)
                (base / "pc" / "trading" / "pub" / "base.bin").write_bytes(b"1")
                git(base / "pc", "add", "."), git(base / "pc", "commit", "-qm", "um"), git(base / "pc", "push", "-q", "origin", "main")
        (base / "robo" / "trading" / "publico").mkdir(parents=True)
        (base / "robo" / "trading" / "publico" / "base.bin").write_bytes(b"\x00A")
        (base / "robo" / "outro.txt").write_text("não é para publicar")
        (base / "pc" / "trading" / "pub" / "base.bin").write_bytes(b"2")
        git(base / "pc", "commit", "-qam", "dois"), git(base / "pc", "push", "-q", "origin", "main")
        r = enviar()
        confere("publica com o ramo a andar", r.returncode == 0 and "Publicado" in r.stdout, r.stdout + r.stderr)
        git(base / "pc", "pull", "-q", "--rebase", "origin", "main")
        ficheiros = git(base / "pc", "ls-files").splitlines()
        confere("só a pasta dos dados públicos", sorted(ficheiros) == ["trading/pub/base.bin", "trading/publico/base.bin"], ficheiros)
        confere("e o que o computador publicou fica", (base / "pc" / "trading" / "pub" / "base.bin").read_bytes() == b"2")
        r = enviar()
        confere("sem dados novos não há commit", r.returncode == 0 and "nada para publicar" in r.stdout, r.stdout + r.stderr)
    finally:
        def solta(f, caminho, _):
            os.chmod(caminho, 0o700)
            f(caminho)
        shutil.rmtree(base, onexc=solta) if sys.version_info >= (3, 12) else shutil.rmtree(base, onerror=solta)


if __name__ == "__main__":
    for t in (testar_contas, testar_calcular, testar_leituras, testar_juntar, testar_cifra, testar_blocos, testar_comando, testar_enviar):
        t()
    print(f"{falhas} falha(s)")
    sys.exit(bool(falhas))
