"""
lancamento.py — o lançamento de tarifários de um mês, do OMIP à Ficha de Produtos
================================================================================
O que se faz todos os meses, num sítio só: as cotações do OMIP, os pressupostos (margem, CGS, K interno, TAR…), o catálogo
(o que sai, o que entra) e, no fim, a Ficha de Produtos e o quadro da ERSE em Excel.

Aqui está só a lógica, sem Streamlit: o ecrã é o pricing_lancamento.py, as contas são as do tarifas.py e a ficha escreve-se
no ficha_xlsx.py. Um lançamento é um dicionário que se guarda num ficheiro (.json) com tudo o que é preciso para o refazer:
os pressupostos, o catálogo e a própria ficha de partida. A ficha que se exporta nunca leva margens nem K internos.
"""
from __future__ import annotations

import base64
import calendar
import copy
import datetime as dt
import io
import json
import re

import numpy as np
import pandas as pd

import ficha_xlsx as FX
import pricing_dados as PD
import tarifas as TF

VERSAO = 1
MUDANCA_GRANDE = 0.15                        # a partir daqui um preço que muda face à ficha anterior pede confirmação
MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro",
         "dezembro"]
DATAS = {"atualizacao": "Data de atualização", "oferta_inicio": "Início da oferta", "oferta_fim": "Fim da oferta",
         "oferta_contratacao": "Limite de contratualização", "campanha_inicio": "Início da campanha",
         "campanha_contratacao": "Campanha: contratar até", "campanha_fornecimento": "Campanha: fornecimento até"}
MODALIDADES = {"DD + FE": "Débito direto e fatura eletrónica", "DD ou FE": "Débito direto ou fatura eletrónica",
               "MB + FP": "Multibanco e fatura em papel", "Base": "Sem descontos"}
# em que coluna do ecrã fica cada K de um cartão
COLUNA_K = {"BTN": "k_btn", "BTN · fixa": "k_btn", "BTE e MT": "k_mt", "BTE e MT · fixa": "k_mt", "BTN · indexada": "ki_btn",
            "BTE e MT · indexada": "ki_mt"}


class ErroDoLancamento(Exception):
    """Falta alguma coisa, ou o que se pediu não faz sentido: diz-se a quem está a ver, em vez de se inventar."""


def nome_mes(d: dt.date) -> str:
    return f"{MESES[d.month - 1]} de {d.year}"


def fim_do_mes(d: dt.date) -> dt.date:
    return d.replace(day=calendar.monthrange(d.year, d.month)[1])


def mes_por_omissao(hoje: dt.date) -> dt.date:
    """O mês que se está a preparar: a partir de meio do mês, o seguinte."""
    m = hoje.replace(day=1)
    return TF.mais_meses(m, 1) if hoje.day > 15 else m


def datas_do_mes(mes: dt.date, hoje: dt.date) -> dict:
    return {k: v.isoformat() for k, v in {
        "atualizacao": hoje, "oferta_inicio": mes, "oferta_fim": fim_do_mes(mes), "oferta_contratacao": fim_do_mes(mes),
        "campanha_inicio": mes, "campanha_contratacao": mes.replace(day=15), "campanha_fornecimento": fim_do_mes(mes)}.items()}


# ------------------------------------------------------------------ começar, mudar de mês, guardar e abrir
def novo(q: dict, cot: dict, mes: dt.date, hoje: dt.date, lida: dict, nome_ficha: str) -> dict:
    """Um lançamento novo: os pressupostos publicados, as cotações de hoje e o catálogo da ficha de partida."""
    base = (q.get("lancamento") or {}).get("pressupostos")
    if not base:
        raise ErroDoLancamento("os pressupostos do lançamento ainda não estão nos dados deste servidor")
    par = TF.pressupostos_de_partida(base, cot, mes)
    w = {"versao": VERSAO, "mes": mes.isoformat(), "datas": datas_do_mes(mes, hoje), "par": par, "ficha": nome_ficha}
    trocar_ficha(w, lida, nome_ficha)
    return w


def mudar_mes(w: dict, mes: dt.date, cot: dict, hoje: dt.date) -> None:
    """O mesmo catálogo, margens e K noutro mês: mudam as datas, o início dos contratos, os trimestres das TRUST, as
    cotações (as de hoje) e o ano das TAR."""
    par, n = w["par"], len(w["par"]["trust"])
    fresco = TF.pressupostos_de_partida({}, cot, mes)
    if fresco["ano_regulado"] != par["ano_regulado"]:
        par.pop("regulado", None)
    par.update({k: fresco[k] for k in ("lancamento", "inicio", "cotacoes", "ano_regulado")})
    par["trust"] = [d.isoformat() for d in TF.trimestres_trust(mes, n)]
    w.update(mes=mes.isoformat(), datas=datas_do_mes(mes, hoje))


def trocar_ficha(w: dict, lida: dict, nome: str) -> None:
    """Outra ficha de partida: o catálogo passa a ser o dela. A ficha não diz os K internos (não é para sair da empresa): um
    tarifário com K próprio que aqui ainda não o tenha fica com o do produto, e o ecrã avisa."""
    w.update(catalogo=copy.deepcopy(lida["catalogo"]), ficha=nome, k_por_confirmar=[])
    par, proprios = w["par"], {e["proprio"]: e["cartoes"][0]["produto"] for e in lida["catalogo"] if e.get("proprio")}
    for nome_p, produto in proprios.items():
        if nome_p not in par.setdefault("k_proprio", {}):
            par["k_proprio"][nome_p] = {"omissao": list(par["k_interno"][produto]["omissao"])}
            w["k_por_confirmar"].append(nome_p)


def para_ficheiro(w: dict, ficha: bytes) -> bytes:
    return json.dumps({"o_que": "lançamento de tarifários", "guardado": dt.datetime.now().isoformat(" ", "minutes"), **w,
                       "ficha_b64": base64.b64encode(ficha).decode("ascii")}, ensure_ascii=False, indent=1).encode("utf-8")


def de_ficheiro(dados: bytes) -> tuple[dict, bytes]:
    try:
        j = json.loads(dados.decode("utf-8"))
        ficha = base64.b64decode(j.pop("ficha_b64"))
        if j.pop("o_que") != "lançamento de tarifários" or int(j["versao"]) > VERSAO:
            raise ValueError
        lida = FX.ler(ficha)
        TF.cotacoes_de_json(j["par"]["cotacoes"])
        folhas = {e["folha"]: len(e["cartoes"]) for e in lida["catalogo"]}
        if not j["catalogo"] or any(c["modelo"] >= folhas[e["modelo"]] for e in j["catalogo"] for c in e["cartoes"]):
            raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError, UnicodeDecodeError, FX.ErroDaFicha):
        raise ErroDoLancamento("não é um lançamento guardado por este dashboard, ou está estragado") from None
    j.pop("guardado", None)
    return j, ficha


# ------------------------------------------------------------------ catálogo
def titulo(e: dict, c: dict, trust: list[str]) -> str:
    t = f"{e['nome']} · {c['prazo']} meses" if c.get("prazo") and str(c["prazo"]) not in e["nome"] else e["nome"]
    if c.get("trimestre") is not None:
        k = c["trimestre"]
        t += f" · início em {TF.nome_trimestre(dt.date.fromisoformat(trust[k]))}" if k < len(trust) else " · sem trimestre"
    return t


def ativo(w: dict) -> list[dict]:
    """O catálogo que se vai publicar: sem o que saiu."""
    out = []
    for e in w["catalogo"]:
        carts = [{k: v for k, v in c.items() if k != "fora"} for c in e["cartoes"] if not c.get("fora")]
        if carts and not e.get("fora"):
            out.append({**{k: v for k, v in e.items() if k != "fora"}, "cartoes": carts})
    return out


def tabela_do_catalogo(w: dict) -> pd.DataFrame:
    """Uma linha por cartão dos tarifários que ficam (`i` e `j` dizem onde está no catálogo)."""
    linhas = []
    for i, e in enumerate(w["catalogo"]):
        if e.get("fora"):
            continue
        for j, c in enumerate(e["cartoes"]):
            k = dict(zip((COLUNA_K[r] for r in c["k_rotulos"]), c["k"]))
            linhas.append({"i": i, "j": j, "fica": not c.get("fora"), "titulo": titulo(e, c, w["par"]["trust"]),
                           "folha": e["folha"], "calculo": TF.PRODUTOS.get(c["produto"], "") if c["energia"] else "Só a potência e o K",
                           **{x: k.get(x, np.nan) for x in ("k_btn", "k_mt", "ki_btn", "ki_mt")}})
    return pd.DataFrame(linhas)


def aplicar_tabela(w: dict, t: pd.DataFrame) -> None:
    """O que se mudou na tabela passa para o catálogo. Um K só se escreve onde o cartão o tem."""
    for r in t.to_dict("records"):
        c = w["catalogo"][int(r["i"])]["cartoes"][int(r["j"])]
        c["fora"] = not bool(r["fica"])
        for n, rot in enumerate(c["k_rotulos"]):
            v = r[COLUNA_K[rot]]
            if v is not None and not pd.isna(v):
                c["k"][n] = float(v)


def _ordem(c: dict) -> tuple:
    return (c.get("prazo") or 0, c["trimestre"] if c.get("trimestre") is not None else -1)


def acrescentar(w: dict, i: int, j: int, prazo: int, nome: str | None = None, trimestre: int | None = None,
                k_btn: float | None = None, k_mt: float | None = None, k_interno: tuple[float, float] | None = None) -> str:
    """Um cartão novo a partir do cartão j do tarifário i: outro prazo ou trimestre na mesma folha, ou (com `nome`) um tarifário
    novo numa folha dele, com o K interno próprio se for dado. -> o título do que entrou"""
    par, e = w["par"], w["catalogo"][i]
    c = copy.deepcopy(e["cartoes"][j])
    c.pop("fora", None)
    c.update(prazo=int(prazo), titulo="")
    if c["trimestre"] is not None or trimestre is not None:
        c["trimestre"] = trimestre if trimestre is not None else c["trimestre"]
    for rot, v in ((r, {"k_btn": k_btn, "k_mt": k_mt}.get(COLUNA_K[r])) for r in list(c["k_rotulos"])):
        if v is not None:
            c["k"][c["k_rotulos"].index(rot)] = float(v)
    if c["energia"] and str(prazo) not in par["margem"]:
        raise ErroDoLancamento(f"não há margem definida para contratos de {prazo} meses")
    nome = (nome or "").strip()
    trust_novo = c["produto"] == "TRUST" and not nome and int(prazo) != e["cartoes"][0]["prazo"]
    if trust_novo:                                        # cada prazo das TRUST tem a folha dele
        antes = e["cartoes"][0]["prazo"]
        nome, folha = re.sub(rf"\b{antes}\b", str(prazo), e["nome"]), f"TRUST {prazo}m"
    else:
        folha = nome
    if nome:
        if any(folha.lower() == x["folha"].lower() for x in w["catalogo"]):
            raise ErroDoLancamento(f"já há um tarifário com o nome «{folha}» no catálogo")
        if len(folha) > 31 or re.search(r"[\[\]:*?/\\]", folha) or folha.upper() == "AUX":
            raise ErroDoLancamento("o nome vai para uma folha do Excel: até 31 letras e sem [ ] : * ? / \\")
        proprio = None
        if k_interno is not None:
            proprio = nome
            par.setdefault("k_proprio", {})[nome] = {"omissao": [float(k_interno[0]), float(k_interno[1])]}
        novo_e = {"folha": folha, "modelo": e["modelo"], "nome": nome, "proprio": proprio or (None if trust_novo else e.get("proprio")),
                  "cartoes": [c]}
        w["catalogo"].insert(i + 1, novo_e)
        return titulo(novo_e, c, par["trust"])
    if any(_ordem(x) == _ordem(c) and not x.get("fora") for x in e["cartoes"]):
        raise ErroDoLancamento(f"o catálogo já tem «{titulo(e, c, par['trust'])}»")
    e["cartoes"] = [x for x in e["cartoes"] if _ordem(x) != _ordem(c)] + [c]
    e["cartoes"].sort(key=_ordem)
    e.pop("fora", None)
    return titulo(e, c, par["trust"])


# ------------------------------------------------------------------ preços novos e preços da ficha de partida
def chave(e: dict, c: dict) -> tuple:
    return (c["produto"], int(c["prazo"]), c.get("trimestre"), e.get("proprio") or None)


def _k_do_cartao(c: dict) -> tuple[float, float]:
    k = dict(zip((COLUNA_K[r] for r in c["k_rotulos"]), c["k"]))
    return float(k.get("k_btn", 0.0)), float(k.get("k_mt", 0.0))


def _pesos_mt(q: dict) -> dict:
    t = q["pesos"]
    out = {}
    for ciclo in ("semanal", "diario"):
        x = t[(t["perfil"] == "A") & (t["tipo"] == ciclo)]
        if x.empty:
            raise ErroDoLancamento("faltam os pesos do perfil A da ERSE nos dados do pricing")
        out[ciclo] = {p: float(x.iloc[0][p]) for p in TF.PERIODOS}
    return out


def _resumo(p: dict, kb: float, kn: float, pesos: dict) -> dict:
    """Três preços que dizem como anda um cartão (€/kWh, débito direto e fatura eletrónica, já com o K do agente)."""
    m = {ln: sum(pesos[ln[1]][x] * p["nbtn"][ln][x] for x in TF.PERIODOS) + kn / 1000 for ln in
         (("MT", "semanal"), ("BTE", "diario"))}
    return {"simples": p["btn"][6.9]["simples"] + kb / 1000, "bte": m[("BTE", "diario")], "mt": m[("MT", "semanal")]}


def comparar(w: dict, calc: TF.Calculo, lida: dict, q: dict) -> pd.DataFrame:
    """Cada cartão com energia do catálogo, com os preços novos e os da ficha de partida ao lado. Uma TRUST compara-se com a do
    mesmo trimestre; se a ficha não a tiver, com a do trimestre mais perto."""
    pesos, antigos = _pesos_mt(q), FX.sem_k(lida)
    k_antigo = {}
    for e in lida["catalogo"]:
        for c in e["cartoes"]:
            if c["energia"] and c["produto"]:
                tri = lida["trimestres"][c["trimestre"]] if c["trimestre"] is not None else None
                k_antigo[(e["folha"], c["prazo"], tri)] = (c["produto"], _k_do_cartao(c), e.get("proprio") or None)
    out = []
    for i, e in enumerate(w["catalogo"]):
        for j, c in enumerate(e["cartoes"]):
            if e.get("fora") or c.get("fora") or not (c["energia"] and c["produto"]):
                continue
            kb, kn = _k_do_cartao(c)
            linha = {"i": i, "j": j, "titulo": titulo(e, c, w["par"]["trust"]), "k_btn": kb, "k_mt": kn,
                     **_resumo(calc.da_chave(chave(e, c)), kb, kn, pesos)}
            alvo = None
            if c["trimestre"] is not None:
                d = dt.date.fromisoformat(w["par"]["trust"][c["trimestre"]])
                alvo = TF.trimestre(d)
            cand = [k for k in k_antigo if k[1] == c["prazo"] and (k[0] in (e["folha"], e["modelo"]))]
            if cand:
                k = min(cand, key=lambda x: (abs((x[2][0] - alvo[0]) * 4 + x[2][1] - alvo[1]) if alvo and x[2] else 0,
                                             x[0] != e["folha"]))
                prod, (kb0, kn0), prop = k_antigo[k]
                a = _resumo(antigos[(prod, k[1], k[2], prop)], kb0, kn0, pesos)
                linha.update({f"{x}_antes": a[x] for x in a})
                linha["com"] = f"início em Q{k[2][1]} {k[2][0]}" if k[2] and k[2] != alvo else ""
            else:
                linha.update(simples_antes=np.nan, bte_antes=np.nan, mt_antes=np.nan, com="não estava na ficha")
            for x in ("simples", "bte", "mt"):
                linha[f"{x}_muda"] = linha[x] / linha[f"{x}_antes"] - 1
            out.append(linha)
    return pd.DataFrame(out)


def k_da_ficha(calc: TF.Calculo, lida: dict) -> dict:
    """O K interno que os preços da ficha de partida deixam aos custos de agora: {(produto, prazo): (BTN, BTE e MT)}. Nas
    TRUST, a média dos trimestres."""
    juntos: dict = {}
    for (prod, prazo, tri, prop), p in FX.sem_k(lida).items():
        if prop:
            continue
        ini = calc.inicio("MAX") if tri is None else max(dt.date(tri[0], 3 * tri[1] - 2, 1), calc.inicio("MAX"))
        k = TF.k_implicito(prod, calc.custo(ini, prazo), calc.reg, calc.par, prazo, p)
        juntos.setdefault((prod, prazo), []).append((k["BTN"], k["NBTN"]))
    return {ch: tuple(float(np.mean([x[n] for x in v])) for n in (0, 1)) for ch, v in juntos.items()}


def tabela_dos_k(w: dict, da_ficha: dict) -> pd.DataFrame:
    """O K interno de cada produto e prazo do catálogo, com o que a ficha de partida deixa aos custos de agora ao lado."""
    usados = {(ch[0], ch[1], ch[3]) for e in ativo(w) for c in e["cartoes"] if c["energia"] and c["produto"]
              for ch in [chave(e, c)]}
    linhas = []
    for prod, prazo, prop in sorted(usados, key=lambda x: (x[2] or "", list(TF.PRODUTOS).index(x[0]), x[1])):
        tab = w["par"].get("k_proprio", {}).get(prop) if prop else w["par"]["k_interno"][prod]
        k = tab.get(str(prazo)) or tab["omissao"]
        f = (np.nan, np.nan) if prop else da_ficha.get((prod, prazo), (np.nan, np.nan))
        linhas.append({"produto": prod, "prazo": prazo, "proprio": prop or "", "nome": f"{prop or TF.PRODUTOS[prod]} · {prazo} meses",
                       "k_btn": float(k[0]), "k_mt": float(k[1]), "ficha_btn": round(f[0], 1), "ficha_mt": round(f[1], 1)})
    return pd.DataFrame(linhas)


def aplicar_k(w: dict, t: pd.DataFrame, da_ficha: bool = False) -> None:
    for r in t.to_dict("records"):
        v = (r["ficha_btn"], r["ficha_mt"]) if da_ficha else (r["k_btn"], r["k_mt"])
        if any(x is None or pd.isna(x) for x in v):
            continue
        tab = w["par"]["k_proprio"][r["proprio"]] if r["proprio"] else w["par"]["k_interno"][r["produto"]]
        tab[str(int(r["prazo"]))] = [float(v[0]), float(v[1])]


def mudam_muito(comp: pd.DataFrame) -> pd.DataFrame:
    """Os cartões em que algum dos três preços muda mais do que MUDANCA_GRANDE, os que mais mudam primeiro (`pior`)."""
    if comp.empty:
        return comp
    m = comp[["simples_muda", "bte_muda", "mt_muda"]].to_numpy(dtype=float)
    k = np.abs(np.nan_to_num(m)).argmax(axis=1)
    x = comp.assign(pior=m[np.arange(len(m)), k])
    return x[x["pior"].abs() > MUDANCA_GRANDE].sort_values("pior", key=lambda s: -s.abs())


def problemas(w: dict, calc: TF.Calculo, comp: pd.DataFrame, cot_hoje: dict | None, hoje: dt.date) -> tuple[list[str], list[str]]:
    """-> (o que impede exportar, o que é preciso confirmar)."""
    maus, avisos = [], list(calc.avisos)
    for x in w.get("k_por_confirmar", []):
        avisos.append(f"«{x}» tem K interno próprio e a ficha não o diz: ficou com o do produto. Confirma-o nos pressupostos.")
    if not ativo(w):
        maus.append("O catálogo está vazio.")
    maus += [f"{r['titulo']}: há preços negativos ou a zero." for r in comp.to_dict("records")
             if min(r["simples"], r["bte"], r["mt"]) <= 0]
    if len(g := mudam_muito(comp)):
        pior = g.iloc[0]
        avisos.append((f"{len(g)} tarifários mudam" if len(g) > 1 else "Um tarifário muda") + f" mais de {100 * MUDANCA_GRANDE:.0f}% face "
                      f"à ficha de partida. {'O que mais muda' if len(g) > 1 else 'É o'} {'é o ' if len(g) > 1 else ''}{pior['titulo']} "
                      f"({100 * pior['pior']:+.0f}%). Estão todos em «Preços novos».")
    d = {k: dt.date.fromisoformat(v) for k, v in w["datas"].items()}
    if d["oferta_fim"] < d["oferta_inicio"]:
        maus.append("A oferta acaba antes de começar.")
    if d["campanha_contratacao"] < d["campanha_inicio"] or d["campanha_fornecimento"] < d["campanha_inicio"]:
        maus.append("As datas da campanha estão trocadas.")
    inicio = dt.date.fromisoformat(w["par"]["inicio"])
    if inicio < dt.date.fromisoformat(w["mes"]):
        maus.append("Os contratos começam antes do mês do lançamento.")
    if int(w["par"]["ano_regulado"]) != inicio.year:
        avisos.append(f"Os contratos começam em {inicio.year} e as TAR são de {w['par']['ano_regulado']}.")
    elif inicio.year not in TF.REGULADOS and not w["par"].get("regulado"):
        avisos.append(f"Ainda não há TAR de {inicio.year}: valem as de {max(TF.REGULADOS)}. Escreve as novas nos pressupostos.")
    cot = dt.date.fromisoformat(w["par"]["cotacoes"]["data"])
    if (hoje - cot).days > 7:
        avisos.append(f"As cotações do OMIP são de {cot:%d/%m/%Y}, há {(hoje - cot).days} dias.")
    return maus, avisos


# ------------------------------------------------------------------ exportar
def exportar_ficha(w: dict, calc: TF.Calculo, ficha: bytes) -> bytes:
    """A Ficha de Produtos do mês, já conferida (o ficha_xlsx relê o que escreveu e compara com os preços)."""
    op = {k: dt.date.fromisoformat(w["datas"][k]) for k in FX.OPCOES_DATAS}
    op.update(trust=[dt.date.fromisoformat(d) for d in w["par"]["trust"]], go=calc.potencia_go(),
              tar_potencia={n: calc.reg["pot"][n] for n in ("MT", "BTE")})
    return FX.escrever(ficha, ativo(w), calc.da_chave, op)


def nome_do_ficheiro(w: dict) -> str:
    d = dt.date.fromisoformat(w["mes"])
    return f"Ficha de Produtos {MESES[d.month - 1].capitalize()} {d.year % 100:02d}"


def exportar_erse(w: dict, calc: TF.Calculo, i: int, j: int, k_btn: float) -> bytes:
    e, c = w["catalogo"][i], w["catalogo"][i]["cartoes"][j]
    return FX.tabela_erse(calc.da_chave(chave(e, c)), k_btn, titulo(e, c, w["par"]["trust"]))


def folha_de_calculo(w: dict, calc: TF.Calculo, comp: pd.DataFrame) -> bytes:
    """As contas do lançamento num Excel de uso interno, para arquivo e conferência: as cotações, a previsão de cada mês, o custo
    de cada período, os preços com e sem o K do agente e a comparação com a ficha de partida."""
    par, cot = w["par"], w["par"]["cotacoes"]
    maior = max([int(c["prazo"]) for e in ativo(w) for c in e["cartoes"] if c["energia"] and c["prazo"]] or [12])
    prev = calc.custo(calc.inicio("MAX"), maior)["prev"]
    custos, precos = [], []
    for e in ativo(w):
        for c in e["cartoes"]:
            if not (c["energia"] and c["produto"]):
                continue
            t, ch, (kb, kn) = titulo(e, c, par["trust"]), chave(e, c), _k_do_cartao(c)
            ini = calc.inicio("TRUST", par["trust"][c["trimestre"]]) if c["trimestre"] is not None else calc.inicio(c["produto"])
            cu, p, (ib, inb) = calc.custo(ini, ch[1]), calc.da_chave(ch), calc.k(ch[0], ch[1], ch[3])
            fam = "FLEX" if ch[0] == "FLEX" else "MAX"
            for ln in TF.LINHAS_NBTN:
                custos += [{"Tarifário": t, "Linha": TF.NOME_LINHA[ln], "Período": PD.NOME_PERIODO[x], "Início": ini,
                            "OMIE previsto (€/MWh)": cu["nbtn"][ln][x], "K interno (€/MWh)": inb} for x in TF.PERIODOS]
                precos += [{"Tarifário": t, "Linha": TF.NOME_LINHA[ln], "Preço": PD.NOME_PERIODO[x], "Sem K do agente (€/kWh)":
                            p["nbtn"][ln][x], "K do agente (€/MWh)": kn, "DD + FE (€/kWh)": p["nbtn"][ln][x] + kn / 1000}
                           for x in TF.PERIODOS]
            for seg, nome in (("BTN", "BTN até 20,7 kVA"), ("BTN>", "BTN acima de 20,7 kVA")):
                custos += [{"Tarifário": t, "Linha": nome, "Período": TF.NOME_OPCAO[o], "Início": ini,
                            "OMIE previsto (€/MWh)": v, "K interno (€/MWh)": ib} for o, v in cu["btn"][fam][seg].items()
                           if seg == "BTN" or o in ("ponta", "cheias", "vazio")]
            for kva, l in p["btn"].items():
                precos.append({"Tarifário": t, "Linha": f"BTN {kva:g} kVA", "Preço": "Potência (€/dia)",
                               "Sem K do agente (€/kWh)": p["potencia"][kva], "K do agente (€/MWh)": np.nan,
                               "DD + FE (€/kWh)": p["potencia"][kva]})
                precos += [{"Tarifário": t, "Linha": f"BTN {kva:g} kVA", "Preço": TF.NOME_OPCAO[o], "Sem K do agente (€/kWh)": v,
                            "K do agente (€/MWh)": kb, "DD + FE (€/kWh)": v + kb / 1000} for o, v in l.items()]
    pressup = [("Lançamento", nome_mes(dt.date.fromisoformat(w["mes"]))), ("Início dos contratos", par["inicio"]),
               ("Cotações do OMIP de", cot["data"]), ("TAR e perdas", calc.reg["fonte"]), ("Ficha de partida", w["ficha"]),
               *((f"Margem a {p} meses", v) for p, v in par["margem"].items()),
               *((f"CGS {n} (€/MWh)", v) for n, v in par["cgs"].items()), ("Custos indiretos (€/MWh)", par["custos_indiretos"]),
               ("Fee (€/MWh)", par["fee"]),
               *((f"Método: {TF.NOME_METODO[m]}", "sim" if v else "não") for m, v in {**TF.METODO, **par["metodo"]}.items())]
    cota = [(k, "mês", v) for k, v in cot["mes"].items()] + [(k, "trimestre", v) for k, v in cot["tri"].items()] + \
           [(k, "ano", v) for k, v in cot["ano"].items()]
    comp = comp.drop(columns=["i", "j"], errors="ignore").rename(columns={
        "titulo": "Tarifário", "k_btn": "K BTN", "k_mt": "K BTE e MT", "simples": "BTN simples 6,9 kVA", "bte": "BTE diário",
        "mt": "MT semanal", "simples_antes": "BTN simples antes", "bte_antes": "BTE antes", "mt_antes": "MT antes",
        "com": "Comparado com", "simples_muda": "BTN simples muda", "bte_muda": "BTE muda", "mt_muda": "MT muda"})
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as xl:
        for nome, df in (("Pressupostos", pd.DataFrame(pressup, columns=["Pressuposto", "Valor"])),
                         ("Cotações OMIP", pd.DataFrame(cota, columns=["Contrato", "Tipo", "€/MWh"])),
                         ("Previsão mensal", prev.rename(columns={"mes": "Mês", "preco": "Preço (€/MWh)", "fonte": "Cotação usada"})),
                         ("Custos", pd.DataFrame(custos)), ("Preços", pd.DataFrame(precos)), ("Comparação", comp)):
            df.to_excel(xl, sheet_name=nome, index=False)
            ws = xl.sheets[nome]
            ws.freeze_panes = "A2"
            for k, col in enumerate(df.columns, 1):
                larg = max([len(str(col))] + [len(str(x)) for x in df[col].head(200) if not isinstance(x, float)])
                ws.column_dimensions[ws.cell(1, k).column_letter].width = min(max(12, larg + 2), 70)
                for linha in range(2, ws.max_row + 1) if nome != "Pressupostos" else ():
                    x = ws.cell(linha, k)
                    if isinstance(x.value, float):
                        x.number_format = "0.0%" if "muda" in str(col) else "0.00000" if "kWh" in str(col) or nome == "Comparação" else "0.00"
                    elif isinstance(x.value, dt.date):
                        x.number_format = "DD/MM/YYYY"
    return out.getvalue()
