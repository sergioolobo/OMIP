"""O cálculo dos tarifários do lançamento mensal (Dashboard Pricing, aba «Lançamento»), sem ecrã.

É o que se fazia no livro «… - Novos preços.xlsx»: a previsão do OMIE mês a mês a partir do OMIP (folhas «Preços OMIE +
OMIP» e «Previsao»), o custo de cada período horário (folhas «Custo PHorario») e, por modalidade, o preço da energia e da
potência (folhas «Tarif xM Truque Potencia»), até às células da AUX da Ficha de Produtos.

As modalidades, com o custo = a média dos preços previstos no período × (1 + margem do prazo):

  FLEX (PowerFLEX Fixo e, com ele, a PowerGO Fixo)
      BTN       energia = (custo + CGS) × perdas + TAR + custos indiretos + fee + K interno − o que a potência já recupera
                potência = TAR + o que a potência recupera
      BTE e MT  energia = (custo + CGS) × perdas + custos indiretos + fee + K interno      (as TAR são cobradas à parte)
  MAX (PowerMAX e PowerMAX Misto) e TRUST
      energia = custo + custos indiretos + fee + K interno      (perdas, CGS e TAR são cobrados à parte)
      potência = o que a potência recupera (na MAX, nunca menos do que o mínimo)

O K do agente não entra: a ficha soma-o no cartão.

O método tem cinco escolhas (`METODO`). Desligadas, as contas são as do livro, com todos os meses do prazo; ligadas (por
omissão), cada uma corrige uma coisa que o livro não faz:
  conciliar       um mês sem cotação leva o que falta para o trimestre e o ano darem a cotação deles;
  hora_lisboa     os períodos da ERSE são em hora de Lisboa e os preços do OMIE em hora de Espanha: no livro cada hora lê o
                  preço da hora anterior;
  dias            sábados, domingos e feriados com os períodos e os preços deles (o livro aplica a grelha dos dias úteis
                  a todos os dias);
  periodos_novos  os períodos da Diretiva ERSE 3/2026 a partir da data em que passam a valer;
  perfil          cada hora pesa pelo consumo (os perfis da ERSE) e não por igual, também ao juntar períodos no simples, no
                  bi-horário e no tri-horário.

Nada de margens nem de K neste ficheiro (o repositório é público): vêm dos parâmetros cifrados."""
from __future__ import annotations

import calendar
import copy
import datetime as dt

import numpy as np
import pandas as pd

import pricing_dados as PD

PERIODOS = PD.PERIODOS
POTENCIAS = [1.15, 2.3, 3.45, 4.6, 5.75, 6.9, 10.35, 13.8, 17.25, 20.7, 27.6, 34.5, 41.4]
SO_SIMPLES = (1.15, 2.3)                     # a bi e a tri-horária começam nos 3,45 kVA
LIMITE_BTN = 20.7                            # até aqui há simples e bi-horária; acima só tri
LINHAS_NBTN = [("MT", "semanal"), ("MT", "opcional"), ("BTE", "semanal"), ("BTE", "diario")]   # a ordem da ficha
NOME_LINHA = {("MT", "semanal"): "MT · Semanal", ("MT", "opcional"): "MT · Semanal opcional",
              ("BTE", "semanal"): "BTE · Semanal", ("BTE", "diario"): "BTE · Diário"}
OPCOES_BTN = ["simples", "fv", "v", "ponta", "cheias", "vazio"]
NOME_OPCAO = {"simples": "Simples", "fv": "Bi · Fora de vazio", "v": "Bi · Vazio", "ponta": "Tri · Ponta",
              "cheias": "Tri · Cheias", "vazio": "Tri · Vazio"}
PRODUTOS = {"FLEX": "PowerFLEX Fixo", "MAX": "PowerMAX e Misto", "TRUST": "TRUST"}
PRAZOS = [12, 15, 18, 24, 36]
METODO = {"conciliar": True, "hora_lisboa": True, "dias": True, "periodos_novos": True, "perfil": True}
METODO_LIVRO = dict.fromkeys(METODO, False)
NOME_METODO = {
    "conciliar": "Previsão conciliada com o trimestre e o ano do OMIP",
    "hora_lisboa": "Preços do OMIE em hora de Lisboa, como os períodos",
    "dias": "Sábados, domingos e feriados com os períodos deles",
    "periodos_novos": "Períodos horários de 2027, a partir da data em que valem",
    "perfil": "Pesar cada hora pelo consumo (perfis da ERSE)",
}
PERFIL = {"BTN": "C", "BTN>": "A", "BTE": "A", "MT": "A"}      # o perfil da ERSE de cada segmento
MODALIDADES = {"DD + FE": 1.0, "DD ou FE": 0.775 / 0.75, "MB + FP": 0.8 / 0.75, "Base": 1 / 0.75}


class ErroDeTarifa(Exception):
    """Falta alguma coisa sem a qual o preço seria inventado."""


# ------------------------------------------------------------------ valores regulados (ERSE)
# As TAR e as perdas de cada ano. As de 2026 são as do livro de tarifários (folhas «TARs» e «Perdas»); as de 2027, as da
# Diretiva ERSE n.º 7/2026, de 15 de dezembro (art. 15.º; os fatores de perdas de cada nível já multiplicados pelos dos
# níveis acima dele). tar: €/kWh; pot: €/(kW.dia) em horas de ponta e contratada, ou €/dia por escalão em BTN.
def _p(p, c, vn, sv) -> dict:
    return {"P": p, "C": c, "VN": vn, "SV": sv}


def _acumular(*fatores) -> dict:
    out = dict.fromkeys(PERIODOS, 1.0)
    for f in fatores:
        out = {k: out[k] * (1 + f[k] / 100) for k in PERIODOS}
    return out


_F27 = {"AT/RNT": _p(2.59, 2.39, 2.41, 2.23), "AT": _p(1.57, 1.44, 1.16, 1.05), "MT": _p(4.40, 4.04, 3.23, 2.83),
        "BT": _p(8.91, 8.15, 7.54, 6.04)}

REGULADOS = {
    2026: {
        "fonte": "folhas «TARs» e «Perdas» do livro de tarifários (valores de 2026)",
        "tar": {"MT": _p(0.0203, 0.0182, 0.0146, 0.0129), "BTE": _p(0.0397, 0.0353, 0.0285, 0.0237),
                "AT": _p(0.0125, 0.0115, 0.0102, 0.0094), "MAT": _p(0.0073, 0.0069, 0.0067, 0.0063),
                "BTN": {"simples": 0.0607, "fv": 0.0835, "v": 0.0158, "ponta": 0.2452, "cheias": 0.0412, "vazio": 0.0158},
                "BTN>": {"ponta": 0.2457, "cheias": 0.0524, "vazio": 0.0150}},
        "pot": {"MAT": (0.0716, 0.0126), "AT": (0.1515, 0.0089), "MT": (0.2435, 0.0458), "BTE": (0.5521, 0.0563),
                "BTN": dict(zip(POTENCIAS, [0.0573, 0.1145, 0.1718, 0.2291, 0.2864, 0.3436, 0.5154, 0.6872, 0.8591,
                                            1.0309, 1.3248, 1.6560, 1.9872]))},
        "perdas": {"BT": {"diario": _p(1.17304, 1.16115, 1.14518, 1.12508),
                          "semanal": _p(1.17494, 1.16261, 1.14634, 1.12508)},
                   "MT": {"semanal": _p(1.08016, 1.07564, 1.06764, 1.06), "opcional": _p(1.08032, 1.07581, 1.06724, 1.06014)},
                   "AT": {"semanal": _p(1.03645, 1.03467, 1.03327, 1.03055),
                          "opcional": _p(1.03614, 1.03483, 1.03307, 1.03071)}},
    },
    2027: {
        "fonte": "Diretiva ERSE n.º 7/2026, de 15/12/2026 (em vigor desde 01/01/2027)",
        "tar": {"MT": _p(0.0168, 0.0145, 0.0120, 0.0110), "BTE": _p(0.0304, 0.0252, 0.0210, 0.0180),
                "AT": _p(0.0113, 0.0101, 0.0091, 0.0087), "MAT": _p(0.0078, 0.0071, 0.0069, 0.0067),
                "BTN": {"simples": 0.0457, "fv": 0.0609, "v": 0.0150, "ponta": 0.1658, "cheias": 0.0333, "vazio": 0.0150},
                "BTN>": {"ponta": 0.1758, "cheias": 0.0433, "vazio": 0.0150}},
        "pot": {"MAT": (0.0624, 0.0087), "AT": (0.1326, 0.0062), "MT": (0.2124, 0.0335), "BTE": (0.5034, 0.0464),
                "BTN": dict(zip(POTENCIAS, [0.0539, 0.1079, 0.1618, 0.2157, 0.2697, 0.3236, 0.4854, 0.6472, 0.8090,
                                            0.9708, 1.2944, 1.6181, 1.9417]))},
        "perdas": {"BT": {"semanal": _acumular(*_F27.values())},
                   "MT": {"semanal": _acumular(_F27["AT/RNT"], _F27["AT"], _F27["MT"])},
                   "AT": {"semanal": _acumular(_F27["AT/RNT"], _F27["AT"])}},
    },
}


def regulados(ano: int) -> dict:
    """Os valores regulados de um ano; o último conhecido se o ano ainda não tiver os dele (o ecrã avisa)."""
    if ano in REGULADOS:
        return REGULADOS[ano]
    antes = [a for a in REGULADOS if a < ano]
    if not antes:
        raise ErroDeTarifa(f"não há TAR nem perdas de {ano}")
    return REGULADOS[max(antes)]


def regulado_para_json(reg: dict) -> dict:
    """Os valores regulados de um ano numa forma que se guarda e se muda no ecrã (os de um ano que a ERSE acabe de publicar)."""
    return {"fonte": reg["fonte"], "tar": copy.deepcopy(reg["tar"]), "perdas": copy.deepcopy(reg["perdas"]),
            "pot": {n: {_kva(k): v for k, v in x.items()} if n == "BTN" else {"ponta": x[0], "contratada": x[1]}
                    for n, x in reg["pot"].items()}}


def regulado_de_json(j: dict) -> dict:
    reg = {**copy.deepcopy(j), "pot": {n: {float(k): float(v) for k, v in x.items()} if n == "BTN" else
                                       (float(x["ponta"]), float(x["contratada"])) for n, x in j["pot"].items()}}
    for onde, v in [(f"TAR {n}", v) for n, x in reg["tar"].items() for v in x.values()] + \
                   [(f"potência {n}", v) for n, x in j["pot"].items() for v in x.values()]:
        if not 0 <= float(v) < 10:
            raise ErroDeTarifa(f"{onde}: {v!r} não é um valor de tarifa de acesso")
    for n, x in reg["perdas"].items():
        for ciclo, y in x.items():
            for v in y.values():
                if not 1 <= float(v) < 1.5:
                    raise ErroDeTarifa(f"perdas {n} ({ciclo}): {v!r} não é um fator de perdas (1,00 a 1,50)")
    if sorted(reg["pot"]["BTN"]) != POTENCIAS:
        raise ErroDeTarifa("a TAR de potência de BTN não tem as potências todas")
    return reg


def tar_do_simulador(ano: int) -> tuple[dict, dict, str]:
    """As TAR de um ano na forma dos parâmetros do simulador: (energia por nível e opção horária, potência por nível, fonte)."""
    reg = regulados(ano)
    b, alto = reg["tar"]["BTN"], reg["tar"]["BTN>"]
    tar = {n: dict(reg["tar"][n]) for n in ("MAT", "AT", "MT", "BTE")}
    tar["BTN"] = {"SIMPLES": dict.fromkeys(PERIODOS, b["simples"]), "BI": _p(b["fv"], b["fv"], b["v"], b["v"]),
                  "TRI": _p(b["ponta"], b["cheias"], b["vazio"], b["vazio"]),
                  "TRI>20.7": _p(alto["ponta"], alto["cheias"], alto["vazio"], alto["vazio"])}
    pot = {n: {"ponta": reg["pot"][n][0], "contratada": reg["pot"][n][1]} for n in ("MAT", "AT", "MT", "BTE")}
    pot["BTN"] = {_kva(k): v for k, v in reg["pot"]["BTN"].items()}
    return tar, pot, reg["fonte"]


def perdas(reg: dict, nivel: str, ciclo: str) -> dict:
    por = reg["perdas"]["BT" if nivel in ("BTN", "BTN>", "BTE") else nivel]
    return por.get(ciclo) or por["semanal"]


# ------------------------------------------------------------------ previsão mês a mês
def previsao(cot: dict, sazonal: pd.DataFrame, meses: list[dt.date], conciliar: bool = True) -> tuple[pd.DataFrame, list]:
    """O preço de cada mês. Sem conciliar, é a folha «Previsao»: a cotação do mês; senão a do trimestre × O; senão a do
    ano × K."""
    if conciliar:
        prev, avisos = PD.previsao_mensal(cot, sazonal, meses)
    else:
        K, O = dict(zip(sazonal["mes"], sazonal["k_ano"])), dict(zip(sazonal["mes"], sazonal["o_trimestre"]))
        linhas, avisos = [], []
        for d in meses:
            t = (d.year, (d.month - 1) // 3 + 1)
            if d in cot["mes"]:
                v, f = cot["mes"][d], "OMIP mês"
            elif t in cot["tri"]:
                v, f = cot["tri"][t] * O[d.month], f"OMIP Q{t[1]}/{d.year % 100:02d}"
            elif d.year in cot["ano"]:
                v, f = cot["ano"][d.year] * K[d.month], f"OMIP YR{d.year % 100:02d}"
            else:
                v, f = np.nan, "—"
            linhas.append({"mes": d, "preco": v, "fonte": f})
        prev = pd.DataFrame(linhas)
    falta = prev.loc[prev["preco"].isna(), "mes"]
    if len(falta):
        raise ErroDeTarifa("sem cotação OMIP do mês, do trimestre nem do ano para "
                           + ", ".join(f"{d:%m/%Y}" for d in falta))
    return prev, avisos


# ------------------------------------------------------------------ custo de cada período
def _tabelas(q: dict) -> dict:
    """As formas prontas a usar (matrizes de 96), para não as refazer em cada produto."""
    fm = PD._matriz_forma(q["forma"])
    perfis = {}
    for seg, nome in PERFIL.items():
        tipos = PD.perfil_de_tabela(q["forma_perfis"], "perfil", nome, "coef")
        partes = PD.partes_do_perfil(q["sazonal_perfis"], nome)
        if tipos is None or len(partes) != 12:
            raise ErroDeTarifa(f"falta o perfil {nome} da ERSE nos dados do pricing")
        perfis[seg] = (tipos, partes)
    return {"forma": fm, "perfis": perfis}


def _energia_e_custo(prev: pd.DataFrame, tab: dict, seg: str, ciclo: str, metodo: dict, novos_desde, feriados) -> tuple:
    """(energia, custo) de cada período nos meses da previsão. Sem o perfil, a energia é o número de quartos de hora."""
    nivel = "BTN" if seg == "BTN>" else seg
    e, c = dict.fromkeys(PERIODOS, 0.0), dict.fromkeys(PERIODOS, 0.0)
    tipos_p, partes = tab["perfis"][seg]
    novos = novos_desde if metodo["periodos_novos"] else None
    for d, preco in zip(prev["mes"], prev["preco"]):
        dias = [d + dt.timedelta(days=k) for k in range(calendar.monthrange(d.year, d.month)[1])]
        tipos = [PD.tipo_de_dia(x, feriados) for x in dias]
        m = np.array([tab["forma"][(d.month, t)] for t in tipos])
        m = m * (preco / m.mean())
        w = np.array([tipos_p[t] for t in tipos], dtype=float)
        if not metodo["hora_lisboa"]:
            m = np.roll(m, 4, axis=1)                     # o preço da hora de Espanha lido na hora de Lisboa do mesmo número
        if metodo["dias"]:
            per = np.array([PD.periodos_do_dia(x, nivel, ciclo, novos, feriados) for x in dias])
        else:                                              # a grelha de um dia útil em todos os dias, com o preço médio
            m = np.repeat(m.mean(axis=0, keepdims=True), len(dias), axis=0)
            meio = dt.date(d.year, d.month, 15)
            util = meio + dt.timedelta(days=(2 - meio.weekday()) % 7)
            per = np.repeat(np.array([PD.periodos_do_dia(util, nivel, ciclo, novos, ())]), len(dias), axis=0)
        # no livro os meses pesam por igual; pelo consumo, cada mês pesa a parte dele no ano
        w = w / w.sum() * partes[d.month] if metodo["perfil"] else np.full_like(m, 1.0 / len(dias))
        for p in PERIODOS:
            k = per == p
            e[p] += float(w[k].sum())
            c[p] += float((w * m)[k].sum())
    return e, c


def _junta(partes: list[tuple[dict, dict]], periodos) -> float:
    e = sum(x[0][p] for x in partes for p in periodos)
    if e <= 0:
        raise ErroDeTarifa(f"sem horas em {', '.join(periodos)}")
    return sum(x[1][p] for x in partes for p in periodos) / e


def _media(*v) -> float:
    return float(np.mean(v))


def custos(q: dict, prev: pd.DataFrame, metodo: dict, novos_periodos: dict, tab: dict | None = None) -> dict:
    """O custo do OMIE (€/MWh, sem margem) de cada linha da ficha, para os meses da previsão.
    -> {'nbtn': {(nível, ciclo): {P,C,VN,SV}}, 'btn': {'FLEX'|'MAX': {'BTN': {opção}, 'BTN>': {opção}}}, 'pesos': …}
    'pesos' é a parte da energia de cada período dentro de cada opção de BTN, para as perdas."""
    tab = tab or _tabelas(q)
    metodo = {**METODO, **metodo}
    feriados = set().union(*(PD.feriados_nacionais(a) for a in {d.year for d in prev["mes"]}))
    datas = {k: dt.date.fromisoformat(v) if isinstance(v, str) else v for k, v in novos_periodos.items()}
    nbtn = {}
    for nivel, ciclo in LINHAS_NBTN:
        e, c = _energia_e_custo(prev, tab, nivel, ciclo, metodo, datas[nivel], feriados)
        nbtn[(nivel, ciclo)] = {p: c[p] / e[p] for p in PERIODOS}
    grupos = {"simples": tuple(PERIODOS), "fv": ("P", "C"), "v": ("VN", "SV"), "ponta": ("P",), "cheias": ("C",),
              "vazio": ("VN", "SV")}
    btn, pesos = {}, {}
    for seg in ("BTN", "BTN>"):
        par = {ci: _energia_e_custo(prev, tab, seg, ci, metodo, datas["BTN"], feriados) for ci in ("diario", "semanal")}
        pesos[seg] = {op: {(ci, p): par[ci][0][p] for ci in par for p in ps} for op, ps in grupos.items()}
        if metodo["perfil"]:
            x = {op: _junta(list(par.values()), ps) for op, ps in grupos.items()}
            for fam in ("FLEX", "MAX"):
                btn.setdefault(fam, {})[seg] = x
            continue
        # as médias do livro, que não são as mesmas nas duas modalidades
        D, S = ({p: par[ci][1][p] / par[ci][0][p] for p in PERIODOS} for ci in ("diario", "semanal"))
        btn.setdefault("FLEX", {})[seg] = {
            "simples": _media(*S.values()), "fv": _media(S["P"], S["C"]), "v": _media(D["VN"], D["SV"]),
            "ponta": _media(D["P"], S["P"]), "cheias": S["C"], "vazio": _media(D["VN"], D["SV"])}
        btn.setdefault("MAX", {})[seg] = {
            "simples": _media(*S.values()), "fv": _media(D["P"], D["C"], S["P"], S["C"]),
            "v": _media(D["VN"], D["SV"], S["VN"], S["SV"]), "ponta": _media(D["P"], S["P"]),
            "cheias": _media(D["C"], S["C"]), "vazio": _media(D["VN"], D["SV"], S["VN"], S["SV"])}
    return {"nbtn": nbtn, "btn": btn, "pesos": pesos if metodo["perfil"] else None}


def custos_do_livro(folha: dict) -> dict:
    """Os custos a partir das médias por período já feitas (diario, semanal, opcional: {P,C,VN,SV}), como as lê a folha
    «Truque Potencia»: para refazer as contas do livro com os números dele."""
    D, S, O = folha["diario"], folha["semanal"], folha["opcional"]
    flex = {"simples": _media(*S.values()), "fv": _media(S["P"], S["C"]), "v": _media(D["VN"], D["SV"]),
            "ponta": _media(D["P"], S["P"]), "cheias": S["C"], "vazio": _media(D["VN"], D["SV"])}
    mx = {"simples": _media(*S.values()), "fv": _media(D["P"], D["C"], S["P"], S["C"]),
          "v": _media(D["VN"], D["SV"], S["VN"], S["SV"]), "ponta": _media(D["P"], S["P"]),
          "cheias": _media(D["C"], S["C"]), "vazio": _media(D["VN"], D["SV"], S["VN"], S["SV"])}
    return {"nbtn": {("MT", "semanal"): S, ("MT", "opcional"): O, ("BTE", "semanal"): S, ("BTE", "diario"): D},
            "btn": {"FLEX": {"BTN": flex, "BTN>": flex}, "MAX": {"BTN": mx, "BTN>": mx}}, "pesos": None}


# ------------------------------------------------------------------ potência
def potencia_recupera(kva: float, pot: dict) -> float:
    """O que a potência recupera por dia, sem TAR (colunas X a AC da folha «Truque Potencia»): uma parte fixa por ano, uma
    que cresce com o consumo médio da potência, os custos de pagamento e fatura e a tarifa amigo."""
    s = pot["consumos"]
    return (pot["fixo_ano"] / 365 + s[_kva(kva)] / s[_kva(1.15)] * pot["risco_ano"] / 365 + pot["pagamentos_dia"]
            + pot.get("amigo_dia", 0.0))


def recuperado_por_mwh(pot: dict) -> float:
    """O que essa parte variável vale em €/MWh: desconta-se no K da energia das FLEX."""
    return pot["risco_ano"] / pot["consumos"][_kva(1.15)]


def _kva(k: float) -> str:
    return f"{k:g}"


# ------------------------------------------------------------------ preços
def _perda_btn(reg: dict, seg: str, opcao: str, pesos: dict | None) -> float:
    D, S = perdas(reg, "BTN", "diario"), perdas(reg, "BTN", "semanal")
    if pesos is not None:
        w = pesos[seg][opcao]
        t = sum(w.values())
        return sum(v * (D if ci == "diario" else S)[p] for (ci, p), v in w.items()) / t
    if opcao == "simples":
        return _media(*D.values())
    ps = {"fv": ("P", "C"), "v": ("VN", "SV"), "ponta": ("P",), "cheias": ("C",), "vazio": ("VN", "SV")}[opcao]
    return _media(*[x[p] for x in (D, S) for p in ps])


def precos(produto: str, custo: dict, reg: dict, par: dict, prazo: int, k_btn: float, k_nbtn: float) -> dict:
    """Os preços de um produto, sem o K do agente. -> {'potencia': {kVA: €/dia}, 'btn': {kVA: {opção: €/kWh}},
    'nbtn': {(nível, ciclo): {P,C,VN,SV: €/kWh}}}. Uma opção que a potência não tem não aparece."""
    if produto not in PRODUTOS:
        raise ErroDeTarifa(f"produto desconhecido: {produto}")
    m = 1 + par["margem"][str(prazo)]
    fixos = par["custos_indiretos"] + par["fee"]
    pot, flex = par["potencia"], produto == "FLEX"
    out = {"potencia": {}, "btn": {}, "nbtn": {}}
    for kva in POTENCIAS:
        seg = "BTN" if kva <= LIMITE_BTN else "BTN>"
        rec = potencia_recupera(kva, pot)
        if flex:
            out["potencia"][kva] = reg["pot"]["BTN"][kva] + rec
        else:
            out["potencia"][kva] = max(rec, pot["minimo_max"]) if produto == "MAX" else rec
        ops = (["simples"] if kva in SO_SIMPLES else OPCOES_BTN) if seg == "BTN" else ["ponta", "cheias", "vazio"]
        c = custo["btn"]["FLEX" if flex else "MAX"][seg]
        linha = {}
        for op in ops:
            if flex:
                e = ((c[op] * m + par["cgs"]["BTN"]) * _perda_btn(reg, seg, op, custo["pesos"]) + fixos + k_btn
                     - recuperado_por_mwh(pot)) / 1000 + reg["tar"][seg][op]
            else:
                e = (c[op] * m + fixos + k_btn) / 1000
            linha[op] = e
        out["btn"][kva] = linha
    for nivel, ciclo in LINHAS_NBTN:
        c, per = custo["nbtn"][(nivel, ciclo)], perdas(reg, nivel, ciclo)
        out["nbtn"][(nivel, ciclo)] = {
            p: ((c[p] * m + par["cgs"]["NBTN"]) * per[p] + fixos + k_nbtn if flex else c[p] * m + fixos + k_nbtn) / 1000
            for p in PERIODOS}
    return out


def potencia_go(reg: dict, pot: dict) -> dict:
    """A potência da PowerGO I a IV: a comissão do ano ÷ 365 + o K + a TAR. -> {'I': {kVA: €/dia}, …}"""
    return {esc: {kva: com[_kva(kva)] / 365 + pot["go_k_dia"] + reg["pot"]["BTN"][kva] for kva in POTENCIAS}
            for esc, com in pot["go_comissao"].items()}


# ------------------------------------------------------------------ o lançamento inteiro
def mais_meses(d: dt.date, n: int) -> dt.date:
    a, m = divmod(d.year * 12 + d.month - 1 + n, 12)
    return dt.date(a, m + 1, 1)


def trimestre(d: dt.date) -> tuple[int, int]:
    return d.year, (d.month - 1) // 3 + 1


def trimestres_trust(lancamento: dt.date, n: int = 2) -> list[dt.date]:
    """Os trimestres em que as TRUST do lançamento começam: os seguintes ao do mês do lançamento."""
    a, t = trimestre(lancamento)
    primeiro = mais_meses(dt.date(a, 3 * t - 2, 1), 3)
    return [mais_meses(primeiro, 3 * k) for k in range(n)]


def nome_trimestre(d: dt.date) -> str:
    a, t = trimestre(d)
    return f"Q{t} {a}"


def cotacoes_de_json(c: dict) -> dict:
    """As cotações guardadas num modelo de trabalho (com as datas em texto), na forma do pricing_dados."""
    return {"data": dt.date.fromisoformat(c["data"]),
            "mes": {dt.date.fromisoformat(k): float(v) for k, v in c["mes"].items()},
            "tri": {(int(k[:4]), int(k[-1])): float(v) for k, v in c["tri"].items()},
            "ano": {int(k): float(v) for k, v in c["ano"].items()}}


def cotacoes_para_json(c: dict) -> dict:
    return {"data": c["data"].isoformat(), "mes": {k.isoformat(): v for k, v in sorted(c["mes"].items())},
            "tri": {f"{a}Q{t}": v for (a, t), v in sorted(c["tri"].items())},
            "ano": {str(k): v for k, v in sorted(c["ano"].items())}}


def pressupostos_de_partida(base: dict, cot: dict, lancamento: dt.date) -> dict:
    """Os pressupostos de um mês novo: os guardados nos parâmetros (margens, K, CGS…), as cotações de hoje, o ano regulado
    do início e o método por omissão."""
    inicio = mais_meses(lancamento, 1)
    p = copy.deepcopy(base)
    p.update({"lancamento": lancamento.isoformat(), "inicio": inicio.isoformat(), "cotacoes": cotacoes_para_json(cot),
              "metodo": dict(METODO), "ano_regulado": inicio.year,
              "trust": [d.isoformat() for d in trimestres_trust(lancamento)]})
    return p


class Calculo:
    """Os custos e os preços de um conjunto de pressupostos; cada prazo e início só se calcula uma vez."""

    def __init__(self, q: dict, par: dict, guardados=None):
        self.q, self.par, self.guardados = q, par, guardados
        self.cot = cotacoes_de_json(par["cotacoes"])
        self.metodo = {**METODO, **par.get("metodo", {})}
        self.reg = regulado_de_json(par["regulado"]) if par.get("regulado") else regulados(int(par["ano_regulado"]))
        self.tab = _tabelas(q)
        self.avisos: list[str] = []
        self._c: dict = {}

    def inicio(self, produto: str, trimestre_trust: str | None = None) -> dt.date:
        return dt.date.fromisoformat(trimestre_trust if produto == "TRUST" and trimestre_trust else self.par["inicio"])

    def custo(self, inicio: dt.date, prazo: int) -> dict:
        ch = (inicio, prazo)
        if ch not in self._c and self.guardados is not None:         # o ecrã guarda os custos entre cliques
            self._c[ch] = self.guardados(inicio, prazo)
            self.avisos += [a for a in self._c[ch]["avisos"] if a not in self.avisos]
        if ch not in self._c:
            prev, av = previsao(self.cot, self.q["sazonal"], PD.meses_do_contrato(inicio, prazo), self.metodo["conciliar"])
            for a in av:
                if a not in self.avisos:
                    self.avisos.append(a)
            self._c[ch] = {"prev": prev, "avisos": av, **custos(self.q, prev, self.metodo, self.par["novos_periodos"], self.tab)}
        return self._c[ch]

    def k(self, produto: str, prazo: int, proprio: str | None = None) -> tuple[float, float]:
        """O K interno (BTN; BTE e MT), em €/MWh. Um tarifário novo pode ter o dele (`k_proprio`)."""
        k = self.par.get("k_proprio", {}).get(proprio) if proprio else self.par["k_interno"][produto]
        k = (k or {}).get(str(prazo)) or (k or {}).get("omissao")
        if k is None:
            raise ErroDeTarifa(f"falta o K interno de {proprio or PRODUTOS[produto]} a {prazo} meses")
        return float(k[0]), float(k[1])

    def precos(self, produto: str, prazo: int, inicio: dt.date | None = None, proprio: str | None = None) -> dict:
        kb, kn = self.k(produto, prazo, proprio)
        return precos(produto, self.custo(inicio or self.inicio(produto), prazo), self.reg, self.par, prazo, kb, kn)

    def da_chave(self, chave: tuple) -> dict:
        """Os preços de um bloco da ficha: (produto, prazo, ordem do trimestre das TRUST | None, nome próprio | None)."""
        produto, prazo, tri, proprio = chave
        return self.precos(produto, prazo, None if tri is None else dt.date.fromisoformat(self.par["trust"][tri]), proprio)

    def potencia_go(self) -> dict:
        return potencia_go(self.reg, self.par["potencia"])


def passos(q: dict, par: dict, prazo: int, produto: str = "MAX", linha: tuple = ("MT", "semanal")) -> pd.DataFrame:
    """Do livro ao método por omissão, uma escolha de cada vez: o preço (€/MWh, sem K) de cada período numa linha da ficha
    e a média pesada pelas horas dos períodos de hoje."""
    linhas, met = [], dict(METODO_LIVRO)
    for nome in [None, *METODO]:
        if nome:
            met = {**met, nome: True}
        calc = Calculo(q, {**par, "metodo": met})
        c = calc.custo(calc.inicio(produto), prazo)["nbtn"][linha]
        linhas.append({"passo": NOME_METODO[nome] if nome else "Como no livro, com todos os meses do prazo", **c})
    return pd.DataFrame(linhas)


def tabela_do_preco(p: dict, k_agente: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Os preços em duas tabelas (BTN por potência; BTE e MT por ciclo), já com o K do agente (€/MWh) na energia."""
    k = k_agente / 1000
    btn = pd.DataFrame([{"kVA": kva, "€/dia": p["potencia"][kva], **{op: (p["btn"][kva][op] + k) if op in p["btn"][kva]
                                                                     else np.nan for op in OPCOES_BTN}} for kva in POTENCIAS])
    nb = pd.DataFrame([{"linha": NOME_LINHA[ln], **{pp: p["nbtn"][ln][pp] + k for pp in PERIODOS}} for ln in LINHAS_NBTN])
    return btn, nb


def k_implicito(produto: str, custo: dict, reg: dict, par: dict, prazo: int, atual: dict) -> dict:
    """O K interno que uns preços já publicados deixam aos custos de agora: a diferença média (€/MWh) para os preços com K
    zero. atual: {'btn': {kVA: {opção}}, 'nbtn': {…}} (€/kWh, sem K do agente). -> {'BTN': …, 'NBTN': …}"""
    zero = precos(produto, custo, reg, par, prazo, 0.0, 0.0)
    b = [1000 * (atual["btn"][kva][op] - v) for kva, l in zero["btn"].items() for op, v in l.items()
         if op in atual["btn"].get(kva, {})]
    n = [1000 * (atual["nbtn"][ln][p] - v) for ln, l in zero["nbtn"].items() for p, v in l.items()
         if p in atual["nbtn"].get(ln, {})]
    return {"BTN": float(np.mean(b)) if b else np.nan, "NBTN": float(np.mean(n)) if n else np.nan}
