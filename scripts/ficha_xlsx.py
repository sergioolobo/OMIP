"""A Ficha de Produtos em Excel: ler a do mês passado e escrever a do lançamento novo, com os cartões que ficam no catálogo.

A ficha é um livro só com valores e umas fórmulas simples: a folha AUX tem os preços de cada produto e prazo (blocos
«POWERMAX e POWERMAX MISTO - 12M», «TRUST - 12M 2027 Q1»…) e as outras folhas mostram-nos em cartões, com o K do agente
somado e as três modalidades de pagamento. Aqui:

  ler       a ficha -> o catálogo dela (folhas, cartões, produto, prazo, K…) e os preços publicados, lidos pelos rótulos;
  escrever  a ficha + um catálogo + os preços -> a ficha nova. Tarifários que saem do catálogo saem do ficheiro (a folha,
            os cartões, os blocos da AUX, as imagens); os que entram são a cópia de um cartão ou de uma folha com outro
            prazo, outro início ou outro nome;
  conferir  relê o ficheiro escrito e refaz-o a partir dos preços: tem de dar o mesmo, célula a célula.

Mexe-se no XML do próprio ficheiro (só com a biblioteca padrão) em vez de o abrir e gravar com o openpyxl, que deitava fora
as caixas de verificação do formulário. As fórmulas ficam fórmulas, com o valor que o Excel lhes daria.

Os blocos e os cartões encontram-se pelos rótulos, nunca por posições. O que não se reconhecer faz parar."""
from __future__ import annotations

import copy
import datetime as dt
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from xml.sax.saxutils import escape, unescape

POTENCIAS = [1.15, 2.3, 3.45, 4.6, 5.75, 6.9, 10.35, 13.8, 17.25, 20.7, 27.6, 34.5, 41.4]
OPCOES = ["simples", "fv", "v", "ponta", "cheias", "vazio"]                  # as colunas da AUX a seguir ao €/dia
LINHAS_NBTN = [("MT", "semanal"), ("MT", "opcional"), ("BTE", "semanal"), ("BTE", "diario")]
PERIODOS = ["P", "C", "VN", "SV"]
FATORES = {"DD+FE": 1.0, "DDouFE": 0.775 / 0.75, "MB+FP": 0.8 / 0.75}
PASSO = 17                                                                    # colunas de um cartão ao seguinte


class ErroDaFicha(Exception):
    """A ficha não é como se espera, ou o que se pediu não se pode escrever sem inventar."""


# ------------------------------------------------------------------------------ referências
def letra(c: int) -> str:
    s = ""
    while c:
        c, r = divmod(c - 1, 26)
        s = chr(65 + r) + s
    return s


def coluna(s: str) -> int:
    n = 0
    for x in s:
        n = n * 26 + ord(x) - 64
    return n


def _rc(ref: str) -> tuple[int, int]:
    m = re.match(r"^\$?([A-Z]{1,3})\$?(\d+)$", ref)
    if not m:
        raise ErroDaFicha(f"referência que não se lê: {ref}")
    return int(m[2]), coluna(m[1])


def _ref(r: int, c: int) -> str:
    return f"{letra(c)}{r}"


_REF = re.compile(r"(?<![\w$.!'])(?:('(?:[^']|'')+'|[^\W\d][\w.]*)!)?(\$?)([A-Z]{1,3})(\$?)(\d{1,7})(?![\w(!])")


def _nome_folha(s: str | None) -> str | None:
    return None if s is None else (s[1:-1].replace("''", "'") if s.startswith("'") else s)


def _escreve_ref(folha: str | None, abs_c: str, c: int, abs_r: str, r: int) -> str:
    f = ""
    if folha is not None:
        f = (folha if re.fullmatch(r"[^\W\d][\w.]*", folha) else "'" + folha.replace("'", "''") + "'") + "!"
    return f"{f}{abs_c}{letra(c)}{abs_r}{r}"


def _troca_refs(formula: str, func) -> str:
    """func(folha|None, abs_c, c, abs_r, r) -> (folha, c, r) | texto a pôr no lugar."""
    def sub(m):
        x = func(_nome_folha(m[1]), m[2], coluna(m[3]), m[4], int(m[5]))
        return x if isinstance(x, str) else _escreve_ref(x[0], m[2], x[1], m[4], x[2])
    return _REF.sub(sub, formula)


# ------------------------------------------------------------------------------ células e folhas
class Cel:
    __slots__ = ("s", "t", "f", "v", "outros")

    def __init__(self, s=None, t=None, f=None, v=None, outros=""):
        self.s, self.t, self.f, self.v, self.outros = s, t, f, v, outros

    def copia(self) -> "Cel":
        return Cel(self.s, self.t, self.f, self.v, self.outros)

    @property
    def vazia(self) -> bool:
        return self.f is None and self.v is None and not self.outros


_ATR = re.compile(r'([\w:]+)="([^"]*)"')
_LINHA = re.compile(r"<row\b([^>]*?)(?:/>|>(.*?)</row>)", re.S)
_CELULA = re.compile(r"<c\b([^>]*?)(?:/>|>(.*?)</c>)", re.S)
_FORMULA = re.compile(r"<f\b([^>]*?)(?:/>|>(.*?)</f>)", re.S)


def _espacos(v: str) -> str:
    return ' xml:space="preserve"' if v != v.strip() or "\n" in v else ""


class Folha:
    """Uma folha: as células num dicionário e o resto do XML como estava."""

    def __init__(self, nome: str, xml: str):
        self.nome = nome
        i, j = xml.index("<sheetData"), xml.rindex("</sheetData>")
        self.antes, corpo, self.depois = xml[:i], xml[xml.index(">", i) + 1:j], xml[j + len("</sheetData>"):]
        self.linhas: dict[int, str] = {}
        self.cel: dict[tuple[int, int], Cel] = {}
        partilhadas: dict[str, tuple[int, int, str]] = {}
        por_expandir = []
        for m in _LINHA.finditer(corpo):
            at = dict(_ATR.findall(m[1]))
            r = int(at["r"])
            self.linhas[r] = "".join(f' {k}="{v}"' for k, v in at.items() if k not in ("r", "spans"))
            for n in _CELULA.finditer(m[2] or ""):
                a = dict(_ATR.findall(n[1]))
                cr, c = _rc(a["r"])
                if cr != r:
                    raise ErroDaFicha(f"{nome}: a célula {a['r']} está na linha {r}")
                dentro = n[2] or ""
                x = Cel(a.get("s"), a.get("t"), outros="".join(f' {k}="{v}"' for k, v in a.items() if k not in "rst"))
                f = _FORMULA.search(dentro)
                if f:
                    fa = dict(_ATR.findall(f[1]))
                    if fa.get("t") not in (None, "normal", "shared"):
                        raise ErroDaFicha(f"{nome}!{a['r']}: fórmula do tipo «{fa['t']}», que não se sabe copiar")
                    if fa.get("t") == "shared":
                        if f[2]:
                            partilhadas[fa["si"]] = (r, c, f[2])
                        por_expandir.append((r, c, fa["si"]))
                    x.f = f[2] or ""
                    dentro = dentro[:f.start()] + dentro[f.end():]
                v = re.search(r"<v(?:\s[^>]*)?>(.*?)</v>|<v/>", dentro, re.S)
                if v:
                    x.v = v[1] or ""
                if re.sub(r"<v(?:\s[^>]*)?>.*?</v>|<v/>", "", dentro, flags=re.S).strip():
                    raise ErroDaFicha(f"{nome}!{a['r']}: a célula tem conteúdo que não se sabe copiar")
                self.cel[(r, c)] = x
        for r, c, si in por_expandir:
            mr, mc, texto = partilhadas[si]
            self.cel[(r, c)].f = _troca_refs(texto, lambda fo, ac, cc, ar, rr: (
                fo, cc if ac else cc + c - mc, rr if ar else rr + r - mr))
        self.merges = [tuple(map(_rc, (x + ":" + x if ":" not in x else x).split(":")))
                       for x in re.findall(r'<mergeCell ref="([^"]+)"', self.depois)]
        self.depois = re.sub(r"<mergeCells.*?</mergeCells>", "\x00M", self.depois, flags=re.S)
        self.validacoes = []
        dv = re.search(r"<dataValidations[^>]*>(.*?)</dataValidations>", self.depois, re.S)
        if dv:
            for m in re.finditer(r"<dataValidation\b([^>]*?)(?:/>|>(.*?)</dataValidation>)", dv[1], re.S):
                at = dict(_ATR.findall(m[1]))
                alc = [tuple(map(_rc, (x + ":" + x if ":" not in x else x).split(":"))) for x in at.pop("sqref").split()]
                at.pop("xr:uid", None)
                self.validacoes.append((at, m[2] or "", alc))
            self.depois = self.depois.replace(dv[0], "\x00V")
        if "<conditionalFormatting" in self.depois or "<hyperlinks" in self.depois or "<extLst" in self.depois:
            raise ErroDaFicha(f"{nome}: a folha tem formatação condicional, ligações ou extensões, que não se sabem copiar")
        cols = re.search(r"<cols>(.*?)</cols>", self.antes, re.S)
        self.cols: dict[int, dict] = {}
        if cols:
            for m in re.finditer(r"<col\b([^>]*?)/>", cols[1]):
                at = dict(_ATR.findall(m[1]))
                a, b = int(at.pop("min")), int(at.pop("max"))
                for c in range(a, min(b, 400) + 1):
                    self.cols[c] = at
            self.antes = self.antes.replace(cols[0], "\x00C")
        self.ancoras: list[str] = []
        self.desenho: tuple[str, str] | None = None            # o princípio e o fim do XML do desenho
        self.desenho_rels = ""

    def copia(self, nome: str | None = None) -> "Folha":
        f = copy.copy(self)
        f.nome = nome or self.nome
        f.linhas, f.merges, f.cols, f.ancoras = dict(self.linhas), list(self.merges), dict(self.cols), list(self.ancoras)
        f.cel = {k: v.copia() for k, v in self.cel.items()}
        f.validacoes = [(dict(a), d, list(q)) for a, d, q in self.validacoes]
        return f

    def xml(self) -> str:
        por_linha: dict[int, list] = {}
        for (r, c), x in self.cel.items():
            por_linha.setdefault(r, []).append((c, x))
        out = []
        for r in sorted(set(self.linhas) | set(por_linha)):
            cs = []
            for c, x in sorted(por_linha.get(r, ()), key=lambda k: k[0]):
                a = f'<c r="{_ref(r, c)}"' + (f' s="{x.s}"' if x.s is not None else "") + (
                    f' t="{x.t}"' if x.t is not None and not (x.f is None and x.v is None) else "") + x.outros
                dentro = (f"<f>{x.f}</f>" if x.f is not None else "") + (
                    f"<v{_espacos(x.v)}>{x.v}</v>" if x.v is not None else "")
                cs.append(f"{a}>{dentro}</c>" if dentro else a + "/>")
            out.append(f'<row r="{r}"{self.linhas.get(r, "")}>{"".join(cs)}</row>' if cs else
                       f'<row r="{r}"{self.linhas.get(r, "")}/>')
        antes, depois = self.antes, self.depois
        if self.cel:
            rs, cc = [k[0] for k in self.cel], [k[1] for k in self.cel]
            antes = re.sub(r'<dimension ref="[^"]*"/>',
                           f'<dimension ref="{_ref(min(rs), min(cc))}:{_ref(max(rs), max(cc))}"/>', antes)
        grupos = []
        for c in sorted(self.cols):
            if grupos and grupos[-1][1] == c - 1 and grupos[-1][2] == self.cols[c]:
                grupos[-1][1] = c
            else:
                grupos.append([c, c, self.cols[c]])
        antes = antes.replace("\x00C", "<cols>" + "".join(
            f'<col min="{a}" max="{b}"' + "".join(f' {k}="{v}"' for k, v in at.items()) + "/>" for a, b, at in grupos)
            + "</cols>" if grupos else "")
        alc = lambda q: _ref(*q[0]) if q[0] == q[1] else f"{_ref(*q[0])}:{_ref(*q[1])}"
        depois = depois.replace("\x00M", f'<mergeCells count="{len(self.merges)}">' + "".join(
            f'<mergeCell ref="{alc(q)}"/>' for q in self.merges) + "</mergeCells>" if self.merges else "")
        vs = [(a, d, q) for a, d, q in self.validacoes if q]
        depois = depois.replace("\x00V", f'<dataValidations count="{len(vs)}">' + "".join(
            "<dataValidation" + "".join(f' {k}="{v}"' for k, v in a.items()) + f' sqref="{" ".join(map(alc, q))}"' + (
                f">{d}</dataValidation>" if d else "/>") for a, d, q in vs) + "</dataValidations>" if vs else "")
        return antes + "<sheetData>" + "".join(out) + "</sheetData>" + depois


# ------------------------------------------------------------------------------ o livro
def _limpa(xml: str) -> str:
    return unescape(xml, {"&quot;": '"', "&apos;": "'"})


class Livro:
    def __init__(self, dados: bytes):
        try:
            with zipfile.ZipFile(io.BytesIO(dados)) as z:
                self.partes = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
            wb = self._p("xl/workbook.xml")
            rels = self._p("xl/_rels/workbook.xml.rels")
        except (zipfile.BadZipFile, KeyError) as e:
            raise ErroDaFicha("não é um ficheiro do Excel (.xlsx)") from e
        alvo = {}
        for m in re.finditer(r"<Relationship\b([^>]*)/>", rels):
            a = dict(_ATR.findall(m[1]))
            alvo[a["Id"]] = a["Target"].lstrip("/") if a["Target"].startswith("/") else "xl/" + a["Target"]
        if "xl/sharedStrings.xml" not in self.partes:         # quem não é o Excel pode escrever os textos dentro das células
            raise ErroDaFicha("o ficheiro não está como o Excel o grava: abre-o no Excel, grava-o e tenta outra vez")
        self.textos = re.findall(r"<si>.*?</si>|<si/>", self._p("xl/sharedStrings.xml"), re.S)
        self._claros: dict[int, str] = {}
        self.folhas: list[Folha] = []
        for m in re.finditer(r"<sheet\b([^>]*)/>", wb):
            a = dict(_ATR.findall(m[1]))
            parte = alvo[a["r:id"]]
            f = Folha(_limpa(a["name"]), self._p(parte))
            rel = parte.replace("worksheets/", "worksheets/_rels/") + ".rels"
            if rel in self.partes:
                rs = [dict(_ATR.findall(x)) for x in re.findall(r"<Relationship\b([^>]*)/>", self._p(rel))]
                for x in rs:
                    if not x["Type"].endswith("/drawing"):
                        if x["Type"].endswith("/printerSettings"):
                            f.depois = re.sub(r"<pageSetup[^>]*/>", "", f.depois)
                            continue
                        raise ErroDaFicha(f"{f.nome}: a folha tem uma ligação que não se sabe copiar ({x['Type']})")
                    d = "xl/" + x["Target"].replace("../", "")
                    xd = self._p(d)
                    f.ancoras = [y[0] for y in re.finditer(r"<xdr:(one|two)CellAnchor\b.*?</xdr:\1CellAnchor>", xd, re.S)]
                    if not f.ancoras:
                        raise ErroDaFicha(f"{f.nome}: o desenho não tem imagens que se saibam copiar")
                    f.desenho = (xd[:xd.index(f.ancoras[0])], xd[xd.rindex(f.ancoras[-1]) + len(f.ancoras[-1]):])
                    f.desenho_rels = self._p(d.replace("drawings/", "drawings/_rels/") + ".rels")
            self.folhas.append(f)

    def _p(self, nome: str) -> str:
        return self.partes[nome].decode("utf-8")

    def folha(self, nome: str) -> Folha:
        for f in self.folhas:
            if f.nome == nome:
                return f
        raise ErroDaFicha(f"a ficha não tem a folha «{nome}»")

    # -------- textos
    def texto_de(self, i: int) -> str:
        if i not in self._claros:
            self._claros[i] = _limpa("".join(re.findall(r"<t(?:\s[^>]*)?>(.*?)</t>", self.textos[i], re.S)))
        return self._claros[i]

    def valor(self, x: Cel | None):
        """O que lá está: número, texto, True/False ou None. De uma fórmula, o valor guardado."""
        if x is None or x.v is None:
            return None
        if x.t == "s":
            return self.texto_de(int(x.v))
        if x.t in ("str", "e"):
            return _limpa(x.v)
        if x.t == "b":
            return x.v == "1"
        return float(x.v) if x.v != "" else None

    def por_texto(self, x: Cel, texto: str) -> None:
        si = f'<si><t xml:space="preserve">{escape(texto)}</t></si>'
        self.textos.append(si)
        x.t, x.f, x.v = "s", None, str(len(self.textos) - 1)

    def muda_texto(self, x: Cel, func) -> bool:
        """func(texto) -> texto, mantendo a letra de cada pedaço quando a mudança cabe num deles."""
        if x.t != "s" or x.v is None:
            return False
        i = int(x.v)
        antes = self.texto_de(i)
        novo = func(antes)
        if novo == antes:
            return False
        si = re.sub(r"<t((?:\s[^>]*)?)>(.*?)</t>",
                    lambda m: f'<t xml:space="preserve">{escape(func(_limpa(m[2])))}</t>', self.textos[i], flags=re.S)
        if _limpa("".join(re.findall(r"<t(?:\s[^>]*)?>(.*?)</t>", si, re.S))) != novo:
            self.por_texto(x, novo)
        else:
            self.textos.append(si)
            x.v = str(len(self.textos) - 1)
        return True

    # -------- contas
    def recalcular(self, gravar: bool = True) -> list[str]:
        """Refaz o valor de todas as fórmulas, como o Excel. Sem gravar, devolve as que não batem com o que lá está."""
        folhas = {f.nome: f for f in self.folhas}
        memo: dict = {}

        def de(folha: str, r: int, c: int, pilha: tuple):
            ch = (folha, r, c)
            if ch in memo:
                return memo[ch]
            if ch in pilha:
                raise ErroDaFicha(f"fórmulas em círculo em {folha}!{_ref(r, c)}")
            if folha not in folhas:
                raise ErroDaFicha(f"{pilha[-1][0]}!{_ref(*pilha[-1][1:])} aponta para a folha «{folha}», que não existe")
            x = folhas[folha].cel.get((r, c))
            if x is None or x.f is None:
                v = self.valor(x)
            else:
                v = _avaliar(_limpa(x.f), lambda fo, rr, cc: de(fo or folha, rr, cc, pilha + (ch,)),
                             f"{folha}!{_ref(r, c)}")
                v = 0.0 if v is None else v
            memo[ch] = v
            return v

        diferentes = []
        for f in self.folhas:
            for (r, c), x in f.cel.items():
                if x.f is None:
                    continue
                v = de(f.nome, r, c, ())
                if gravar:
                    if isinstance(v, str):
                        x.t, x.v = "str", escape(v)
                    else:
                        x.t, x.v = None, repr(float(v))
                else:
                    a = self.valor(x)
                    if (isinstance(v, str) or isinstance(a, str)) and a != v or (
                            not isinstance(v, str) and (a is None or abs(a - v) > 1e-9)):
                        diferentes.append(f"{f.nome}!{_ref(r, c)}: está {a!r} e dá {v!r}")
        return diferentes

    # -------- gravar
    def bytes(self, ativa: str | None = None) -> bytes:
        usados: dict[int, int] = {}
        ordem: list[int] = []
        iguais: dict[str, int] = {}
        total = 0
        for f in self.folhas:
            for k in sorted(f.cel):
                x = f.cel[k]
                if x.t == "s" and x.v is not None:
                    total += 1
                    i = int(x.v)
                    if i not in usados:
                        si = self.textos[i]
                        if si not in iguais:
                            iguais[si] = len(ordem)
                            ordem.append(i)
                        usados[i] = iguais[si]
        partes = {n: d for n, d in self.partes.items() if not re.match(
            r"xl/(worksheets/|drawings/|calcChain\.xml|printerSettings/)", n)}
        partes["xl/sharedStrings.xml"] = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<sst xmlns="http://schemas.openxmlformats.org/'
            f'spreadsheetml/2006/main" count="{total}" uniqueCount="{len(ordem)}">'
            + "".join(self.textos[i] for i in ordem) + "</sst>").encode("utf-8")
        ativa = next((i for i, f in enumerate(self.folhas) if f.nome == ativa), min(1, len(self.folhas) - 1))
        nd = 0
        tipos = []
        for n, f in enumerate(self.folhas, 1):
            g = f.copia()
            for x in g.cel.values():
                if x.t == "s" and x.v is not None:
                    x.v = str(usados[int(x.v)])
            g.antes = re.sub(r' tabSelected="1"', "", g.antes)
            g.antes = re.sub(r' xr:uid="[^"]*"', "", g.antes)
            if n - 1 == ativa:
                g.antes = re.sub(r"<sheetView\b", '<sheetView tabSelected="1"', g.antes, count=1)
            # abre no princípio da folha, e não onde ela ficou da última vez (as colunas podem já não existir)
            g.antes = re.sub(r' topLeftCell="[^"]*"', "", g.antes)
            g.antes = re.sub(r"<selection\b[^>]*/>", "", g.antes)
            g.antes = re.sub(r"<sheetView\b([^>]*[^/])></sheetView>", r"<sheetView\1/>", g.antes)
            if not g.ancoras:
                g.depois = re.sub(r"<drawing\b[^>]*/>", "", g.depois)
            else:
                nd += 1
                rid = re.search(r'<drawing\b[^>]*r:id="([^"]+)"', g.depois)[1]
                partes[f"xl/worksheets/_rels/sheet{n}.xml.rels"] = (
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.'
                    f'openxmlformats.org/package/2006/relationships"><Relationship Id="{rid}" Type="http://schemas.'
                    'openxmlformats.org/officeDocument/2006/relationships/drawing" '
                    f'Target="../drawings/drawing{nd}.xml"/></Relationships>').encode("utf-8")
                partes[f"xl/drawings/drawing{nd}.xml"] = (g.desenho[0] + "".join(g.ancoras) + g.desenho[1]).encode("utf-8")
                partes[f"xl/drawings/_rels/drawing{nd}.xml.rels"] = g.desenho_rels.encode("utf-8")
                tipos.append((f"/xl/drawings/drawing{nd}.xml", "application/vnd.openxmlformats-officedocument.drawing+xml"))
            partes[f"xl/worksheets/sheet{n}.xml"] = g.xml().encode("utf-8")
            tipos.append((f"/xl/worksheets/sheet{n}.xml",
                          "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"))
        ct = self._p("[Content_Types].xml")
        ct = re.sub(r'<Override PartName="/xl/(?:worksheets/|drawings/|calcChain)[^>]*/>', "", ct)
        partes["[Content_Types].xml"] = ct.replace("</Types>", "".join(
            f'<Override PartName="{p}" ContentType="{t}"/>' for p, t in tipos) + "</Types>").encode("utf-8")
        rels = self._p("xl/_rels/workbook.xml.rels")
        rels = re.sub(r'<Relationship\b[^>]*/(?:worksheet|calcChain)"[^>]*/>', "", rels)
        partes["xl/_rels/workbook.xml.rels"] = rels.replace("</Relationships>", "".join(
            f'<Relationship Id="rIdF{n}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{n}.xml"/>' for n in range(1, len(self.folhas) + 1)) + "</Relationships>").encode("utf-8")
        wb = self._p("xl/workbook.xml")
        if "<definedNames" in wb:
            raise ErroDaFicha("a ficha tem nomes definidos, que podiam ficar a apontar para folhas que saem")
        wb = re.sub(r"<sheets>.*?</sheets>", lambda _: "<sheets>" + "".join(
            f'<sheet name="{escape(f.nome, {chr(34): "&quot;"})}" sheetId="{n}" r:id="rIdF{n}"/>'
            for n, f in enumerate(self.folhas, 1)) + "</sheets>", wb, flags=re.S)
        wb = re.sub(r'activeTab="\d+"', f'activeTab="{ativa}"', wb)
        wb = re.sub(r"<mc:AlternateContent.*?</mc:AlternateContent>", "", wb, flags=re.S)      # o caminho de quem a gravou
        partes["xl/workbook.xml"] = wb.encode("utf-8")
        if "docProps/app.xml" in partes:
            app = self._p("docProps/app.xml")
            app = re.sub(r"(<vt:lpstr>[^<]*</vt:lpstr></vt:variant><vt:variant><vt:i4>)\d+", rf"\g<1>{len(self.folhas)}", app)
            app = re.sub(r"<TitlesOfParts>.*?</TitlesOfParts>", lambda _: (
                f'<TitlesOfParts><vt:vector size="{len(self.folhas)}" baseType="lpstr">'
                + "".join(f"<vt:lpstr>{escape(f.nome)}</vt:lpstr>" for f in self.folhas) + "</vt:vector></TitlesOfParts>"),
                app, flags=re.S)
            partes["docProps/app.xml"] = app.encode("utf-8")
        saida = io.BytesIO()
        with zipfile.ZipFile(saida, "w", zipfile.ZIP_DEFLATED) as z:
            for nome in sorted(partes, key=lambda n: (n != "[Content_Types].xml", not n.startswith("_rels"), n)):
                z.writestr(zipfile.ZipInfo(nome, (2026, 1, 1, 0, 0, 0)), partes[nome], zipfile.ZIP_DEFLATED)
        return saida.getvalue()


_SIMBOLO = re.compile(r"\s*(?:(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![\w!$])|([-+*/()]))")


def _avaliar(formula: str, de, onde: str):
    """Só o que a ficha usa: referências, números, + - * / e parênteses. Outra coisa faz parar."""
    pos, n = 0, len(formula)
    itens = []
    while pos < n:
        m = _REF.match(formula, pos + len(formula[pos:]) - len(formula[pos:].lstrip()))
        if m:
            itens.append(("ref", (_nome_folha(m[1]), int(m[5]), coluna(m[3]))))
        else:
            m = _SIMBOLO.match(formula, pos)
            if not m:
                raise ErroDaFicha(f"{onde}: a fórmula «={formula}» não se sabe calcular")
            itens.append(("num", float(m[1])) if m[1] else ("op", m[2]))
        pos = m.end()
    i = 0

    def num(v):
        if v is None:
            return 0.0
        if isinstance(v, (int, float)):
            return float(v)
        raise ErroDaFicha(f"{onde}: a fórmula «={formula}» faz contas com o texto «{v}»")

    def fator():
        nonlocal i
        if i >= len(itens):
            raise ErroDaFicha(f"{onde}: a fórmula «={formula}» acaba a meio")
        t, x = itens[i]
        i += 1
        if t == "ref":
            return de(*x)
        if t == "num":
            return x
        if x == "+":
            return fator()
        if x == "-":
            return -num(fator())
        if x == "(":
            v = soma()
            if i >= len(itens) or itens[i] != ("op", ")"):
                raise ErroDaFicha(f"{onde}: falta um parêntese em «={formula}»")
            i += 1
            return v
        raise ErroDaFicha(f"{onde}: a fórmula «={formula}» não se sabe calcular")

    def termo():
        nonlocal i
        v = fator()
        while i < len(itens) and itens[i] in (("op", "*"), ("op", "/")):
            op = itens[i][1]
            i += 1
            b = num(fator())
            if op == "/" and b == 0:
                raise ErroDaFicha(f"{onde}: divisão por zero em «={formula}»")
            v = num(v) * b if op == "*" else num(v) / b
        return v

    def soma():
        nonlocal i
        v = termo()
        while i < len(itens) and itens[i] in (("op", "+"), ("op", "-")):
            op = itens[i][1]
            i += 1
            b = num(termo())
            v = num(v) + b if op == "+" else num(v) - b
        return v

    v = soma()
    if i != len(itens):
        raise ErroDaFicha(f"{onde}: a fórmula «={formula}» não se sabe calcular")
    return v


# ------------------------------------------------------------------------------ os blocos da AUX
def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def _titulo_bloco(t: str) -> tuple[str, int, tuple[int, int] | None, str | None] | None:
    """«TRUST - 12M 2027 Q1» -> ('TRUST', 12, (2027, 1), None). Um tarifário com K próprio tem o nome dele e o método
    entre parênteses: «PowerNOVO (MAX) - 12M» -> ('MAX', 12, None, 'PowerNOVO')."""
    u = _norm(t)
    m = re.search(r"-\s*(\d+)\s*M\b(?:\s*(\d{4})\s*Q([1-4]))?\s*$", u, re.I)
    if not m:
        return None
    p = re.match(r"(.+?)\s*\((FLEX|MAX|TRUST)\)\s*-", u)
    w = u.upper()
    base = p[2] if p else "FLEX" if "POWERFLEX" in w else "MAX" if "POWERMAX" in w else "TRUST" if "TRUST" in w else None
    return None if base is None else (base, int(m[1]), (int(m[2]), int(m[3])) if m[2] else None, p[1] if p else None)


def ler_blocos(liv: Livro) -> dict:
    """{(produto, prazo, trimestre|None, nome próprio|None): {'btn': (l, c), 'nb': (l, c), 'btn_t': …, 'nb_t': …}}: a 1.ª célula de preços
    (o €/dia dos 1,15 kVA; a ponta da MT semanal) e a do título de cada metade."""
    f = liv.folha("AUX")
    out: dict = {}
    for (r, c), x in sorted(f.cel.items()):
        if _norm(liv.valor(x)).upper() != "TARIFA":
            continue
        t = liv.valor(f.cel.get((r, c + 1)))
        ch = _titulo_bloco(t) if isinstance(t, str) else None
        if ch is None:
            continue
        v = lambda dr, dc: _norm(liv.valor(f.cel.get((r + dr, c + dc))) or "")
        if v(3, 0).startswith("Potência Contratada"):
            kv = [liv.valor(f.cel.get((r + 4 + i, c))) for i in range(13)]
            if [round(k, 2) if isinstance(k, float) else k for k in kv] != POTENCIAS or not (
                    v(3, 1).startswith("Potência") and v(3, 2).startswith("Simples") and v(3, 3).startswith("Fora")
                    and v(3, 4).startswith("Vazio") and v(3, 5).startswith("Ponta") and v(3, 6).startswith("Cheias")):
                raise ErroDaFicha(f"AUX!{_ref(r, c + 1)}: o bloco «{t}» não tem as potências ou as colunas de sempre")
            parte, p = "btn", (r + 4, c + 1)
        elif v(2, 0).startswith("Nível de Tensão"):
            if [v(3, 2 + i) for i in range(4)] != ["Ponta", "Cheias", "Vazio", "Super Vazio"] or (
                    v(4, 0), v(6, 0)) != ("MT", "BTE") or not v(5, 1).startswith("Semanal O") or v(7, 1) != "Diário":
                raise ErroDaFicha(f"AUX!{_ref(r, c + 1)}: o bloco «{t}» de BTE e MT não tem as linhas de sempre")
            parte, p = "nb", (r + 4, c + 2)
        else:
            continue
        b = out.setdefault(ch, {})
        if parte in b:
            raise ErroDaFicha(f"a AUX tem dois blocos «{t}»")
        b[parte], b[parte + "_t"] = p, (r, c + 1)
    falta = [k for k, b in out.items() if "btn" not in b or "nb" not in b]
    if not out or falta:
        raise ErroDaFicha("a folha AUX não tem os blocos de preços de sempre" + (f" ({falta})" if falta else ""))
    return out


def _zona(b: dict, parte: str) -> tuple[int, int, int, int]:
    """(1.ª linha, 1.ª coluna, última linha, última coluna) de meio bloco, com o título."""
    (r, c), (tr, tc) = b[parte], b[parte + "_t"]
    return (tr, tc - 1, r + 12, c + 6) if parte == "btn" else (tr, tc - 1, r + 3, c + 4)


def _mapa_blocos(blocos: dict) -> dict:
    """{célula da AUX: (chave, metade, linha, coluna)} das células de preços."""
    out = {}
    for ch, b in blocos.items():
        for i in range(13):
            for j in range(7):
                out[(b["btn"][0] + i, b["btn"][1] + j)] = (ch, "btn", i, j)
        for i in range(4):
            for j in range(4):
                out[(b["nb"][0] + i, b["nb"][1] + j)] = (ch, "nb", i, j)
    return out


# ------------------------------------------------------------------------------ os cartões
def _titulo_cartao(t) -> dict | None:
    if not isinstance(t, str) or not re.match(r"^\s*Tarifa\b", t):
        return None
    m = re.search(r"(\d+)\s*meses", t)
    q = re.search(r"\bQ([1-4])\s*(\d{4})", t)
    return {"titulo": _norm(t), "nome": _norm(re.split(r"\||\s-\s", t.strip()[len("Tarifa"):])[0]),
            "prazo": int(m[1]) if m else None, "trimestre": (int(q[2]), int(q[1])) if q else None}


def _cartoes(liv: Livro, f: Folha) -> list[dict]:
    """Os cartões de uma folha, com a gama de colunas, o bloco da AUX que cada um lê e as células do K."""
    colunas = sorted({c for (r, c), x in f.cel.items() if r <= 4 and c >= 10 and _titulo_cartao(liv.valor(x))})
    if not colunas:
        return []
    if any(b - a != PASSO for a, b in zip(colunas, colunas[1:])):
        raise ErroDaFicha(f"{f.nome}: os cartões não estão a {PASSO} colunas uns dos outros")
    ult = max(c for _, c in f.cel)
    out = []
    for i, c0 in enumerate(colunas):
        c1 = colunas[i + 1] - 1 if i + 1 < len(colunas) else (c0 + PASSO - 1 if len(colunas) > 1 else ult)
        r0 = min(r for (r, c) in f.cel if c == c0 and r <= 4 and _titulo_cartao(liv.valor(f.cel[(r, c)])))
        cart = {**_titulo_cartao(liv.valor(f.cel[(r0, c0)])), "col": (c0, c1), "k": []}
        dentro = {k: x for k, x in f.cel.items() if c0 <= k[1] <= c1}
        for (r, c), x in sorted(dentro.items()):
            v = liv.valor(x)
            if x.f is None and isinstance(v, str) and v.strip() == "K":
                y = dentro.get((r + 1, c))
                if y is not None and y.f is None and isinstance(liv.valor(y), float):
                    alvo = re.compile(r"(?<![A-Z$])\$?%s\$?%d(?!\d)" % (letra(c), r + 1))
                    fs = [z.f for z in dentro.values() if z.f and alvo.search(re.sub(r"AUX!\$?[A-Z]+\$?\d+", "", z.f))]
                    cart["k"].append({"cel": (r + 1, c), "valor": liv.valor(y), "fixo": any("AUX!" in z for z in fs)})
        # a PowerGO Indexado escreve o K em €/kWh por baixo de «SIMPLES», sem a caixa do K
        if not cart["k"]:
            for (r, c), x in sorted(dentro.items()):
                y = dentro.get((r, c + 1))
                if x.f is None and liv.valor(x) == "€/kWh" and y is not None and y.f is None \
                        and isinstance(liv.valor(y), float):
                    cart["k"].append({"cel": (r, c + 1), "valor": round(1000 * liv.valor(y), 6), "fixo": False, "kwh": True})
        # os rótulos: BTN em cima, BTE e MT em baixo (a metade de baixo começa no 2.º título)
        meio = [r for (r, c), x in dentro.items() if c == c0 and r > 4 and _titulo_cartao(liv.valor(x))]
        meio = min(meio) if meio and not cart["nome"].startswith("PowerGO") else 10 ** 6
        varios = len({k["fixo"] for k in cart["k"]}) > 1
        for k in cart["k"]:
            k["segmento"] = "BTN" if k["cel"][0] < meio else "NBTN"
            k["rotulo"] = ("BTN" if k["segmento"] == "BTN" else "BTE e MT") + (
                (" · fixa" if k["fixo"] else " · indexada") if varios else "")
        out.append(cart)
    return out


def _blocos_do_cartao(f: Folha, cart: dict, mapa: dict) -> set:
    out = set()
    for (r, c), x in f.cel.items():
        if x.f and cart["col"][0] <= c <= cart["col"][1]:
            for m in _REF.finditer(_limpa(x.f)):
                if _nome_folha(m[1]) == "AUX":
                    k = (int(m[5]), coluna(m[3]))
                    if k not in mapa:
                        raise ErroDaFicha(f"{f.nome}!{_ref(r, c)} lê AUX!{_ref(*k)}, que não é de nenhum bloco de preços")
                    out.add(mapa[k])
    return out


def _formulario(liv: Livro, f: Folha, c0: int) -> dict:
    """O formulário da esquerda: {rótulo: célula do valor}."""
    out = {}
    for (r, c), x in sorted(f.cel.items()):
        v = liv.valor(x)
        if c < c0 - 1 and isinstance(v, str):
            out.setdefault(_norm(v), (r, c + 1))
    return out


def ler(dados: bytes) -> dict:
    """A ficha -> {'livro', 'blocos', 'catalogo', 'folhas'}. O catálogo é o que se edita e se dá ao `escrever`:
    [{'folha', 'modelo', 'nome', 'cartoes': [{'modelo': i, 'produto', 'prazo', 'trimestre': ordem|None, 'k': [..]}]}]."""
    liv = Livro(dados)
    maus = liv.recalcular(gravar=False)
    if maus:
        raise ErroDaFicha("a ficha tem fórmulas que não dão o valor gravado (abra-a no Excel, grave e tente outra vez): "
                          + "; ".join(maus[:3]))
    blocos = ler_blocos(liv)
    mapa = _mapa_blocos(blocos)
    trims = sorted({k[2] for k in blocos if k[2]})
    catalogo, folhas = [], {}
    for f in liv.folhas:
        if f.nome == "AUX":
            continue
        carts = _cartoes(liv, f)
        if not carts:
            raise ErroDaFicha(f"a folha «{f.nome}» não tem nenhum cartão «Tarifa …»")
        form = _formulario(liv, f, carts[0]["col"][0])
        nome = liv.valor(f.cel.get(form.get("Nome da Tarifa", (0, 0)))) or f.nome
        entrada = {"folha": f.nome, "modelo": f.nome, "nome": _norm(nome), "proprio": None, "cartoes": []}
        for i, c in enumerate(carts):
            usa = _blocos_do_cartao(f, c, mapa)
            energia = {k[0] for k in usa if k[1] == "nb" or k[3] > 0}
            if len(energia) > 1:
                raise ErroDaFicha(f"{f.nome}: o cartão «{c['titulo']}» lê a energia de dois blocos ({sorted(energia)})")
            ch = next(iter(energia), None) or next(iter(sorted({k[0] for k in usa})), None)
            if ch and c["prazo"] and energia and ch[1] != c["prazo"]:
                raise ErroDaFicha(f"{f.nome}: o cartão «{c['titulo']}» lê os preços de {ch[1]} meses")
            if ch and energia and c["trimestre"] != ch[2]:
                raise ErroDaFicha(f"{f.nome}: o cartão «{c['titulo']}» lê os preços de outro início ({ch[2]})")
            if ch and ch[3]:
                entrada["proprio"] = ch[3]
            prazo = ch[1] if ch else c["prazo"]
            if prazo is None:                                 # a PowerGO Indexado não lê a AUX: vale o do formulário
                v = liv.valor(f.cel.get(form.get("Fidelização", (0, 0))))
                prazo = int(v) if isinstance(v, float) else None
            entrada["cartoes"].append({
                "modelo": i, "titulo": c["titulo"], "produto": ch[0] if ch else None, "prazo": prazo,
                "trimestre": trims.index(ch[2]) if ch and ch[2] else None, "energia": bool(energia),
                "k": [k["valor"] for k in c["k"]], "k_rotulos": [k["rotulo"] for k in c["k"]]})
        catalogo.append(entrada)
        folhas[f.nome] = {"cartoes": carts, "formulario": form}
    return {"livro": liv, "blocos": blocos, "mapa": mapa, "catalogo": catalogo, "folhas": folhas, "trimestres": trims}


# ------------------------------------------------------------------------------ os preços publicados, pelos rótulos
def _modalidade(t: str) -> str | None:
    u = re.sub(r"\s", "", t).upper()
    if u in ("DD+FE",):
        return "DD+FE"
    if u in ("DDOUFE", "DD+FP/MB+FE"):
        return "DDouFE"
    if u in ("MB+FP",):
        return "MB+FP"
    return None


def precos_publicados(liv: Livro, f: Folha, cart: dict) -> dict:
    """O que um cartão mostra, lido pelos rótulos à vista e sem olhar às fórmulas:
    {'potencia': {(modalidade, coluna|None, kVA)}, 'btn': {(modalidade, faixa, opção)}, 'nbtn': {(modalidade, nível, ciclo,
    período)}, 'acesso': {(nível, 'contratada'|'ponta')}}, em €/dia, €/kWh e €/(kW.dia)."""
    c0, c1 = cart["col"]
    val = {(r, c): liv.valor(x) for (r, c), x in f.cel.items() if c0 <= c <= c1}
    tx = {k: _norm(v) for k, v in val.items() if isinstance(v, str)}
    fundido = {a: b for a, b in f.merges}
    out = {"potencia": {}, "btn": {}, "nbtn": {}, "acesso": {}}
    titulos = sorted((r, v) for (r, c), v in tx.items() if c == c0 and v.startswith("Tarifa"))

    def mod_do_titulo(r):
        t = [v for rr, v in titulos if rr <= r]
        m = re.search(r"-\s*((?:DD|MB)[^(]*)", t[-1]) if t else None
        return _modalidade(m[1]) if m else None

    def mod_de(r, c):
        """A modalidade escrita à esquerda da linha, na célula (fundida) que a cobre."""
        for cc in range(c - 1, c0 - 1, -1):
            for rr in range(r, max(0, r - 7), -1):
                m = _modalidade(tx.get((rr, cc), ""))
                if m and (rr == r or fundido.get((rr, cc), (rr, cc))[0] >= r):
                    return m
        return mod_do_titulo(r)

    # potência de BTN: a coluna «POTÊNCIA (kVA)» e as de €/dia à direita dela
    for (r, c), t in tx.items():
        if not t.upper().startswith("POTÊNCIA (KVA)"):
            continue
        cols = []
        for cc in range(c + 1, c + 4):
            m = _modalidade(tx.get((r, cc), ""))
            if m:
                cols.append((cc, m, None))
        if not cols:
            go = next((tx[(rr, c)] for rr in range(r - 1, r - 4, -1) if "PowerGO" in tx.get((rr, c), "")), "")
            cols = [(c + 1, mod_do_titulo(r), go.split()[-1] if go else None)]
        rr = r + 1
        while isinstance(val.get((rr, c)), float) or rr == r + 1:
            kva = val.get((rr, c))
            if isinstance(kva, float):
                for cc, m, go in cols:
                    out["potencia"][(m, go, round(kva, 2))] = val.get((rr, cc))
            rr += 1
    # energia de BTN
    for (r, c), t in tx.items():
        if t == "Simples" and isinstance(val.get((r, c + 1)), float):
            out["btn"][(mod_de(r, c), "≤20,7", "simples")] = val[(r, c + 1)]
        elif t == "Bi-Horário" and tx.get((r, c + 1)) == "Fora Vazio":
            cv = next(cc for cc in range(c + 2, c + 8) if tx.get((r, cc)) == "Vazio")
            m = mod_de(r, c)
            out["btn"][(m, "≤20,7", "fv")], out["btn"][(m, "≤20,7", "v")] = val.get((r + 1, c + 1)), val.get((r + 1, cv))
        elif t == "Tri-Horário" and tx.get((r, c + 1)) == "Ponta":
            cs = {n: next(cc for cc in range(c + 1, c + 9) if tx.get((r, cc)) == n) for n in ("Ponta", "Cheias", "Vazio")}
            m = mod_de(r, c)
            for rr in (r + 1, r + 2):
                faixa = {"≤20,7": "≤20,7", "<20,7": "≤20,7", "≥27,6": "≥27,6", ">20,7": "≥27,6"}.get(tx.get((rr, c), ""))
                if faixa is None:
                    raise ErroDaFicha(f"{f.nome}!{_ref(rr, c)}: esperava-se a faixa de potência do tri-horário")
                for n, op in (("Ponta", "ponta"), ("Cheias", "cheias"), ("Vazio", "vazio")):
                    out["btn"][(m, faixa, op)] = val.get((rr, cs[n]))
    # energia de BTE e MT, e as TAR de potência
    ciclos = {"Semanal": "semanal", "Semanal Opcional": "opcional", "Diário": "diario"}
    for (r, c), t in tx.items():
        if t == "Potência Contratada" and tx.get((r, c + 1)) == "Potência Horas de Ponta":
            nivel = None
            for rr in range(r + 1, r + 5):
                nivel = {"MT": "MT", "BTE": "BTE"}.get(tx.get((rr, c - 2), ""), nivel)
                out["acesso"].setdefault((nivel, "contratada"), []).append(val.get((rr, c)))
                out["acesso"].setdefault((nivel, "ponta"), []).append(val.get((rr, c + 1)))
        if t == "Semanal" and tx.get((r, c - 1)) == "MT" and isinstance(val.get((r, c + 1)), float) \
                and tx.get((r - 1, c + 1)) != "Potência Contratada":
            m, nivel = mod_de(r, c - 1), "MT"
            for rr in range(r, r + 4):
                nivel = "BTE" if tx.get((rr, c - 1)) == "BTE" else nivel
                for i, p in enumerate(PERIODOS):
                    out["nbtn"][(m, nivel, ciclos[tx[(rr, c)]], p)] = val.get((rr, c + 1 + i))
    return out


def precos_da_ficha(lida: dict) -> list[dict]:
    """Os preços publicados de cada cartão: [{'folha', 'cartao', 'titulo', 'produto', 'prazo', 'trimestre', 'k', 'precos'}]."""
    out = []
    for e in lida["catalogo"]:
        for c, cart in zip(e["cartoes"], lida["folhas"][e["folha"]]["cartoes"]):
            out.append({"folha": e["folha"], "cartao": c["modelo"], "titulo": c["titulo"], "produto": c["produto"],
                        "prazo": c["prazo"], "trimestre": c["trimestre"], "k": c["k"],
                        "precos": precos_publicados(lida["livro"], lida["livro"].folha(e["folha"]), cart)})
    return out


def sem_k(lida: dict) -> dict:
    """Os preços da AUX de cada bloco (sem o K do agente), na forma do `tarifas.precos`: {(produto, prazo, trimestre, nome próprio)}."""
    f, liv = lida["livro"].folha("AUX"), lida["livro"]
    out = {}
    for ch, b in lida["blocos"].items():
        v = lambda parte, i, j: liv.valor(f.cel.get((b[parte][0] + i, b[parte][1] + j)))
        p = {"potencia": {}, "btn": {}, "nbtn": {}}
        for i, kva in enumerate(POTENCIAS):
            p["potencia"][kva] = v("btn", i, 0)
            p["btn"][kva] = {op: v("btn", i, 1 + j) for j, op in enumerate(OPCOES) if isinstance(v("btn", i, 1 + j), float)}
        for i, ln in enumerate(LINHAS_NBTN):
            p["nbtn"][ln] = {pp: v("nb", i, j) for j, pp in enumerate(PERIODOS)}
        out[ch] = p
    return out


# ------------------------------------------------------------------------------ escrever
def _data_excel(d: dt.date) -> str:
    return str((d - dt.date(1899, 12, 30)).days)


def _lista_prazos(ps: list[int]) -> str:
    ps = [str(p) for p in ps]
    return ps[0] if len(ps) == 1 else ", ".join(ps[:-1]) + " ou " + ps[-1]


def _por_num(x: Cel, v: float) -> None:
    if not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
        raise ErroDaFicha(f"não se escreve um preço que não é um número ({v!r})")
    x.t, x.f, x.v = None, None, repr(float(v)) if v != int(v) else str(int(v))


def _chave(c: dict, entrada: dict) -> tuple | None:
    """O bloco da AUX de um cartão do catálogo. Um tarifário novo com K próprio tem os blocos dele."""
    if not c.get("produto"):
        return None
    return (c["produto"], int(c["prazo"]), c.get("trimestre"), entrada.get("proprio") or None)


def _aux_nova(liv: Livro, blocos: dict, trims: list, precisos: list[tuple], opcoes: dict, precos) -> tuple[Folha, dict]:
    """A AUX com os blocos que o catálogo pede, já com os preços. -> (folha, {chave: {'btn', 'nb'}})."""
    f = liv.folha("AUX")
    por_ordem = {(k[0], k[1], trims.index(k[2]) if k[2] else None, k[3]): b for k, b in blocos.items()}
    onde = {}
    for ch, b in por_ordem.items():
        if ch in precisos:
            onde[ch] = {p: b[p] for p in ("btn", "nb", "btn_t", "nb_t")}
            continue
        for parte in ("btn", "nb"):                       # um bloco que já ninguém lê sai da AUX
            r0, c0, r1, c1 = _zona(b, parte)
            for k in [k for k in f.cel if r0 <= k[0] <= r1 and c0 <= k[1] <= c1]:
                del f.cel[k]
            f.merges = [q for q in f.merges if not (r0 <= q[0][0] <= r1 and c0 <= q[0][1] <= c1)]
    base = Livro.folha(opcoes["_original"], "AUX")
    prox = max(c for _, c in base.cel) + 2
    for ch in precisos:
        if ch in onde:
            continue
        molde = next((k for k in por_ordem if k[0] == ch[0]), next(iter(por_ordem)))
        b, novo = por_ordem[molde], {}
        for parte, linha in (("btn", 2), ("nb", 21)):
            r0, c0, r1, c1 = _zona(b, parte)
            dr, dc = linha - r0, prox - c0
            for (r, c), x in base.cel.items():
                if r0 <= r <= r1 and c0 <= c <= c1:
                    f.cel[(r + dr, c + dc)] = x.copia()
                    f.linhas.setdefault(r + dr, "")
            for q in base.merges:
                if r0 <= q[0][0] <= r1 and c0 <= q[0][1] <= c1:
                    f.merges.append(tuple((r + dr, c + dc) for r, c in q))
            for c in range(c0, c1 + 1):
                if c in base.cols:
                    f.cols[c + dc] = base.cols[c]
            novo[parte] = (b[parte][0] + dr, b[parte][1] + dc)
            novo[parte + "_t"] = (b[parte + "_t"][0] + dr, b[parte + "_t"][1] + dc)
        onde[ch] = novo
        prox += 10
    for ch, b in onde.items():
        p = precos(ch)
        nome = {"FLEX": "POWERFLEX FIXO EMPRESAS", "MAX": "POWERMAX e POWERMAX MISTO", "TRUST": "TRUST"}[ch[0]]
        t = f"{f'{ch[3]} ({ch[0]})' if ch[3] else nome} - {ch[1]}M"
        if ch[2] is not None:
            d = opcoes["trust"][ch[2]]
            t += f" {d.year} Q{(d.month - 1) // 3 + 1}"
        for parte in ("btn_t", "nb_t"):
            if liv.valor(f.cel[b[parte]]) != t:
                liv.por_texto(f.cel[b[parte]], t)
        r, c = b["btn"]
        for i, kva in enumerate(POTENCIAS):
            _por_num(f.cel[(r + i, c)], p["potencia"][kva])
            for j, op in enumerate(OPCOES):
                x = f.cel[(r + i, c + 1 + j)]
                if op in p["btn"][kva]:
                    _por_num(x, p["btn"][kva][op])
                elif liv.valor(x) != "-":
                    raise ErroDaFicha(f"AUX!{_ref(r + i, c + 1 + j)}: não há preço de {op} para {kva:g} kVA")
        r, c = b["nb"]
        for i, ln in enumerate(LINHAS_NBTN):
            vs = [p["nbtn"][ln][pp] for pp in PERIODOS]
            for j, v in enumerate(vs):
                _por_num(f.cel[(r + i, c + j)], v)
            if (r + i, c + 4) in f.cel and isinstance(liv.valor(f.cel[(r + i, c + 4)]), float):
                _por_num(f.cel[(r + i, c + 4)], sum(vs) / 4)
    return f, onde


def _desloca_ancora(a: str, n: int, novo_id: int) -> str:
    a = re.sub(r"<xdr:col>(\d+)</xdr:col>", lambda m: f"<xdr:col>{int(m[1]) + n}</xdr:col>", a)
    a = re.sub(r'(<xdr:cNvPr id=")\d+', rf"\g<1>{novo_id}", a)
    return re.sub(r"<a:extLst>.*?</a:extLst>", "", a, flags=re.S)       # o identificador de criação, que não se repete


def _folha_nova(orig: Livro, liv: Livro, lida: dict, entrada: dict, onde: dict, opcoes: dict) -> Folha:
    """Uma folha do catálogo: o formulário da folha modelo e os cartões pedidos, pela ordem deles."""
    base = orig.folha(entrada["modelo"])
    info = lida["folhas"][entrada["modelo"]]
    carts = info["cartoes"]
    c_ini = carts[0]["col"][0]
    novo = base.copia(entrada["folha"])
    novo.cel = {k: x.copia() for k, x in base.cel.items() if k[1] < c_ini}
    novo.merges = [q for q in base.merges if q[1][1] < c_ini]
    novo.cols = {c: a for c, a in base.cols.items() if c < c_ini}
    novo.validacoes = [(dict(a), d, [q for q in alc if q[1][1] < c_ini]) for a, d, alc in base.validacoes]
    novo.ancoras = [a for a in base.ancoras if int(re.search(r"<xdr:col>(\d+)", a)[1]) + 1 < c_ini]
    aliases = [n for n in (entrada["modelo"],) if n]
    nid = 100
    for pos, c in enumerate(entrada["cartoes"]):
        if not 0 <= c["modelo"] < len(carts):
            raise ErroDaFicha(f"{entrada['folha']}: a folha modelo não tem o cartão {c['modelo'] + 1}")
        m = carts[c["modelo"]]
        a0, a1 = m["col"]
        n = c_ini + PASSO * pos - a0
        ch = _chave(c, entrada)

        def ref(fo, ac, cc, ar, rr, m=m, n=n, ch=ch):
            if fo == "AUX":
                _, parte, i, j = lida["mapa"][(rr, cc)]
                return "AUX", onde[ch][parte][1] + j, onde[ch][parte][0] + i
            if fo not in (None, entrada["modelo"]):
                raise ErroDaFicha(f"{entrada['modelo']}: um cartão lê a folha «{fo}», que não se sabe copiar")
            if m["col"][0] <= cc <= m["col"][1]:
                return None if fo is None else entrada["folha"], cc + n, rr
            if cc < c_ini:
                return None if fo is None else entrada["folha"], cc, rr
            return "\x00"                                             # outro cartão: fica o valor

        for (r, col), x in base.cel.items():
            if not a0 <= col <= a1:
                continue
            y = x.copia()
            if y.f is not None:
                f2 = _troca_refs(y.f, ref)
                if "\x00" in f2:
                    v = orig.valor(x)
                    if not isinstance(v, str) or not re.fullmatch(r"\+?\x00", f2):
                        raise ErroDaFicha(f"{entrada['modelo']}!{_ref(r, col)} faz contas com outro cartão")
                    liv.por_texto(y, v)
                else:
                    y.f = f2
            novo.cel[(r, col + n)] = y
        novo.merges += [tuple((r, cc + n) for r, cc in q) for q in base.merges if a0 <= q[0][1] <= a1]
        for col in range(a0, a1 + 1):
            if col in base.cols:
                novo.cols[col + n] = base.cols[col]
        for k, (at, d, alc) in enumerate(base.validacoes):
            novo.validacoes[k][2].extend(tuple((r, cc + n) for r, cc in q) for q in alc if a0 <= q[0][1] <= a1)
        for a in base.ancoras:
            if a0 <= int(re.search(r"<xdr:col>(\d+)", a)[1]) + 1 <= a1:
                nid += 1
                novo.ancoras.append(_desloca_ancora(a, n, nid))
        # o K do agente
        if len(c["k"]) != len(m["k"]):
            raise ErroDaFicha(f"{entrada['folha']}: o cartão «{m['titulo']}» tem {len(m['k'])} K e o catálogo dá {len(c['k'])}")
        for k, v in zip(m["k"], c["k"]):
            _por_num(novo.cel[(k["cel"][0], k["cel"][1] + n)], float(v) / 1000 if k.get("kwh") else float(v))
        # os textos do cartão: prazo, trimestre, nome e campanha
        ini = opcoes["trust"][c["trimestre"]] if c.get("trimestre") is not None else None

        def texto(t, m=m, c=c, ini=ini):
            if m["prazo"] and c["prazo"] != m["prazo"]:
                t = re.sub(rf"\b{m['prazo']}(\s+meses)", rf"{c['prazo']}\1", t)
            elif not m["prazo"] and lida_prazo(m, lida, entrada, c) != c["prazo"]:
                t = re.sub(rf"\b{lida_prazo(m, lida, entrada, c)}(\s+meses)", rf"{c['prazo']}\1", t)
            if ini:
                t = re.sub(r"\bQ[1-4]\s+\d{4}", f"Q{(ini.month - 1) // 3 + 1} {ini.year}", t)
            if entrada["nome"] != _nome_modelo(lida, entrada) and re.match(r"^\s*Tarifa\b", t):
                t = re.sub(rf"(^\s*Tarifa\s+){re.escape(m['nome'])}", lambda z: z[1] + entrada["nome"], t)
            return _campanha(t, opcoes, ini)

        for (r, col), x in novo.cel.items():
            if a0 + n <= col <= a1 + n and x.t == "s" and x.f is None:
                liv.muda_texto(x, texto)
    _formulario_novo(liv, novo, lida, entrada, opcoes)
    return novo


def lida_prazo(m: dict, lida: dict, entrada: dict, c: dict) -> int | None:
    """O prazo que o cartão modelo tem na ficha lida (a PowerGO não o diz no título)."""
    e = next(x for x in lida["catalogo"] if x["folha"] == entrada["modelo"])
    return e["cartoes"][c["modelo"]]["prazo"]


def _nome_modelo(lida: dict, entrada: dict) -> str:
    return next(x for x in lida["catalogo"] if x["folha"] == entrada["modelo"])["nome"]


def _campanha(t: str, opcoes: dict, ini: dt.date | None) -> str:
    """«Campanha com entrada em vigor a partir de dia …, data limite de contratação até dia …, e com data … dia …»"""
    if not t.startswith("Campanha com entrada em vigor"):
        return t
    datas = [opcoes["campanha_inicio"], opcoes["campanha_contratacao"], ini or opcoes["campanha_fornecimento"]]
    if len(re.findall(r"\d{2}/\d{2}/\d{4}", t)) != 3:
        raise ErroDaFicha(f"o texto da campanha não tem as três datas de sempre: «{t}»")
    it = iter(datas)
    return re.sub(r"\d{2}/\d{2}/\d{4}", lambda _: f"{next(it):%d/%m/%Y}", t)


_DATAS_FORM = {"Data de Atualização": "atualizacao", "Data Início da Oferta": "oferta_inicio",
               "Data Fim da Oferta": "oferta_fim", "Data Limite de Contratualização": "oferta_contratacao"}


def _formulario_novo(liv: Livro, f: Folha, lida: dict, entrada: dict, opcoes: dict) -> None:
    form = lida["folhas"][entrada["modelo"]]["formulario"]
    for rotulo, chave in _DATAS_FORM.items():
        if rotulo not in form or form[rotulo] not in f.cel:
            raise ErroDaFicha(f"{entrada['modelo']}: o formulário não tem «{rotulo}»")
        x = f.cel[form[rotulo]]
        x.t, x.f, x.v = None, None, _data_excel(opcoes[chave])
    e = next(x for x in lida["catalogo"] if x["folha"] == entrada["modelo"])
    antes = sorted({c["prazo"] for c in e["cartoes"] if c["prazo"]})
    agora = sorted({int(c["prazo"]) for c in entrada["cartoes"] if c["prazo"]})
    if antes != agora and agora:
        for rotulo in ("Período de Vigência Contratual", "Fidelização"):
            x = f.cel.get(form.get(rotulo, (0, 0)))
            v = liv.valor(x) if x is not None else None
            if v is None:
                continue
            if isinstance(v, float) and len(agora) == 1:
                _por_num(x, agora[0])
            else:
                liv.por_texto(x, _lista_prazos(agora) + (" meses" if isinstance(v, str) and "meses" in v else ""))
        if len(antes) == len(agora) == 1:
            for rotulo in ("Nome da Tarifa", "Designação do EGASI", "Designação Fatura"):
                x = f.cel.get(form.get(rotulo, (0, 0)))
                if x is not None:
                    liv.muda_texto(x, lambda t: re.sub(rf"\b{antes[0]}(\s+meses)", rf"{agora[0]}\1", t))
    if entrada["nome"] != e["nome"]:
        for rotulo, molde in (("Nome da Tarifa", "{}"), ("Designação do EGASI", "Tarifa {}"), ("Designação Fatura", "{}")):
            x = f.cel.get(form.get(rotulo, (0, 0)))
            if x is not None:
                liv.por_texto(x, molde.format(entrada["nome"]))


def _valores_regulados(liv: Livro, f: Folha, go: dict, tar_potencia: dict) -> None:
    """As potências da PowerGO e as TAR de potência de BTE e MT, que nos cartões são números escritos."""
    tx = {k: _norm(v) for k, v in ((k, liv.valor(x)) for k, x in f.cel.items()) if isinstance(v, str)}
    for (r, c), t in tx.items():
        m = re.fullmatch(r"Tarifa PowerGO (I{1,3}|IV)", t)
        if m:
            rr = next((x for x in range(r + 1, r + 5) if tx.get((x, c), "").upper().startswith("POTÊNCIA")), None)
            if rr is None or tx.get((rr, c + 1)) != "€/DIA":
                raise ErroDaFicha(f"{f.nome}!{_ref(r, c)}: não se encontra a tabela da «{t}»")
            for i, kva in enumerate(POTENCIAS):
                if round(liv.valor(f.cel[(rr + 1 + i, c)]) or 0, 2) != kva:
                    raise ErroDaFicha(f"{f.nome}!{_ref(rr + 1 + i, c)}: esperava-se {kva:g} kVA")
                x = f.cel[(rr + 1 + i, c + 1)]
                if x.f is None:
                    _por_num(x, go[m[1]][kva])
        if t == "Potência Contratada" and tx.get((r, c + 1)) == "Potência Horas de Ponta":
            nivel = None
            for x in range(r + 1, r + 5):
                nivel = {"MT": "MT", "BTE": "BTE"}.get(tx.get((x, c - 2), ""), nivel)
                if nivel is None or f.cel[(x, c)].f is not None:
                    raise ErroDaFicha(f"{f.nome}!{_ref(x, c)}: a tabela da potência de BTE e MT não é a de sempre")
                ponta, contratada = tar_potencia[nivel]
                _por_num(f.cel[(x, c)], contratada)
                _por_num(f.cel[(x, c + 1)], ponta)


def _repor_formulas(liv: Livro, f: Folha) -> int:
    """Nas tabelas de potência dos cartões, um preço «DD ou FE» ou «MB + FP» escrito à mão passa a ter a fórmula das outras
    linhas da coluna (na ficha de novembro de 2026, os cartões a 36 meses tinham-nos assim: ficavam com os do mês antes)."""
    n = 0
    tx = {k: _norm(v) for k, v in ((k, liv.valor(x)) for k, x in f.cel.items()) if isinstance(v, str)}
    for (r, c), t in tx.items():
        if not t.upper().startswith("POTÊNCIA (KVA)"):
            continue
        for cc in range(c + 1, c + 4):
            if _modalidade(tx.get((r, cc), "")) not in ("DDouFE", "MB+FP"):
                continue
            linhas = [rr for rr in range(r + 1, r + 17) if isinstance(liv.valor(f.cel.get((rr, c))), float)]
            molde = next((rr for rr in linhas if f.cel[(rr, cc)].f is not None), None)
            for rr in linhas:
                x = f.cel[(rr, cc)]
                if x.f is None:
                    if molde is None:
                        raise ErroDaFicha(f"{f.nome}!{_ref(rr, cc)}: preço escrito à mão, sem uma fórmula para copiar")
                    x.t, x.f = None, _troca_refs(f.cel[(molde, cc)].f, lambda fo, ac, k, ar, q, d=rr - molde: (
                        fo, k, q if ar else q + d))
                    n += 1
    return n


OPCOES_DATAS = ("atualizacao", "oferta_inicio", "oferta_fim", "oferta_contratacao", "campanha_inicio",
                "campanha_contratacao", "campanha_fornecimento")


def escrever(dados: bytes, catalogo: list[dict], precos, opcoes: dict) -> bytes:
    """A ficha nova. `precos(chave)` dá os preços sem o K do agente de (produto, prazo, ordem do trimestre, nome próprio);
    opcoes: as datas (OPCOES_DATAS), 'trust' (o 1.º dia dos trimestres), 'go' (tarifas.potencia_go) e 'tar_potencia'
    ({nível: (horas de ponta, contratada)}). O ficheiro sai conferido, ou não sai."""
    if not catalogo or not any(e["cartoes"] for e in catalogo):
        raise ErroDaFicha("o catálogo está vazio")
    nomes = [e["folha"] for e in catalogo]
    for n in nomes:
        if not n or len(n) > 31 or re.search(r"[\[\]:*?/\\]", n) or n.upper() == "AUX" or n != n.strip():
            raise ErroDaFicha(f"«{n}» não serve para nome de uma folha do Excel")
    if len({n.lower() for n in nomes}) != len(nomes):
        raise ErroDaFicha("há dois tarifários com o mesmo nome de folha")
    orig = Livro(dados)
    lida = ler(dados)
    liv = Livro(dados)
    opcoes = {**opcoes, "_original": orig}
    precisos: list[tuple] = []
    for e in catalogo:
        if not e["cartoes"]:
            raise ErroDaFicha(f"a folha «{e['folha']}» ficou sem cartões")
        for c in e["cartoes"]:
            ch = _chave(c, e)
            if ch and ch[2] is not None and ch[2] >= len(opcoes["trust"]):
                raise ErroDaFicha(f"falta o trimestre de início do cartão «{c.get('titulo')}»")
            if ch and ch not in precisos:
                precisos.append(ch)
    guardados = {ch: precos(ch) for ch in precisos}
    # os textos novos entram na lista do livro novo; as folhas novas partem das do original
    aux, onde = _aux_nova(liv, lida["blocos"], lida["trimestres"], precisos, opcoes, guardados.__getitem__)
    folhas = [aux]
    for e in catalogo:
        f = _folha_nova(orig, liv, lida, e, onde, opcoes)
        folhas.append(f)
    liv.folhas = folhas
    for f in folhas[1:]:
        _valores_regulados(liv, f, opcoes["go"], opcoes["tar_potencia"])
        _repor_formulas(liv, f)
    liv.recalcular()
    saida = liv.bytes()
    problemas = conferir(saida, catalogo, guardados, opcoes)
    if problemas:
        raise ErroDaFicha("a ficha escrita não bate com os preços: " + "; ".join(problemas[:5]))
    return saida


# ------------------------------------------------------------------------------ conferir
def conferir(dados: bytes, catalogo: list[dict], precos: dict, opcoes: dict) -> list[str]:
    """Relê a ficha escrita e compara o que cada cartão mostra, pelos rótulos, com os preços dados. -> problemas"""
    maus: list[str] = []
    with zipfile.ZipFile(io.BytesIO(dados)) as z:
        nomes = set(z.namelist())
        for n in nomes:
            if n.endswith((".xml", ".rels")):
                try:
                    ET.fromstring(z.read(n))
                except ET.ParseError as e:
                    maus.append(f"{n}: XML partido ({e})")
        ct = z.read("[Content_Types].xml").decode("utf-8")
        for p in re.findall(r'PartName="/([^"]+)"', ct):
            if p not in nomes:
                maus.append(f"declara a parte {p}, que não existe")
        for n in nomes:
            if n.endswith(".rels"):
                pasta = n.replace("_rels/", "").rsplit("/", 1)[0] if "/" in n.replace("_rels/", "") else ""
                for t, modo in re.findall(r'Target="([^"]+)"(?:\s+TargetMode="([^"]+)")?', z.read(n).decode("utf-8")):
                    if modo == "External":
                        maus.append(f"{n}: ligação para fora ({t})")
                        continue
                    alvo = t.lstrip("/") if t.startswith("/") else (pasta + "/" + t).lstrip("/")
                    while "/../" in alvo:
                        alvo = re.sub(r"[^/]+/\.\./", "", alvo, count=1)
                    if alvo not in nomes:
                        maus.append(f"{n}: aponta para {alvo}, que não existe")
    if maus:
        return maus
    try:
        lida = ler(dados)
    except ErroDaFicha as e:
        return [str(e)]
    liv = lida["livro"]
    if [e["folha"] for e in lida["catalogo"]] != [e["folha"] for e in catalogo]:
        return [f"as folhas são {[e['folha'] for e in lida['catalogo']]}"]
    for f in liv.folhas:
        vistos = set()
        for a, b in f.merges:
            for r in range(a[0], b[0] + 1):
                for c in range(a[1], b[1] + 1):
                    if (r, c) in vistos:
                        maus.append(f"{f.nome}!{_ref(r, c)}: células fundidas umas por cima das outras")
                    vistos.add((r, c))
    igual = lambda a, b: isinstance(a, float) and abs(a - b) < 1e-9
    trims = lida["trimestres"]
    for e, l in zip(catalogo, lida["catalogo"]):
        if len(e["cartoes"]) != len(l["cartoes"]):
            maus.append(f"{e['folha']}: {len(l['cartoes'])} cartões em vez de {len(e['cartoes'])}")
            continue
        f = liv.folha(e["folha"])
        for c, lc, cart in zip(e["cartoes"], l["cartoes"], lida["folhas"][e["folha"]]["cartoes"]):
            onde = f"{e['folha']} «{lc['titulo']}»"
            if cart["prazo"] and cart["prazo"] != int(c["prazo"]):
                maus.append(f"{onde}: devia ser de {c['prazo']} meses")
            if c.get("trimestre") is not None:
                d = opcoes["trust"][c["trimestre"]]
                if cart["trimestre"] != (d.year, (d.month - 1) // 3 + 1):
                    maus.append(f"{onde}: o início devia ser {d:%m/%Y}")
            if [round(k, 6) for k in lc["k"]] != [round(float(k), 6) for k in c["k"]]:
                maus.append(f"{onde}: os K são {lc['k']} em vez de {c['k']}")
            p, ch = precos_publicados(liv, f, cart), _chave(c, e)
            fixos = [k for k in cart["k"] if k["fixo"]]
            k_btn = next((k["valor"] for k in fixos if k["segmento"] == "BTN"), 0.0) / 1000
            k_nb = next((k["valor"] for k in fixos if k["segmento"] == "NBTN"), 0.0) / 1000
            for (m, go, kva), v in p["potencia"].items():
                esp = opcoes["go"][go][kva] if go else precos[ch]["potencia"][kva]
                if not igual(v, esp * FATORES[m]):
                    maus.append(f"{onde}: potência {kva:g} kVA {m} {go or ''} = {v} e devia ser {esp * FATORES[m]}")
            if len(p["potencia"]) != (156 if "PowerGO" in lc["titulo"] else 39):
                maus.append(f"{onde}: {len(p['potencia'])} preços de potência lidos")
            for (m, faixa, op), v in p["btn"].items():
                esp = precos[ch]["btn"][3.45 if faixa == "≤20,7" else 41.4][op] + k_btn
                if not igual(v, esp * FATORES[m]):
                    maus.append(f"{onde}: {op} {faixa} {m} = {v} e devia ser {esp * FATORES[m]}")
            for (m, niv, ci, pp), v in p["nbtn"].items():
                esp = precos[ch]["nbtn"][(niv, ci)][pp] + k_nb
                if not igual(v, esp * FATORES[m]):
                    maus.append(f"{onde}: {niv} {ci} {pp} {m} = {v} e devia ser {esp * FATORES[m]}")
            if c.get("energia", True) and (len(p["btn"]) != 27 or (
                    "PowerGO" not in lc["titulo"] and len(p["nbtn"]) != 48)):
                maus.append(f"{onde}: {len(p['btn'])} preços de BTN e {len(p['nbtn'])} de BTE e MT lidos")
            for (niv, qual), vs in p["acesso"].items():
                esp = opcoes["tar_potencia"][niv][0 if qual == "ponta" else 1]
                if any(not igual(v, esp) for v in vs):
                    maus.append(f"{onde}: TAR de potência {niv} ({qual}) = {vs} e devia ser {esp}")
        form = lida["folhas"][e["folha"]]["formulario"]
        for rotulo, chave in _DATAS_FORM.items():
            v = liv.valor(f.cel.get(form[rotulo]))
            if v != float(_data_excel(opcoes[chave])):
                maus.append(f"{e['folha']}: «{rotulo}» não ficou com {opcoes[chave]:%d/%m/%Y}")
        for (r, c), x in f.cel.items():
            t = liv.valor(x)
            if isinstance(t, str) and t.startswith("Campanha com entrada em vigor"):
                ds = re.findall(r"\d{2}/\d{2}/\d{4}", t)
                if ds[:2] != [f"{opcoes[k]:%d/%m/%Y}" for k in ("campanha_inicio", "campanha_contratacao")]:
                    maus.append(f"{e['folha']}!{_ref(r, c)}: as datas da campanha são {ds}")
    if len(trims) > len(opcoes["trust"]):
        maus.append(f"a AUX tem blocos de {len(trims)} trimestres")
    return maus


# ------------------------------------------------------------------------------ a tabela da ERSE
FATORES_ERSE = [("DD + FE", 1.0), ("DD ou FE", 0.775 / 0.75), ("MB + FP", 0.8 / 0.75), ("Base", 1 / 0.75)]


def tabela_erse(precos: dict, k_btn: float, titulo: str = "") -> bytes:
    """O quadro que se envia à ERSE: a energia de BTN nas modalidades de pagamento (e a tarifa base, sem descontos) e a
    potência. `precos` é um tarifário sem o K do agente; k_btn em €/MWh. Valores, a 4 casas no ecrã."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    wb = Workbook()
    ws = wb.active
    ws.title = "Tabela ERSE"
    laranja, preto = Font(name="Aptos", size=10, bold=True, color="F16223"), Font(name="Aptos", size=10, bold=True)
    fio = Side(style="thin", color="7F7F7F")
    borda, fundo = Border(left=fio, right=fio, top=fio, bottom=fio), PatternFill("solid", fgColor="F2F2F2")
    meio = Alignment(horizontal="center", vertical="center", wrap_text=True)

    def poe(alcance, valor, rotulo=True):
        a, b = (alcance.split(":") + [alcance])[:2]
        for linha in ws[f"{a}:{b}"]:
            for x in linha:
                x.border, x.alignment = borda, meio
                if rotulo:
                    x.fill = fundo
        x = ws[a]
        x.value, x.font = valor, laranja if rotulo else preto
        if not rotulo:
            x.number_format = "0.0000"
        if a != b:
            ws.merge_cells(f"{a}:{b}")

    e = {op: v + k_btn / 1000 for op, v in precos["btn"][3.45].items()}
    alta = {op: v + k_btn / 1000 for op, v in precos["btn"][41.4].items()}
    poe("C1:G1", "Preço Energia €/kWh")
    for i, (nome, f) in enumerate(FATORES_ERSE):
        r = 2 + 7 * i
        poe(f"A{r}:A{r + 5}", nome)
        poe(f"B{r}", "Simples")
        poe(f"C{r}:G{r}", e["simples"] * f, False)
        poe(f"B{r + 1}:B{r + 2}", "Bi-Horário")
        poe(f"C{r + 1}:E{r + 1}", "Fora Vazio")
        poe(f"F{r + 1}:G{r + 1}", "Vazio")
        poe(f"C{r + 2}:E{r + 2}", e["fv"] * f, False)
        poe(f"F{r + 2}:G{r + 2}", e["v"] * f, False)
        poe(f"B{r + 3}", "Tri-Horário")
        for alc, n in ((f"C{r + 3}:D{r + 3}", "Ponta"), (f"E{r + 3}:F{r + 3}", "Cheias"), (f"G{r + 3}", "Vazio")):
            poe(alc, n)
        for rr, faixa, x in ((r + 4, "≤20,7", e), (r + 5, "≥27,6", alta)):
            poe(f"B{rr}", faixa)
            poe(f"C{rr}:D{rr}", x["ponta"] * f, False)
            poe(f"E{rr}:F{rr}", x["cheias"] * f, False)
            poe(f"G{rr}", x["vazio"] * f, False)
    poe("I1:I2", "POTÊNCIA (kVA)")
    for col, (nome, f) in zip("JKL", FATORES_ERSE[:3]):
        poe(f"{col}1", nome)
        poe(f"{col}2", "€/DIA")
        for i, kva in enumerate(POTENCIAS):
            poe(f"{col}{3 + i}", precos["potencia"][kva] * f, False)
    for i, kva in enumerate(POTENCIAS):
        poe(f"I{3 + i}", kva)
    if titulo:
        ws["I18"].value, ws["I18"].font = titulo, Font(name="Aptos", size=10, italic=True)
    for c, w in zip("ABCDEFGHIJKL", (11, 13, 9, 9, 9, 9, 11, 3, 12, 11, 11, 11)):
        ws.column_dimensions[c].width = w
    ws.row_dimensions[1].height = 28
    saida = io.BytesIO()
    wb.save(saida)
    return saida.getvalue()
