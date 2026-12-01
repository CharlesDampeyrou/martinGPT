"""Extraction des sources LaTeX de la thèse en chunks de texte indexables.

Le document est un projet LaTeX multi-fichiers : ``main.tex`` inclus les
fichiers des chapitres via ``\\input``, chaque chapitre déclare son titre via
``\\mychapterpage{titre}{abstract.tex}``. Ce module lit les fichiers dans
l'ordre du document, découpe par titres (chapitre / section / sous-section) et
convertit chaque section en texte brut avant de produire des chunks avec les
métadonnées nécessaires aux citations (chapitre, section, fichier source).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

# Commandes dont l'argument est supprimé entièrement (avec l'argument).
_ARG_DROP_COMMANDS = (
    r"label|cite|citep|citet|citealt|citeauthor|ref|eqref|pageref|autocite"
    r"|addcontentsline|addstarredchapter|addstarredsection|includegraphics"
    r"|printbibliography|addbibresource|vspace|hspace|setlength|setcounter"
    r"|setcounter|captionof|hyphenation|linenumbers|fancyhead|fancyfoot"
    r"|newgeometry|pagestyle|includepdf|svgpath|graphicspath|definecolor"
)
# Commandes dont on garde l'argument mais pas le nom (mise en forme, etc.).
_ARG_KEEP_COMMANDS = (
    r"textbf|textit|emph|texttt|textsc|textrm|textsf|textsl|textnormal"
    r"|underline|uline|text|textsuperscript|mbox|fbox"
    r"|mathrm|mathbf|mathit|mathsf|mathtt|mathcal|mathbb|boldsymbol|bm"
)
# Environnements remplacés par une mention de leur légende.
_CAPTION_ENVS = {"figure": "Figure", "table": "Tableau", "algorithm": "Algorithme"}
# Environnements remplacés par un marqueur (contenu illisible pour un LLM).
_FORMULA_ENVS = {
    "equation", "equation*", "align", "align*", "gather", "gather*",
    "multline", "multline*", "eqnarray", "eqnarray*", "flalign", "flalign*",
    "math", "displaymath", "tikzpicture", "svg",
}

_INPUT_RE = re.compile(r"\\input\{([^}]+)\}")
_HEADING_RE = re.compile(
    r"\\(mychapterpage|chapter|section|subsection|subsubsection)(\*?)\s*\{"
)
_ENV_RE = re.compile(r"\\begin\{([^{}]+)\}(.*?)\\end\{\1\}", re.S)
_CAPTION_RE = re.compile(r"\\caption\{")
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+\*?")
_TRIVIAL_ARG_RE = re.compile(r"\{([^{}]*)\}")
_NESTED_ARG_RE = re.compile(r"\{((?:[^{}]|\{[^{}]*\})*)\}")

# Titres des fichiers liminaires qui n'ont pas de titre LaTeX.
_SPECIAL_TITLES = {
    "src/resume.tex": "Résumé",
    "src/abstract.tex": "Abstract",
    "src/remerciements.tex": "Remerciements",
}


@dataclass
class Chunk:
    """Un chunk prêt à être embarqué et indexé."""

    id: str
    text: str
    chapter: str
    section: str
    heading_path: str
    source_file: str
    label: str | None = None
    metadata: dict = field(default_factory=dict)

    def as_metadata(self) -> dict:
        meta = {
            "chapter": self.chapter,
            "section": self.section,
            "heading_path": self.heading_path,
            "source_file": self.source_file,
        }
        if self.label:
            meta["label"] = self.label
        return meta


def _strip_comments(text: str) -> str:
    out = []
    for line in text.split("\n"):
        # ``(?<!\\)`` : ne pas traiter un ``\%`` (pourcent littéral) comme un commentaire.
        line = re.sub(r"(?<!\\)%.*", "", line)
        out.append(line)
    return "\n".join(out)


def _read_group(text: str, open_idx: int) -> tuple[str, int]:
    """Lit le contenu d'un groupe d'accolades équilibrées.

    ``text[open_idx]`` doit être ``{``. Retourne ``(contenu, index_de_fermeture)``.
    """
    depth = 0
    i = open_idx
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i
        i += 1
    return text[open_idx + 1 :], len(text)


def _clean_heading(title: str) -> str:
    title = re.sub(r"\\texorpdfstring\{((?:[^{}]|\{[^{}]*\})*)\}\{[^{}]*\}", r"\1", title)
    title = title.replace("\\\\", " ")
    title = _latex_to_text(title)
    return re.sub(r"\s+", " ", title).strip()


def _latex_to_text(text: str) -> str:
    """Convertit un fragment LaTeX en texte brut.

    Les équations et figures sont remplacées par des marqueurs ; les commandes
    de mise en forme disparaissent en conservant leur contenu.
    """
    text = _replace_environments(text)

    # Mathématiques : garder un contenu lisible (alpha, beta, ...).
    text = re.sub(r"\$\$([^$]+)\$\$", lambda m: _clean_math(m.group(1)), text)
    text = re.sub(r"\$([^$\n]+)\$", lambda m: _clean_math(m.group(1)), text)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: _clean_math(m.group(1)), text)

    # Commandes supprimées avec leur argument (1 ou 2 niveaux d'imbrication).
    arg_drop = re.compile(rf"\\(?:{_ARG_DROP_COMMANDS})\s*\{{((?:[^{{}}]|\{{[^{{}}]*\}})*)\}}")
    while arg_drop.search(text):
        text = arg_drop.sub(" ", text)

    # texorpdfstring avant la suppression des "\\" (sauts de ligne LaTeX).
    text = re.sub(r"\\texorpdfstring\{((?:[^{}]|\{[^{}]*\})*)\}\{[^{}]*\}", r"\1", text)

    # Commandes de mise en forme : on garde l'argument.
    keep = re.compile(rf"\\(?:{_ARG_KEEP_COMMANDS})\s*\{{")
    while keep.search(text):
        text = keep.sub("{", text)

    # Caractères échappés et espacements.
    text = (
        text.replace("\\\\", " ")
        .replace("~", " ")
        .replace("``", '"')
        .replace("''", '"')
    )
    text = re.sub(r"\\[,;:!\/-]", "", text)
    for esc, lit in (("\\%", "%"), ("\\&", "&"), ("\\_", "_"), ("\\#", "#"),
                     ("\\$", "$"), ("\\{", "{"), ("\\}", "}")):
        text = text.replace(esc, lit)

    # Toute commande restante (\\newpage, \\centering, \\noindent, ...) disparaît.
    text = _LATEX_CMD_RE.sub("", text)

    # Guillemets et tirets.
    text = text.replace("---", "—").replace("--", "–")

    # Accolades résiduelles et espaces.
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_math(math: str) -> str:
    math = math.replace("\\", "").replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", math).strip()


def _replace_environments(text: str) -> str:
    """Remplace les environnements figure/table/équation par des marqueurs.

    La légende (\\caption) est conservée car c'est souvent la partie la plus
    informative pour une question posée au chatbot.
    """
    def repl(match: re.Match) -> str:
        env, inner = match.group(1), match.group(2)
        if env in _FORMULA_ENVS:
            return "[Formule]"
        if env in _CAPTION_ENVS:
            kind = _CAPTION_ENVS[env]
            captions = []
            for m in _CAPTION_RE.finditer(inner):
                content, _ = _read_group(inner, m.end())
                captions.append(_clean_heading(content))
            if captions:
                return f"[{kind} : {' ; '.join(captions)}]"
            return f"[{kind}]"
        if env == "tikzpicture":
            return "[Schéma]"
        # Environnements neutres (itemize, quote, center...) : on déplie le contenu,
        # en remplaçant les \item par des puces.
        inner = inner.replace(r"\item", "\n- ")
        return _replace_environments(inner)

    # Boucle : les remplacements peuvent contenir de nouveaux environnements.
    while True:
        new_text = _ENV_RE.sub(repl, text)
        if new_text == text:
            return new_text
        text = new_text


@dataclass
class _Heading:
    level: int  # 1 = chapitre, 2 = section, 3 = sous-section, 4 = sous-sous-section
    title: str
    start: int
    end: int  # fin du titre (index après l'accolade fermante)
    abstract_file: str | None = None


def _parse_headings(text: str) -> list[_Heading]:
    headings: list[_Heading] = []
    levels = {"mychapterpage": 1, "chapter": 1, "section": 2,
              "subsection": 3, "subsubsection": 4}
    for m in _HEADING_RE.finditer(text):
        cmd, starred, title, end = m.group(1), m.group(2), None, m.end()
        title, end = _read_group(text, m.end() - 1)
        heading = _Heading(
            level=levels[cmd],
            title=_clean_heading(title),
            start=m.start(),
            end=end + 1,
        )
        if cmd == "mychapterpage":
            # Deuxième groupe : le chemin du résumé de chapitre.
            nxt = text.find("{", end)
            if nxt != -1:
                abstract, end2 = _read_group(text, nxt)
                heading.abstract_file = abstract
                heading.end = end2 + 1
        headings.append(heading)
    return headings


def _find_label(body: str) -> str | None:
    m = re.search(r"\\label\{([^}]+)\}", body)
    return m.group(1) if m else None


def _iter_sections(file_text: str, source_file: str) -> list[tuple[str, str, str]]:
    """Produit (heading_path, body, label) pour chaque section d'un fichier.

    Le heading_path inclut le chapitre (ex. «Chapitre 2 > Mécanique du vol »).
    Les fichiers sans titre de section deviennent une section unique.
    """
    headings = _parse_headings(file_text)
    if not headings:
        fallback = _SPECIAL_TITLES.get(source_file, Path(source_file).stem)
        return [(fallback, file_text, _find_label(file_text))]

    sections: list[tuple[str, str, str]] = []
    stack: list[tuple[int, str]] = []  # (level, title)
    for i, h in enumerate(headings):
        # Le texte avant le premier titre (souvent vide) est rattaché au titre.
        if h.level == 1:
            stack = [(1, h.title)]
        else:
            while stack and stack[-1][0] >= h.level:
                stack.pop()
            stack.append((h.level, h.title))
        body_start = h.end
        body_end = headings[i + 1].start if i + 1 < len(headings) else len(file_text)
        body = file_text[body_start:body_end]
        # Décaler le corps pour que le titre de chapitre déclenche le prochain titre.
        heading_path = " > ".join(t for _, t in stack)
        sections.append((heading_path, body, _find_label(body)))

        if h.abstract_file:
            sections.append((f"{h.title} > Résumé du chapitre", "@@ABSTRACT@@" + h.abstract_file, None))
    return sections


def _split_paragraphs(body: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]


def _hard_split_long_paragraph(paragraph: str, target: int) -> list[str]:
    """Coupe un paragraphe trop long au niveau des phrases."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    parts, current = [], ""
    for sentence in sentences:
        if current and len(current) + len(sentence) > target:
            parts.append(current.strip())
            current = sentence
        else:
            current = (current + " " + sentence).strip()
    if current:
        parts.append(current.strip())
    return parts or [paragraph]


def _make_chunks(heading_path: str, chapter: str, section: str, body: str,
                 source_file: str, label: str | None,
                 target: int, overlap: int) -> list[Chunk]:
    paragraphs = _split_paragraphs(body)
    pieces: list[str] = []
    for para in paragraphs:
        if len(para) > 2 * target:
            pieces.extend(_hard_split_long_paragraph(para, target))
        else:
            pieces.append(para)

    chunks_text: list[str] = []
    current: list[str] = []
    size = 0
    for i, piece in enumerate(pieces):
        if current and size + len(piece) > target:
            chunks_text.append("\n\n".join(current))
            # Chevauchement : reprendre la dernière pièce du chunk précédent.
            current = [pieces[i - 1]] if overlap > 0 else []
            size = len(pieces[i - 1]) if overlap > 0 else 0
        current.append(piece)
        size += len(piece)
    if current:
        chunks_text.append("\n\n".join(current))

    out: list[Chunk] = []
    for i, chunk_text in enumerate(chunks_text):
        if len(chunk_text) < 100:
            continue
        chunk_id = hashlib.sha1(
            f"{source_file}|{heading_path}|{i}".encode()
        ).hexdigest()
        out.append(Chunk(
            id=chunk_id,
            text=f"{heading_path}\n\n{chunk_text}",
            chapter=chapter,
            section=section,
            heading_path=heading_path,
            source_file=source_file,
            label=label,
        ))
    return out


def _chapter_of(heading_path: str) -> str:
    return heading_path.split(" > ")[0]


def _section_of(heading_path: str) -> str:
    parts = heading_path.split(" > ")
    return parts[-1] if len(parts) > 1 else ""


def _resolve_input(path_str: str, root: Path) -> Path | None:
    """Résout un \\input{...} ; None si le fichier n'existe pas (ex. #2)."""
    path_str = path_str.strip()
    if not path_str.endswith(".tex"):
        path_str += ".tex"
    path = (root / path_str).resolve()
    return path if path.is_file() else None


def _expand_inputs(text: str, root: Path, source: str) -> str:
    """Déplie récursivement les \\input d'un fichier."""
    def repl(m: re.Match) -> str:
        resolved = _resolve_input(m.group(1), root)
        if resolved is None:
            return ""
        inner = _strip_comments(resolved.read_text(encoding="utf-8"))
        return _expand_inputs(inner, root, source)

    return _INPUT_RE.sub(repl, text)


def extract_document(latex_root: Path, target_chars: int = 1400,
                     overlap_chars: int = 150) -> list[Chunk]:
    """Extrait tous les chunks du document, dans l'ordre de ``main.tex``."""
    latex_root = Path(latex_root)
    main = (latex_root / "main.tex").read_text(encoding="utf-8")
    main = _strip_comments(main)

    order: list[str] = []
    for m in _INPUT_RE.finditer(main):
        rel = m.group(1).strip()
        if _resolve_input(rel, latex_root) is not None and rel not in order:
            order.append(rel)

    chunks: list[Chunk] = []
    seen_abstracts: set[str] = set()
    for rel in order:
        resolved = _resolve_input(rel, latex_root)
        if resolved is None:
            continue
        file_text = _strip_comments(resolved.read_text(encoding="utf-8"))
        file_text = _expand_inputs(file_text, latex_root, rel)
        for heading_path, body, label in _iter_sections(file_text, rel):
            if body.startswith("@@ABSTRACT@@"):
                abstract_rel = body[len("@@ABSTRACT@@"):].strip()
                abstract_path = _resolve_input(abstract_rel, latex_root)
                if abstract_path is None or str(abstract_path) in seen_abstracts:
                    continue
                seen_abstracts.add(str(abstract_path))
                abstract_text = _latex_to_text(_strip_comments(
                    abstract_path.read_text(encoding="utf-8")))
                if abstract_text:
                    chunks.extend(_make_chunks(
                        heading_path, _chapter_of(heading_path),
                        _section_of(heading_path), abstract_text,
                        abstract_rel, None, target_chars, overlap_chars))
                continue
            body_text = _latex_to_text(body)
            if not body_text:
                continue
            chapter = _chapter_of(heading_path)
            section = _section_of(heading_path)
            chunks.extend(_make_chunks(
                heading_path, chapter, section, body_text, rel, label,
                target_chars, overlap_chars))
    return chunks
