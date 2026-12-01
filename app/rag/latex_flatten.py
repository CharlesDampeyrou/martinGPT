"""Aplatit les sources LaTeX de la thèse en un fichier .tex unique pour pandoc.

Pré-traitement appliqué avant la conversion pandoc :
- suppression des commentaires LaTeX (via ``latex_extract._strip_comments``) ;
- dépliage récursif des ``\\input`` ;
- ``\\mychapterpage{titre}{abstract.tex}`` → ``\\chapter{titre}`` + ``\\input``
  (le résumé de chapitre est ainsi conservé dans le texte) ;
- suppression du préambule (tout avant ``\\begin{document}``) ;
- environnements flottants (figure, table) remplacés par leur légende
  ``\\caption`` seule, le contenu graphique étant illisible pour un LLM ;
- environnements de mise en page (picture, tikzpicture) supprimés, conteneurs
  inconnus de pandoc (multicols, mdframed, ...) dépliés ;
- commandes de mise en page bruyantes supprimées avec leur argument.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from app.rag.latex_extract import _expand_inputs, _read_group, _strip_comments

_MYCHAPTER_RE = re.compile(
    r"\\mychapterpage\s*\{((?:[^{}]|\{[^{}]*\})*)\}\s*\{((?:[^{}]|\{[^{}]*\})*)\}"
)
# Le groupe 2 capte un éventuel argument optionnel [..], le groupe 3 un
# éventuel premier argument entre accolades (ex. \begin{multicols}{2}) :
# tous deux supprimés lors du dépliage.
_ENV_RE = re.compile(
    r"\\begin\{([^{}]+)\}(\[[^\]]*\])?(\{[^{}]*\})?(.*?)\\end\{\1\}", re.S
)
_CAPTION_RE = re.compile(r"\\caption(?:\[[^\]]*\])?\s*\{")

# Environnements remplacés par leur légende seule.
_FLOAT_ENVS = {"figure", "figure*", "table", "table*"}
# Environnements purement graphiques / de mise en page : supprimés.
# titlepage : contenu purement mise en page (logos, jury en tabular) ; le titre
# de la thèse est conservé via le bloc « Titre : » qui suit dans main.tex.
_DROP_ENVS = {"picture", "tikzpicture", "svg", "titlepage"}
# Environnements conteneurs dépliés (contenu conservé, habillage supprimé).
_UNWRAP_ENVS = {"multicols", "mdframed", "italic", "minipage"}

# Commandes supprimées avec plusieurs arguments (arités acceptées, ex.
# \titleformat a 3 args, \titleformat* 2 args).
_MULTI_ARG_COMMANDS = {"titleformat": (2, 3), "titlespacing": (4,),
                       "Ifthispageodd": (2,)}
_CMD_NAME_RE = re.compile(r"\\([a-zA-Z]+)\*?")

# Commandes supprimées avec leur argument (1 niveau d'accolades).
_ARG_DROP = (
    r"vspace\*?|hspace\*?|newgeometry|restoregeometry|setlength|setcounter"
    r"|thispagestyle|pagestyle|color|textcolor|colorbox|minitoc|dominitoc"
    r"|nomtcrule|clearpage|newpage|noindent|flushleft|flushright|centering"
    r"|includegraphics|includepdf|svgpath|graphicspath|tikz|rotatebox"
    r"|Ifthispageodd|hypersetup|addcontentsline|addbibresource"
    r"|printbibliography|label|cite\w*|ref|eqref|pageref|autocite|url"
)
_ARG_DROP_RE = re.compile(
    rf"\\(?:{_ARG_DROP})\s*(?:\[[^\]]*\])?\s*\{{((?:[^{{}}]|\{{[^{{}}]*\}})*)\}}"
)
# Commandes de taille de police sans argument : nom seul supprimé.
_FONT_SIZE_RE = re.compile(
    r"\\(Huge|huge|LARGE|Large|large|small|footnotesize|scriptsize|tiny|normalsize)\b"
)


def _float_to_caption(match: re.Match) -> str:
    """Remplace un environnement flottant par sa légende (texte brut LaTeX)."""
    inner = match.group(4)
    m = _CAPTION_RE.search(inner)
    if not m:
        return ""
    caption, _ = _read_group(inner, m.end() - 1)
    caption = re.sub(r"\s+", " ", caption).strip()
    return f"\n\n**Légende :** {caption}\n\n" if caption else ""


def _replace_envs(text: str) -> str:
    """Itère jusqu'à stabilité (les remplacements peuvent imbriquer des envs)."""
    while True:
        def repl(match: re.Match) -> str:
            env = match.group(1)
            if env in _FLOAT_ENVS:
                return _float_to_caption(match)
            if env in _DROP_ENVS:
                return ""
            if env in _UNWRAP_ENVS:
                return match.group(4)  # args optionnels écartés, contenu déplié
            return match.group(0)  # env standard : laissé à pandoc

        new_text = _ENV_RE.sub(repl, text)
        if new_text == text:
            return new_text
        text = new_text


def _drop_multi_arg_commands(text: str) -> str:
    """Supprime nom de commande + argument optionnel + N arguments entre accolades."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        m = _CMD_NAME_RE.match(text, i)
        if m and m.group(1) in _MULTI_ARG_COMMANDS:
            j = m.end()
            while j < n and text[j] in " \t\n":
                j += 1
            if j < n and text[j] == "[":  # argument optionnel [..]
                close = text.find("]", j)
                j = n if close == -1 else close + 1
            for arity in _MULTI_ARG_COMMANDS[m.group(1)]:
                k, ok = j, True
                for _ in range(arity):
                    while k < n and text[k] in " \t\n":
                        k += 1
                    if k < n and text[k] == "{":
                        _, k = _read_group(text, k)
                        k += 1
                    else:
                        ok = False
                        break
                if ok:
                    out.append(" ")
                    i = k
                    break
            else:
                out.append(text[i])
                i += 1
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _drop_noisy_commands(text: str) -> str:
    while _ARG_DROP_RE.search(text):
        text = _ARG_DROP_RE.sub(" ", text)
    text = _drop_multi_arg_commands(text)
    return _FONT_SIZE_RE.sub("", text)


def flatten_latex(latex_root: Path) -> str:
    """Produit le .tex aplati (corps du document, préambule exclu)."""
    latex_root = Path(latex_root)
    main = _strip_comments((latex_root / "main.tex").read_text(encoding="utf-8"))
    # Les appels \mychapterpage vivent dans les fichiers chapitres : déplier
    # d'abord, remplacer ensuite, puis redéplier pour inclure les résumés.
    text = _expand_inputs(main, latex_root, "main.tex")
    text = _MYCHAPTER_RE.sub(
        lambda m: f"\\chapter{{{m.group(1)}}}\n\\input{{{m.group(2)}}}", text
    )
    text = _expand_inputs(text, latex_root, "main.tex")

    begin = text.find("\\begin{document}")
    if begin == -1:
        raise RuntimeError("\\begin{document} introuvable dans main.tex")
    text = text[begin + len("\\begin{document}"):]
    end = text.find("\\end{document}")
    if end != -1:
        text = text[:end]

    text = _drop_noisy_commands(text)
    return _replace_envs(text)


def find_pandoc() -> str:
    """Binaire pandoc : PATH, variable PANDOC, puis ~/.local/bin/pandoc."""
    import os

    cand = shutil.which("pandoc") or os.environ.get("PANDOC") or str(
        Path.home() / ".local" / "bin" / "pandoc"
    )
    if not Path(cand).is_file() and not shutil.which(cand):
        raise RuntimeError(
            "pandoc introuvable : installez-le (apt install pandoc) ou définissez "
            "PANDOC=/chemin/vers/pandoc"
        )
    return cand


def latex_to_markdown(latex_root: Path, out_md: Path,
                       pandoc_bin: str | None = None) -> Path:
    """Convertit la thèse en Markdown (``--wrap=none``) via pandoc."""
    flat = flatten_latex(latex_root)
    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    tmp_tex = out_md.with_name(out_md.stem + ".flat.tex")
    tmp_tex.write_text(flat, encoding="utf-8")
    try:
        subprocess.run(
            [pandoc_bin or find_pandoc(), "-f", "latex",
             "-t", "markdown-header_attributes",  # pas de {#id .classe} sur les titres
             "--wrap=none", str(tmp_tex), "-o", str(out_md)],
            check=True, capture_output=True, text=True,
        )
    finally:
        tmp_tex.unlink(missing_ok=True)
    return out_md
