"""Découpe ``these.md`` en chunks hiérarchiques + extrait la table des matières.

Le Markdown produit par pandoc utilise ``#`` pour les chapitres (classe book)
et ``##``/``###`` pour les sections. Chaque chunk hérite du chemin de titres
courant et garde sa position dans le document (pour la fenêtre parent).

Le comptage de tokens est une approximation (tiktoken cl100k_base) : suffisante
pour borner la taille des chunks et le budget de contexte.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import tiktoken

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.M)
_ENCODER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))


@dataclass
class MdChunk:
    """Un chunk de these.md prêt à être embarqué et indexé."""

    id: str
    text: str
    chapter: str
    section: str
    heading_path: str
    title: str
    position: int  # ordre du chunk dans le document (fenêtre parent)
    token_count: int
    doc_type: str = "chunk"
    metadata: dict = field(default_factory=dict)

    def as_metadata(self) -> dict:
        return {
            "doc_type": self.doc_type,
            "chapter": self.chapter,
            "section": self.section,
            "heading_path": self.heading_path,
            "title": self.title,
            "position": self.position,
            "token_count": self.token_count,
            "source_file": "these.md",
        }


@dataclass
class Section:
    """Une section du document : chemin de titres + corps Markdown."""

    level: int
    title: str
    heading_path: str
    chapter: str
    body: str


def parse_sections(md_text: str) -> list[Section]:
    """Découpe le Markdown en sections à partir des titres ``#``-``######``.

    Le contenu précédant le premier titre (résumé / abstract) forme une
    section de niveau 1 intitulée « Résumé ».
    """
    headings = list(_HEADING_RE.finditer(md_text))
    sections: list[Section] = []
    if headings and headings[0].start() > 0:
        lead = md_text[: headings[0].start()].strip()
        if lead:
            sections.append(Section(
                level=1, title="Résumé", heading_path="Résumé",
                chapter="Résumé", body=lead,
            ))
    stack: list[tuple[int, str]] = []  # (niveau, titre)
    for i, h in enumerate(headings):
        level = len(h.group(1))
        title = h.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        body_start = h.end()
        body_end = headings[i + 1].start() if i + 1 < len(headings) else len(md_text)
        body = md_text[body_start:body_end]
        path = " > ".join(t for _, t in stack)
        chapter = stack[0][1] if stack else ""
        sections.append(Section(
            level=level, title=title, heading_path=path,
            chapter=chapter, body=body,
        ))
    return sections


def extract_toc(md_text: str) -> str:
    """Table des matières hiérarchique en Markdown (indentée par niveau)."""
    lines = ["# Table des matières", ""]
    for h in _HEADING_RE.finditer(md_text):
        level = len(h.group(1))
        title = re.sub(r"[*_`]", "", h.group(2)).strip()
        lines.append(f"{'  ' * (level - 1)}- {title}")
    return "\n".join(lines) + "\n"


def _split_pieces(body: str, max_tokens: int) -> list[str]:
    """Morceaux de texte : paragraphes, eux-mêmes coupés en phrases si longs."""
    pieces: list[str] = []
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        if not para:
            continue
        if count_tokens(para) <= max_tokens:
            pieces.append(para)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", para)
        current = ""
        for sentence in sentences:
            if current and count_tokens(current + " " + sentence) > max_tokens:
                pieces.append(current.strip())
                current = sentence
            else:
                current = (current + " " + sentence).strip()
        if current:
            pieces.append(current.strip())
    return [p for p in pieces if p]


def _chunk_section(section: Section, position_start: int, min_tokens: int,
                   max_tokens: int, overlap_ratio: float) -> list[MdChunk]:
    """Coupe une section en chunks de [min, max] tokens avec chevauchement.

    Le chemin de titres est préfixé à chaque chunk : son coût en tokens est
    retranché du budget pour que le chunk final reste <= max_tokens.
    """
    budget = max(64, max_tokens - count_tokens(section.heading_path) - 4)
    pieces = _split_pieces(section.body, budget)
    chunks_text: list[str] = []
    current: list[str] = []
    size = 0
    overlap_tokens = int(budget * overlap_ratio)
    for i, piece in enumerate(pieces):
        piece_tokens = count_tokens(piece)
        if current and size + piece_tokens > budget:
            chunks_text.append("\n\n".join(current))
            # Chevauchement : reprendre la queue du chunk précédent (~15 %).
            tail: list[str] = []
            tail_size = 0
            for prev in reversed(current):
                prev_tokens = count_tokens(prev)
                if tail_size + prev_tokens > overlap_tokens:
                    break
                tail.insert(0, prev)
                tail_size += prev_tokens
            current = tail
            size = tail_size
        current.append(piece)
        size += piece_tokens
    if current:
        chunks_text.append("\n\n".join(current))

    out: list[MdChunk] = []
    for j, text in enumerate(chunks_text):
        full_text = f"{section.heading_path}\n\n{text}"
        token_count = count_tokens(full_text)
        if token_count < 64 and len(chunks_text) > 1:
            continue  # évite les micro-chunks isolés
        position = position_start + j
        chunk_id = hashlib.sha1(
            f"these.md|{section.heading_path}|{position}".encode()
        ).hexdigest()
        out.append(MdChunk(
            id=chunk_id,
            text=full_text,
            chapter=section.chapter,
            section=section.title,
            heading_path=section.heading_path,
            title=section.title,
            position=position,
            token_count=token_count,
        ))
    return out


def chunk_markdown(md_text: str, min_tokens: int = 512, max_tokens: int = 1024,
                   overlap_ratio: float = 0.15) -> list[MdChunk]:
    """Découpe tout le document, dans l'ordre, avec métadonnées de position.

    Les sections trop courtes pour former un chunk sont fusionnées avec le
    chunk précédent du même chapitre tant que le total reste <= max_tokens.
    """
    chunks: list[MdChunk] = []
    position = 0
    for section in parse_sections(md_text):
        if not section.body.strip():
            continue
        made = _chunk_section(section, position, min_tokens, max_tokens,
                              overlap_ratio)
        chunks.extend(made)
        position += len(made)

    merged: list[MdChunk] = []
    for c in chunks:
        if (merged and c.token_count < min_tokens
                and merged[-1].chapter == c.chapter
                and merged[-1].token_count + c.token_count <= max_tokens):
            prev = merged[-1]
            prev.text = f"{prev.text}\n\n{c.text}"
            prev.token_count = count_tokens(prev.text)
        else:
            merged.append(c)
    for i, c in enumerate(merged):
        c.position = i
        c.id = hashlib.sha1(
            f"these.md|{c.heading_path}|{i}".encode()
        ).hexdigest()
    return merged


def chunks_to_json(chunks: list[MdChunk]) -> str:
    return json.dumps(
        [{"id": c.id, "text": c.text, **c.as_metadata()} for c in chunks],
        ensure_ascii=False, indent=1,
    )


def load_chunks_json(path: Path) -> list[MdChunk]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        MdChunk(
            id=r["id"], text=r["text"], chapter=r["chapter"], section=r["section"],
            heading_path=r["heading_path"], title=r["title"],
            position=r["position"], token_count=r["token_count"],
            doc_type=r.get("doc_type", "chunk"),
        )
        for r in rows
    ]
