from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Comment, NavigableString
from pypdf import PdfReader

from rag.models import DocumentSection, ParsedDocument


def detect_doc_type(filename: str, explicit_type: str | None = None) -> str:
    if explicit_type:
        return explicit_type.lower()
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    if ext in {".md", ".markdown"}:
        return "markdown"
    if ext in {".html", ".htm"}:
        return "html"
    return "text"


def _title_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    return re.sub(r"[-_]+", " ", stem).strip().title() or filename


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_markdown(text: str, source: str, title: str | None = None) -> ParsedDocument:
    """Parse Markdown while tracking heading hierarchy as section metadata."""
    lines = text.replace("\r\n", "\n").split("\n")
    heading_stack: list[tuple[int, str]] = []
    sections: list[DocumentSection] = []
    buf: list[str] = []
    in_code_block = False
    detected_title = title

    def flush() -> None:
        body = _clean_text("\n".join(buf))
        if body:
            sec_label = " > ".join(h for _, h in heading_stack) if heading_stack else "Overview"
            sections.append(DocumentSection(content=body, section=sec_label, page=None))
        buf.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            buf.append(line)
            continue

        if not in_code_block:
            match = re.match(r"^(#{1,6})\s+(.+?)\s*#*$", line)
            if match:
                flush()
                level = len(match.group(1))
                heading = match.group(2).strip()
                if level == 1 and not detected_title:
                    detected_title = heading
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading))
                continue

        buf.append(line)

    flush()
    final_title = detected_title or _title_from_filename(source)
    if not sections and text.strip():
        sections.append(DocumentSection(content=_clean_text(text), section="Overview"))

    return ParsedDocument(
        source=source,
        title=final_title,
        doc_type="markdown",
        sections=sections,
    )


def load_html(html: str, source: str, title: str | None = None) -> ParsedDocument:
    """Parse HTML, stripping boilerplate tags and splitting by heading sections."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "noscript", "svg", "template"]):
        tag.decompose()

    detected_title = title
    if not detected_title:
        if soup.title and soup.title.string:
            detected_title = soup.title.string.strip()
        elif soup.find("h1"):
            detected_title = soup.find("h1").get_text(" ", strip=True)

    root = soup.find("main") or soup.find("article") or soup.body or soup
    heading_tags = {"h1", "h2", "h3", "h4"}
    sections: list[DocumentSection] = []
    current_section = "Overview"
    buf: list[str] = []
    inline_buf: list[str] = []

    def flush_inline() -> None:
        if inline_buf:
            line = " ".join(inline_buf).strip()
            if line:
                buf.append(line)
            inline_buf.clear()

    def flush() -> None:
        flush_inline()
        body = _clean_text("\n".join(buf))
        if body:
            sections.append(DocumentSection(content=body, section=current_section, page=None))
        buf.clear()

    block_tags = {"p", "li", "pre", "blockquote", "tr"}
    boundary_tags = {"div", "section", "article", "aside", "br", "hr"}

    def walk(node: Any) -> None:
        nonlocal current_section
        if isinstance(node, Comment):
            return
        if isinstance(node, NavigableString):
            txt = " ".join(str(node).split())
            if txt:
                inline_buf.append(txt)
            return

        name = getattr(node, "name", None)
        if name in heading_tags:
            flush()
            heading_text = node.get_text(" ", strip=True)
            if heading_text:
                current_section = heading_text
            return
        if name in block_tags:
            flush_inline()
            txt = node.get_text(" ", strip=True)
            if txt:
                buf.append(txt)
            return
        if name in boundary_tags:
            flush_inline()
            for child in node.children:
                walk(child)
            flush_inline()
            return
        for child in getattr(node, "children", ()):
            walk(child)

    walk(root)

    flush()
    if not sections:
        fallback = _clean_text(root.get_text("\n", strip=True))
        if fallback:
            sections.append(DocumentSection(content=fallback, section="Overview"))

    return ParsedDocument(
        source=source,
        title=detected_title or _title_from_filename(source),
        doc_type="html",
        sections=sections,
    )


def load_pdf(data: bytes, source: str, title: str | None = None) -> ParsedDocument:
    """Parse PDF page-by-page, preserving 1-based page numbers as metadata."""
    reader = PdfReader(io.BytesIO(data))
    pdf_meta = reader.metadata or {}
    meta_title = getattr(pdf_meta, "title", None) or (
        pdf_meta.get("/Title") if isinstance(pdf_meta, dict) else None
    )
    detected_title = title or (str(meta_title).strip() if meta_title else None)

    sections: list[DocumentSection] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_text(raw_text)
        if not cleaned:
            continue
        first_line = cleaned.split("\n", 1)[0].strip()
        section_label = first_line[:80] if len(first_line) <= 80 else f"Page {page_num}"
        sections.append(DocumentSection(content=cleaned, section=section_label, page=page_num))

    return ParsedDocument(
        source=source,
        title=detected_title or _title_from_filename(source),
        doc_type="pdf",
        sections=sections,
        metadata={"page_count": len(reader.pages)},
    )


def load_text(text: str, source: str, title: str | None = None) -> ParsedDocument:
    cleaned = _clean_text(text)
    sections = [DocumentSection(content=cleaned, section="Overview")] if cleaned else []
    return ParsedDocument(
        source=source,
        title=title or _title_from_filename(source),
        doc_type="text",
        sections=sections,
    )


def load_document(
    content: bytes | str,
    source: str,
    doc_type: str | None = None,
    title: str | None = None,
) -> ParsedDocument:
    """Dispatch document parsing based on file extension or explicit doc_type."""
    resolved_type = detect_doc_type(source, doc_type)
    if resolved_type == "pdf":
        raw_bytes = content if isinstance(content, bytes) else content.encode("utf-8")
        return load_pdf(raw_bytes, source=source, title=title)

    text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else content
    if resolved_type == "markdown":
        return load_markdown(text, source=source, title=title)
    if resolved_type == "html":
        return load_html(text, source=source, title=title)
    return load_text(text, source=source, title=title)


def load_file(path: str | os.PathLike[str]) -> ParsedDocument:
    p = Path(path)
    return load_document(p.read_bytes(), source=p.name)
