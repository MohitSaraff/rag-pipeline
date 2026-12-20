from __future__ import annotations

from pathlib import Path

from rag.ingestion import chunk_document, load_document, load_file

CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"


def test_markdown_loader_preserves_heading_hierarchy():
    md = "# Service Guide\n\nIntro paragraph.\n\n## Auth\n\nUse Bearer tokens.\n\n### Rotation\n\nRotate every 90 days.\n"
    doc = load_document(md, source="guide.md")
    assert doc.title == "Service Guide"
    assert doc.doc_type == "markdown"
    sections = [s.section for s in doc.sections]
    assert "Service Guide > Auth" in sections
    assert "Service Guide > Auth > Rotation" in sections


def test_html_loader_strips_boilerplate_and_extracts_sections():
    html = """
    <html><head><title>Ops Manual</title><style>body{color:red}</style></head>
    <body>
      <nav>Should be stripped</nav>
      <main>
        <h1>Ops Manual</h1>
        <h2>Backups</h2>
        <p>WAL archiving runs every 60 seconds.</p>
      </main>
      <footer>Copyright footer</footer>
    </body></html>
    """
    doc = load_document(html, source="ops.html")
    assert doc.title == "Ops Manual"
    assert doc.doc_type == "html"
    full = " ".join(s.content for s in doc.sections)
    assert "WAL archiving runs every 60 seconds." in full
    assert "Should be stripped" not in full
    assert "Copyright footer" not in full


def test_pdf_loader_extracts_pages_with_page_numbers():
    pdf_path = CORPUS_DIR / "architecture_adr_014.pdf"
    doc = load_file(pdf_path)
    assert doc.doc_type == "pdf"
    assert len(doc.sections) == 2
    assert [s.page for s in doc.sections] == [1, 2]
    assert "Reciprocal Rank Fusion" in doc.sections[0].content
    assert "RERANK_SCORE_THRESHOLD" in doc.sections[1].content


def test_chunker_applies_overlap_and_preserves_metadata():
    long_body = " ".join(f"Sentence number {i} describes production reliability." for i in range(40))
    doc = load_document(f"# Reliability\n\n## SLOs\n\n{long_body}", source="slo.md")
    chunks = chunk_document(doc, chunk_size=260, chunk_overlap=60)
    assert len(chunks) >= 3
    assert all(c.source == "slo.md" for c in chunks)
    assert all(c.section == "Reliability > SLOs" for c in chunks)
    # Verify consecutive chunks share overlapping words
    words_0 = set(chunks[0].content.split())
    words_1 = set(chunks[1].content.split())
    assert len(words_0 & words_1) >= 3
