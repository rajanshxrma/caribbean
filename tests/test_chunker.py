from __future__ import annotations

from pathlib import Path

import pytest

from caribbean.chunker import chunk_file, chunk_text


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_chunk_text_sliding_window():
    text = "a" * 1200
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    # window advances by (chunk_size - overlap) = 450 each step
    assert len(chunks) == 3
    assert all(len(c) <= 500 for c in chunks)


def test_chunk_text_overlap_actually_overlaps():
    text = "0123456789" * 20  # 200 chars, deterministic content
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    # last 20 chars of chunk[0] should reappear at the start of chunk[1]
    assert chunks[0][-20:] == chunks[1][:20]


def test_chunk_file_txt(tmp_path: Path):
    f = tmp_path / "notes.txt"
    f.write_text("Revenue grew 12% year over year, driven by expansion in EMEA." * 10)

    chunks = chunk_file(f, chunk_size=200, overlap=20)

    assert len(chunks) > 1
    assert all(c.page == 1 for c in chunks)
    assert all(c.source_file == "notes.txt" for c in chunks)
    # indices are sequential starting at 0
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunk_file_unsupported_extension(tmp_path: Path):
    f = tmp_path / "data.csv"
    f.write_text("a,b,c\n1,2,3\n")

    with pytest.raises(ValueError, match="Unsupported file type"):
        chunk_file(f)


def test_chunk_file_empty_txt_returns_no_chunks(tmp_path: Path):
    f = tmp_path / "empty.md"
    f.write_text("   \n\n  ")

    assert chunk_file(f) == []
