from medrag.chunking import chunk_page
from medrag.documents import Page, clean_text


def test_chunks_respect_size_and_keep_page():
    text = " ".join(f"Sentence number {i} about blood pressure." for i in range(200))
    chunks = chunk_page(Page("d", 7, text), chunk_size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.page == 7 and c.doc_id == "d" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunks_overlap():
    text = " ".join(f"Fact {i} is here." for i in range(100))
    chunks = chunk_page(Page("d", 1, text), chunk_size=200, overlap=50)
    # the last sentence of one chunk starts the next one
    assert chunks[0].text.split(". ")[-1].rstrip(".") in chunks[1].text


def test_very_long_unit_is_cut():
    chunks = chunk_page(Page("d", 1, "x" * 2500), chunk_size=1000, overlap=100)
    assert all(len(c.text) <= 1000 for c in chunks)
    assert len(chunks) == 3


def test_clean_text_joins_hyphenated_words():
    assert clean_text("antihyper-\ntensive  drugs") == "antihypertensive drugs"
