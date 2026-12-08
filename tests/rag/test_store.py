from app.rag.documents import Chunk
from app.rag.embeddings import HashEmbedder
from app.rag.store import DocumentStore


def chunks(filename, pages):
    return [Chunk(chunk_id=f"p{i:03d}_c01", filename=filename, page=i, text=t) for i, t in enumerate(pages, start=1)]


def test_hash_embedder_is_deterministic_and_normalized():
    e = HashEmbedder(dim=64)
    a, b = e.embed_query("Petrobangla gas"), e.embed_query("Petrobangla gas")
    assert a == b and abs(sum(x * x for x in a) - 1.0) < 1e-6


def test_store_replace_and_search(tmp_path):
    store = DocumentStore(tmp_path, "docs", HashEmbedder())
    store.replace_document("a.pdf", chunks("a.pdf", ["Petrobangla manages the national gas fields.", "Coal is mined at Barapukuria."]))
    store.replace_document("b.pdf", chunks("b.pdf", ["Padma Oil sells diesel.", "The LNG terminal at Moheshkhali regasifies cargoes."]))
    hits = store.search("LNG terminal Moheshkhali regasification", k=2)
    assert (hits[0].filename, hits[0].page, hits[0].chunk_id) == ("b.pdf", 2, "p002_c01")
    assert 0 <= hits[0].score <= 1.0001
    # re-ingesting replaces, it does not duplicate
    assert store.replace_document("a.pdf", chunks("a.pdf", ["Only one page now."])) == 1
    assert store.count() == 3


def test_collections_are_separate_per_embedder(tmp_path):
    s1 = DocumentStore(tmp_path, "docs", HashEmbedder(dim=64))
    s1.replace_document("a.pdf", chunks("a.pdf", ["hello world"]))
    s2 = DocumentStore(tmp_path, "docs", HashEmbedder(dim=128))
    assert s2.count() == 0
