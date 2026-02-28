import pytest
from collections import defaultdict

from knowledge.S3_Docs_Ingestion.chunk import Chunk
from knowledge.S3_Docs_Ingestion.parse import NormalizedElement
from knowledge.S3_Docs_Ingestion.hierarchy import hierarchy_node

def make_node(id, text, role="prose", children=None):
    element = NormalizedElement(
        id=id,
        type="text",
        text=text,
        page_start=1,
        page_end=1,
        other_index=0,
        metadata={"role": role}
    )
    node = hierarchy_node(
        element=element,
        parent_id=None,
        children_ids=children or [],
        section_path=[],
        depth=0
    )
    return node

@pytest.fixture
def chunk_instance():
    return Chunk()

def test_build_id_map(chunk_instance):
    node1 = make_node("n1", "Hello world")
    node2 = make_node("n2", "Another text")
    nodes = [node1, node2]

    chunk_instance.build_id_map(nodes)
    assert chunk_instance.id_element_map["n1"] == node1
    assert chunk_instance.id_element_map["n2"] == node2


def test_organize_chunks_happy_path(chunk_instance):
    # Parent node with children
    child1 = make_node("c1", "Child text 1", role="prose")
    child2 = make_node("c2", "Child text 2", role="heading")
    parent = make_node("p1", "Parent", children=["c1", "c2"])

    chunk_instance.id_element_map = {
        "c1": child1,
        "c2": child2,
        "p1": parent
    }

    chunk_instance.organize_chunks([parent])
    assert "p1" in chunk_instance.chunks
    assert len(chunk_instance.chunks["p1"]) == 2
    texts = [t["text"] for t in chunk_instance.chunks["p1"]]
    assert "Child text 1" in texts
    assert "Child text 2" in texts

def test_prepare_chunks_embedding_splits_long_text(monkeypatch, chunk_instance):
    # Patch tokenizer to return predictable tokens
    class DummyTokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(range(len(text)))  # 1 token per char
        def decode(self, tokens, skip_special_tokens=True):
            return "".join([chr(t) for t in tokens])

    chunk_instance.tokenizer = DummyTokenizer()
    # Single item with short text
    child = make_node("c1", "abcdefghij", role="prose")
    parent = make_node("p1", "Parent", children=["c1"])
    chunk_instance.id_element_map = {"c1": child, "p1": parent}
    chunk_instance.organize_chunks([parent])

    chunk_instance.prepare_chunks_embedding()
    item = chunk_instance.chunks["p1"][0]
    assert "chunk_ranges" in item
    assert item["chunk_ranges"][0]["chunk_start"] == 0
    assert item["token_count"] == 10

def test_no_children_results_in_empty_chunks(chunk_instance):
    parent = make_node("p1", "Parent", children=[])
    chunk_instance.id_element_map = {"p1": parent}

    chunk_instance.organize_chunks([parent])
    assert chunk_instance.chunks == defaultdict(list)

def test_children_with_skipped_role_are_ignored(chunk_instance):
    # Only 'prose' and 'heading' should be included
    child1 = make_node("c1", "text1", role="caption")
    parent = make_node("p1", "Parent", children=["c1"])
    chunk_instance.id_element_map = {"c1": child1, "p1": parent}

    chunk_instance.organize_chunks([parent])
    assert chunk_instance.chunks["p1"] == []

def test_generate_tokens_and_decode_consistency(chunk_instance):
    text = "Hello"
    tokens = chunk_instance.generate_tokens(text)
    decoded = chunk_instance.decode_chunk(tokens)
    # decoded string should contain the same characters (depends on tokenizer)
    assert isinstance(tokens, list)
    assert isinstance(decoded, str)

def test_build_id_map_with_empty_list(chunk_instance):
    chunk_instance.build_id_map([])
    assert chunk_instance.id_element_map == {}

def test_prepare_chunks_embedding_long_text(monkeypatch, chunk_instance):
    # Patch tokenizer to return 1 token per character for predictability
    class DummyTokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(range(len(text)))  # 1 token per char
        def decode(self, tokens, skip_special_tokens=True):
            return "".join([chr(t % 256) for t in tokens])  # dummy decoding

    chunk_instance.tokenizer = DummyTokenizer()

    # Generate text longer than MAX_TOKENS (4096)
    long_text_length = 5000
    long_text = "a" * long_text_length
    child = make_node("c1", long_text, role="prose")
    parent = make_node("p1", "Parent", children=["c1"])

    chunk_instance.id_element_map = {"c1": child, "p1": parent}
    chunk_instance.organize_chunks([parent])

    chunk_instance.prepare_chunks_embedding()

    # Assertions
    item = chunk_instance.chunks["p1"][0]
    assert "chunk_ranges" in item
    chunk_ranges = item["chunk_ranges"]
    # Should split into at least 2 chunks
    assert len(chunk_ranges) > 1
    # First chunk starts at 0
    assert chunk_ranges[0]["chunk_start"] == 0
    # Last chunk end should match token count
    assert chunk_ranges[-1]["chunk_end"] == long_text_length
    # Check overlap
    OVERLAP_TOKENS = 256
    for i in range(1, len(chunk_ranges)):
        prev = chunk_ranges[i-1]
        curr = chunk_ranges[i]
        # Each new chunk starts MAX_TOKENS - OVERLAP_TOKENS after previous
        assert curr["chunk_start"] == prev["chunk_end"] - OVERLAP_TOKENS
    # Token count matches text length
    assert item["token_count"] == long_text_length