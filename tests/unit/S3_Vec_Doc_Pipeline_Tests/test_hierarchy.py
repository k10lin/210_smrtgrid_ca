import pytest
from knowledge.S3_Docs_Ingestion.hierarchy import hierarchy
from knowledge.S3_Docs_Ingestion.parse import NormalizedElement


def make_elem(id, type_, text, level=None):
    metadata = {}
    if level is not None:
        metadata['level'] = level
    return NormalizedElement(
        id=id,
        type=type_,
        text=text,
        page_start=1,
        page_end=1,
        other_index=0,
        metadata=metadata
    )

@pytest.fixture
def hierarchy_instance():
    return hierarchy()

def test_single_heading_with_child_paragraph(hierarchy_instance):

    elements = [
        make_elem("h1", "heading", "Introduction"),
        make_elem("p1", "paragraph", "Intro text"),
    ]

    nodes = hierarchy_instance.reconstruct_hierarchy(elements)

    assert len(nodes) == 2

    heading = nodes[0]
    para = nodes[1]

    assert heading.parent_id is None
    assert para.parent_id == "h1"

    assert para.section_path == ["Introduction"]
    assert para.depth == 1

def test_nested_headings_hierarchy(hierarchy_instance):

    elements = [
        make_elem("h1", "section_header", "Chapter 1", level=1),
        make_elem("h2", "section_header", "Background", level=2),
        make_elem("p1", "paragraph", "Some text"),
        make_elem("h1_top", "section_header", "Top", level=1),
        make_elem("h2_mid", "section_header", "Mid", level=2),
        make_elem("h3_deep", "section_header", "Deep", level=3)
    ]

    nodes = hierarchy_instance.reconstruct_hierarchy(elements)

    h1 = next(n for n in nodes if n.element.id == "h1")
    h2 = next(n for n in nodes if n.element.id == "h2")
    p = next(n for n in nodes if n.element.id == "p1")

    assert h2.parent_id == "h1"
    assert p.parent_id == "h2"

    assert p.section_path == ["Chapter 1", "Background"]
    assert p.depth == 2

def test_sibling_heading_resets_stack(hierarchy_instance):

    elements = [
        make_elem("h1", "section_header", "Chapter 1", level=1),
        make_elem("h2a", "section_header", "Background", level=2),
        make_elem("p1", "paragraph", "Some text"),
        make_elem("h2b", "section_header", "Deep", level=2)
    ]

    nodes = hierarchy_instance.reconstruct_hierarchy(elements)

    h1 = next(n for n in nodes if n.element.id == "h1")
    h2a = next(n for n in nodes if n.element.id == "h2a")
    h2b = next(n for n in nodes if n.element.id == "h2b")

    assert h2a.parent_id == "h1"
    assert h2b.parent_id == "h1"

    assert h2b.section_path == ["Chapter 1"]

def test_paragraph_before_heading(hierarchy_instance):

    elements = [
        make_elem("p1", "paragraph", "Lonely text"),
        make_elem("h1", "heading", "Start"),
    ]

    nodes = hierarchy_instance.reconstruct_hierarchy(elements)

    para, heading = nodes

    assert para.parent_id is None
    assert para.section_path == []
    assert para.depth == 0

    assert heading.parent_id is None

def test_no_headings(hierarchy_instance):

    elements = [
        make_elem("p1", "paragraph", "Text 1"),
        make_elem("p2", "paragraph", "Text 2"),
    ]

    nodes = hierarchy_instance.reconstruct_hierarchy(elements)

    for node in nodes:
        assert node.parent_id is None
        assert node.section_path == []
        assert node.depth == 0

def test_heading_level_jump(hierarchy_instance):

    elements = [
        make_elem("h1", "section_header", "Chapter 1", level=1),
        make_elem("h3", "section_header", "Deep", level=3),
        make_elem("p1", "paragraph", "Some text"),
        make_elem("h1_top", "section_header", "Top", level=1),
        make_elem("h2_mid", "section_header", "Mid", level=2),
    ]

    nodes = hierarchy_instance.reconstruct_hierarchy(elements)

    h1 = next(n for n in nodes if n.element.id == "h1")
    h3 = next(n for n in nodes if n.element.id == "h3")

    assert h3.parent_id == "h1"
    assert h3.section_path == ["Chapter 1"]

def test_empty_elements(hierarchy_instance):

    nodes = hierarchy_instance.reconstruct_hierarchy([])

    assert nodes == []

def test_duplicate_element_ids(hierarchy_instance):

    elements = [
        make_elem("dup", "heading", "One"),
        make_elem("dup", "paragraph", "Two"),
    ]

    nodes = hierarchy_instance.reconstruct_hierarchy(elements)

    # Behavior is undefined but should not crash
    assert len(nodes) == 2

