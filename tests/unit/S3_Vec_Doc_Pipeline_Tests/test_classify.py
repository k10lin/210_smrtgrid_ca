import pytest
from knowledge.S3_Docs_Ingestion.classify import Classify
from knowledge.S3_Docs_Ingestion.parse import NormalizedElement
from knowledge.S3_Docs_Ingestion.hierarchy import hierarchy_node

def make_node(
    *,
    id="1",
    type="text",
    text="Some text",
    section_path=None,
    metadata=None
):
    element = NormalizedElement(
        id=id,
        type=type,
        text=text,
        page_start=1,
        page_end=1,
        other_index=0,
        metadata=metadata or {}
    )

    return hierarchy_node(
        element=element,
        section_path=section_path or [],
        depth=len(section_path or [])
    )

@pytest.fixture
def classify_instance():
    return Classify()

def test_classify_heading(classify_instance):
    node = make_node(type="section_header")

    classify_instance.classify_elements([node])

    assert node.element.metadata["role"] == "heading"

def test_classify_table(classify_instance):
    node = make_node(type="table")

    classify_instance.classify_elements([node])

    assert node.element.metadata["role"] == "data_table"

def test_classify_figure(classify_instance):
    node = make_node(type="figure")

    classify_instance.classify_elements([node])

    assert node.element.metadata["role"] == "figure"

def test_classify_caption(classify_instance):
    node = make_node(
        type="text",
        text="Figure 3 shows the system architecture"
    )

    classify_instance.classify_elements([node])

    assert node.element.metadata["role"] == "caption"

def test_classify_visual_text(classify_instance):
    node = make_node(
        type="text",
        text="High-level overview"
    )

    classify_instance.classify_elements([node])

    assert node.element.metadata["role"] == "prose"

def test_classify_prose(classify_instance):
    node = make_node(
        type="text",
        text="This is a long paragraph intended to represent body prose. " * 10
    )

    classify_instance.classify_elements([node])

    assert node.element.metadata["role"] == "prose"

def test_classify_boilerplate_by_section_path(classify_instance):
    classify_instance.skip_sections = {"references", "appendix"}

    node = make_node(
        type="text",
        text="Some reference text",
        section_path=["References"]
    )

    classify_instance.classify_elements([node])

    assert node.element.metadata["role"] == "boilerplate"

def test_classify_unknown_type(classify_instance):
    node = make_node(type="unknown")

    classify_instance.classify_elements([node])

    assert node.element.metadata["role"] == "other"

def test_classify_empty_text(classify_instance):
    node = make_node(type="text", text="")

    classify_instance.classify_elements([node])

    assert node.element.metadata["role"] == "other"

def test_existing_metadata_preserved(classify_instance):
    node = make_node(
        type="text",
        text="Some prose",
        metadata={"page": 5}
    )

    classify_instance.classify_elements([node])

    meta = node.element.metadata
    assert meta["role"] == "prose"
    assert meta["page"] == 5
