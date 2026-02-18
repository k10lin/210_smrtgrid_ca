import pytest
from unittest.mock import Mock, MagicMock, patch

from knowledge.S3_Docs_Ingestion.parse import Parse, NormalizedElement
from docling_core.types.doc import TextItem, TableItem, PictureItem


@pytest.fixture
def parser():
    return Parse()

@patch('knowledge.S3_Docs_Ingestion.parse.DocumentConverter')
def test_parse_file_with_text_item_happy_path(mock_converter_class, parser):
    """Test parsing a file with a single TextItem successfully"""
    # Arrange

    # Create mock TextItem
    mock_text_item = Mock(spec=TextItem)
    mock_text_item.text = "Sample Heading"
    mock_text_item.self_ref = "text-001"
    mock_text_item.prov = [Mock(page_no=1)]
    mock_text_item.parent = Mock()

    mock_text_item.label = "heading"

    mock_text_item.content_layer = Mock()
    mock_text_item.content_layer.value = "main"

    # Setup mock converter
    mock_doc = Mock()
    mock_doc.iterate_items.return_value = [(mock_text_item, 1)]  # (item, level)

    mock_converter = Mock()
    mock_converter.convert.return_value.document = mock_doc
    mock_converter_class.return_value = mock_converter

    # Act
    elements = parser.parse_file('/fake/path.pdf')

    # Assert
    assert len(elements) == 1
    elem = elements[0]
    assert isinstance(elem, NormalizedElement)
    assert elem.id == "text-001"
    assert elem.type == "paragraph"
    assert isinstance(elem.text,str)
    assert elem.page_start == 1
    assert elem.page_end == 1
    assert elem.metadata['level'] == 1
    assert elem.metadata['label'] == "heading"
    assert elem.metadata['content_type'] == "main"
    assert elem.metadata['parent_type'] == type(mock_text_item.parent).__name__

@patch('knowledge.S3_Docs_Ingestion.parse.DocumentConverter')
def test_parse_file_with_table_item_happy_path(mock_converter_class, parser):
    """Test parsing a file with a TableItem successfully"""

    # Create mock TableItem
    mock_table_item = Mock()
    mock_table_item.data.num_rows = 5
    mock_table_item.data.num_cols = 3
    mock_table_item.prov = [Mock(page_no=2), Mock(page_no=3)]
    mock_table_item.self_ref = 'table-001'

    # Setup mock converter
    mock_converter = Mock()
    mock_doc = Mock()
    mock_doc.iterate_items.return_value = [(mock_table_item, 0)]
    mock_converter.convert.return_value.document = mock_doc
    mock_converter_class.return_value = mock_converter

    # Act
    elements = parser.parse_file('/fake/path.pdf')

    # Assert
    assert len(elements) == 1
    assert elements[0].type == 'table'
    assert elements[0].text == ''
    assert elements[0].page_start == 2
    assert elements[0].page_end == 3
    assert 'table' in elements[0].metadata
    assert elements[0].metadata['table']['num_rows'] == 5
    assert elements[0].metadata['table']['num_cols'] == 3

@patch('knowledge.S3_Docs_Ingestion.parse.DocumentConverter')
def test_parse_file_with_picture_item_happy_path(mock_converter_class, parser):
    """Test parsing a file with a PictureItem successfully"""

    # Create mock PictureItem
    mock_picture_item = Mock(spec=PictureItem)
    mock_picture_item.prov = [Mock(page_no=5)]
    mock_picture_item.self_ref = 'pic-001'

    # Setup mock converter
    mock_converter = Mock()
    mock_doc = Mock()
    mock_doc.iterate_items.return_value = [(mock_picture_item, 0)]
    mock_converter.convert.return_value.document = mock_doc
    mock_converter_class.return_value = mock_converter

    elements = parser.parse_file('/fake/path.pdf')

    # Assert
    assert len(elements) == 1
    assert elements[0].type == 'figure'
    assert elements[0].text == ''
    assert elements[0].page_start == 5

@patch('knowledge.S3_Docs_Ingestion.parse.DocumentConverter')
def test_parse_file_with_multiple_items_happy_path(mock_converter_class, parser):
    """Test parsing a file with multiple different item types"""
    # Arrange
    parse = Parse()

    # Create multiple mock items
    mock_text = Mock(spec=TextItem)
    mock_text.label = 'paragraph'
    mock_text.text = 'Some text'
    mock_text.prov = [Mock(page_no=1)]
    mock_text.self_ref = 'text-001'

    mock_table = Mock()
    mock_table.data.num_rows = 2
    mock_table.data.num_cols = 2
    mock_table.prov = [Mock(page_no=2)]
    mock_table.self_ref = 'table-001'

    # Setup mock converter
    mock_converter = Mock()
    mock_doc = Mock()
    mock_doc.iterate_items.return_value = [
        (mock_text, 0),
        (mock_table, 0)
    ]
    mock_converter.convert.return_value.document = mock_doc
    mock_converter_class.return_value = mock_converter

        # Act
    elements = parser.parse_file('/fake/path.pdf')

    # Assert
    assert len(elements) == 2
    assert elements[0].type == 'paragraph'
    assert elements[1].type == 'table'

# ========== NON-HAPPY PATH TESTS ==========

@patch('knowledge.S3_Docs_Ingestion.parse.DocumentConverter')
def test_parse_file_with_missing_prov(mock_converter_class, parser):
    """Test parsing item without prov attribute (no page information)"""

    # Create mock without prov
    mock_text_item = Mock(spec=TextItem)
    mock_text_item.label = 'paragraph'
    mock_text_item.text = 'Text without page'
    mock_text_item.prov = None  # No prov
    mock_text_item.self_ref = 'text-001'

    # Setup mock converter
    mock_converter = Mock()
    mock_doc = Mock()
    mock_doc.iterate_items.return_value = [(mock_text_item, 0)]
    mock_converter.convert.return_value.document = mock_doc
    mock_converter_class.return_value = mock_converter

    elements = parser.parse_file('/fake/path.pdf')

    # Assert
    assert len(elements) == 1
    assert elements[0].page_start == -1
    assert elements[0].page_end == -1

@patch('knowledge.S3_Docs_Ingestion.parse.DocumentConverter')
def test_parse_file_with_missing_self_ref(mock_converter_class, parser):
    """Test parsing item without self_ref attribute"""

    # Create mock without self_ref
    mock_text_item = Mock(spec=[])  # Empty spec
    mock_text_item.label = 'paragraph'
    mock_text_item.text = 'Text without ref'
    mock_text_item.prov = [Mock(page_no=1)]
    # No self_ref attribute

    # Setup mock converter
    mock_converter = Mock()
    mock_doc = Mock()
    mock_doc.iterate_items.return_value = [(mock_text_item, 0)]
    mock_converter.convert.return_value.document = mock_doc
    mock_converter_class.return_value = mock_converter

    elements = parser.parse_file('/fake/path.pdf')

    # Assert
    assert len(elements) == 1
    assert elements[0].id == '0'  # Should use index

@patch('knowledge.S3_Docs_Ingestion.parse.DocumentConverter')
def test_parse_file_with_unknown_item_type(mock_converter_class, parser):
    """Test parsing item that doesn't match any known type"""

    # Create mock unknown item
    mock_unknown_item = Mock()
    mock_unknown_item.text = 'Unknown type text'
    mock_unknown_item.prov = [Mock(page_no=3)]
    mock_unknown_item.self_ref = 'unknown-001'

    # Setup mock converter
    mock_converter = Mock()
    mock_doc = Mock()
    mock_doc.iterate_items.return_value = [(mock_unknown_item, 0)]
    mock_converter.convert.return_value.document = mock_doc
    mock_converter_class.return_value = mock_converter


    elements = parser.parse_file('/fake/path.pdf')

    # Assert
    assert len(elements) == 1
    assert elements[0].type == 'other'
    assert elements[0].text == 'Unknown type text'

@patch('knowledge.S3_Docs_Ingestion.parse.DocumentConverter')
def test_parse_file_with_empty_document(mock_converter_class, parser):
    """Test parsing an empty document with no items"""
    # Arrange
    parse = Parse()

    # Setup mock converter with empty document
    mock_converter = Mock()
    mock_doc = Mock()
    mock_doc.iterate_items.return_value = []  # No items
    mock_converter.convert.return_value.document = mock_doc
    mock_converter_class.return_value = mock_converter

    # Act
    elements = parse.parse_file('/fake/path.pdf')

    # Assert
    assert len(elements) == 0