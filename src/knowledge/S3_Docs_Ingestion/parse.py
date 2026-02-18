import docling
from docling.document_converter import DocumentConverter
from dataclasses import dataclass,field
from typing import Dict

from docling_core.types.doc import TextItem, PictureItem, TableItem

class Parse():
    #def __init__(self):
        # self.pdf_file = ('/Users/vishnugorur/PycharmProjects/pythonProject/'
        #                  '210_cap/src/knowledge/S3_Docs/2024-summer-loads-and-resources-assessment.pdf')

    # def main(self):
    #     root_dir = '/Users/vishnugorur/PycharmProjects/pythonProject/'
    #     file = '210_cap/src/knowledge/S3_Docs/2024-summer-loads-and-resources-assessment.pdf'
    #     file_path = root_dir + file
    #     elements = self.parse_file(file_path)
    #     print(elements)

    def parse_file(self,file_path):
        converter = DocumentConverter()
        doc = converter.convert(file_path).document
        elements = []
        for idx, (item,level) in enumerate(doc.iterate_items()):
            # Convert to normalizedElement
            if isinstance(item,TextItem):
                element_type = item.label.value if hasattr(item.label, 'value') else 'paragraph'
                text = item.text
            elif isinstance(item,PictureItem):
                element_type = 'figure'
                text = ''
            elif(hasattr(item, "data")
                    and isinstance(getattr(item.data, "num_rows", None), int)
                    and isinstance(getattr(item.data, "num_cols", None), int)):
                element_type = 'table'
                text = ''
                tab_metadata = {
                    'table':{
                        "num_rows": item.data.num_rows,
                        "num_cols": item.data.num_cols
                    }
                }

            else:
                element_type = 'other'
                text = getattr(item, 'text', '')

            page_start = -1
            page_end = -1
            if hasattr(item,'prov') and item.prov:
                page_numbers = [p.page_no for p in item.prov]
                page_start = min(page_numbers)
                page_end = max(page_numbers)

            item_id = str(item.self_ref) if hasattr(item,'self_ref') else str(idx)

            if element_type == 'table':
                element = NormalizedElement(
                    id=item_id,
                    type=element_type,
                    text=text,
                    page_start=page_start,
                    page_end=page_end,
                    other_index=idx,
                    metadata=tab_metadata
                )
            else:
                metadata = {
                    'level':level,
                    'label': str(item.label) if hasattr(item,'label') else None,
                    'content_type': item.content_layer.value if hasattr(item, 'content_layer') else None,
                    'parent_type': type(item.parent).__name__ if hasattr(item,'parent') else None
                }

                element = NormalizedElement(
                    id=item_id,
                    type=element_type,
                    text=text,
                    page_start=page_start,
                    page_end=page_end,
                    other_index=idx,
                    metadata=metadata
                )
            elements.append(element)
        return elements

@dataclass(frozen=True)
class NormalizedElement:
    id:str
    type:str
    text:str
    page_start:int
    page_end:int
    other_index:int
    metadata: Dict = field(default_factory=dict)

if __name__ == "__main__":
    parser = Parse()
    parser.main()


