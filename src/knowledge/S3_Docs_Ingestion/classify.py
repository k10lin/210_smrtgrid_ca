from parse import NormalizedElement

class Classify:

    def __init__(self):
        self.skip_sections = {'acknowledgements', 'bibliography', 'appendix', 'references',
                              'glossary', 'abbreviations', 'index', 'table of contents', 'acronyms'}

    # def main(self):
    #     hch = hierarchy()
    #     hch.main()
    #     self.classify_elements(hch.reconstructed)

    def classify_elements(self,elements):
        classified_elements = []
        for node in elements:
            role = self.determine_role(node.element,node.section_path)
            role_metadata = {**node.element.metadata, 'role': role}
            updated_element = NormalizedElement(
                id=node.element.id,
                type=node.element.type,
                text=node.element.text,
                page_start=node.element.page_start,
                page_end=node.element.page_end,
                other_index=node.element.other_index,
                metadata=role_metadata,
            )
            node.element = updated_element
            classified_elements.append(node)
        return classified_elements

    def determine_role(self,element,section_path):
        path = [s.lower() for s in section_path]

        if any(skip in p for p in path for skip in self.skip_sections):
            return 'boilerplate'
        if element.type in {'section_header','title'}:
            return 'heading'
        if element.type == 'table':
            return 'data_table'
        if element.type == 'figure':
            return 'figure'

        if element.type == 'text':
            text = element.text.lower()
            if len(element.text) < 120 and text.startswith(('figure', 'fig.', 'table', 'source:','note:')):
                return 'caption'
            if element.text != "":
                return 'prose'

        return 'other'

if __name__ == '__main__':
    cls = Classify()
    cls.main()