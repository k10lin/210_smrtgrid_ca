from parse import NormalizedElement
from dataclasses import dataclass, field
from typing import List

@dataclass
class Hierarchy_Node:
    element:NormalizedElement
    parent_id:str = None
    children_ids:List[str] = field(default_factory=list)
    section_path:List[str] = field(default_factory=list)
    depth:int = 0

class Ing_Hierarchy():
    def __init__(self):
        self.heading_types = {'section_header','title','subtitle', 'heading'}
        #self.reconstructed = None

    # def main(self):
    #     root_dir = '/Users/vishnugorur/PycharmProjects/pythonProject/'
    #     file = '210_cap/src/knowledge/S3_Docs/2024-summer-loads-and-resources-assessment.pdf'
    #     file_path = root_dir + file
    #     parse = Parse()
    #     normalized_elements = parse.parse_file(file_path)
    #     self.reconstructed = self.reconstruct_hierarchy(normalized_elements)

    def normalize_hierarchy(self,elements):
        nodes = {}
        result = []
        section_stack = []
        for element in elements:
            level = self.get_heading_lvl(element)
            if level is not None:
                while section_stack and section_stack[-1][0] >= level:
                    section_stack.pop()

                section_path = [nodes[id].element.text for idx,id in section_stack]
                parent_id = section_stack[-1][1] if section_stack else None

                node = Hierarchy_Node(
                    element=element,
                    parent_id=parent_id,
                    section_path=section_path,
                    depth=len(section_path)
                )
                nodes[element.id] = node
                result.append(node)
                if parent_id and parent_id in nodes:
                    nodes[parent_id].children_ids.append(element.id)
                section_stack.append((level,element.id))
            else:
                section_path = [nodes[id].element.text for idx, id in section_stack]
                parent_id = section_stack[-1][1] if section_stack else None
                node = Hierarchy_Node(
                    element=element,
                    parent_id=parent_id,
                    section_path=section_path,
                    depth=len(section_path)
                )
                nodes[element.id] = node
                result.append(node)
                if parent_id and parent_id in nodes:
                    nodes[parent_id].children_ids.append(element.id)
        return result

    def get_heading_lvl(self,element):
        label = element.metadata.get('label', '')
        if element.type == 'title' or 'title' in label.lower():
            return 0
        if element.type == 'section_header' or 'section header' in label.lower():
            return int(element.metadata.get('level', 1))
        if element.type == 'heading':
            return 1

        return None

if __name__ == '__main__':
    hch = Ing_Hierarchy()
    hch.main()