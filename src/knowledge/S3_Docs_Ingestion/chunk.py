from collections import defaultdict
from transformers import AutoTokenizer

class Chunk:
    def __init__(self):
        self.chunks = defaultdict(list)
        self.id_element_map = {}
        self.tokenizer = AutoTokenizer.from_pretrained(
            'jinaai/jina-embeddings-v2-base-en',
             trust_remote_code=True
             )

    # def main(self):
    #     cls = Classify()
    #     cls.main()
    #     self.build_id_map(cls.classified_elements)
    #     self.organize_chunks(cls.classified_elements)
    #     self.prepare_chunks_embedding()
    #     print(self.chunks)

    def chunk_elements(self, elements):
        self.chunks.clear()
        self.build_id_map(elements)
        self.organize_chunks(elements)
        self.prepare_chunks_embedding()
        return self.chunks

    def build_id_map(self, normalized_elements):
        self.id_element_map = {el.element.id:el for el in normalized_elements}

    def organize_chunks(self, elements):
        for hch_node in elements:
            for child in hch_node.children_ids:
                child_el = self.id_element_map[child]
                role = child_el.element.metadata.get('role')
                if role not in {'prose','heading'}:
                    continue
                self.chunks[hch_node.element.id].append({
                    "text":child_el.element.text,
                    "source_id": child_el.element.id,
                    "role":role,
                    "page_start": child_el.element.page_start,
                    "page_end": child_el.element.page_end
                })

    def generate_tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode_chunk(self, chunk):
        return self.tokenizer.decode(chunk, skip_special_tokens=True)

    def prepare_chunks_embedding(self):
        MAX_TOKENS = 4096
        OVERlAP_TOKENS = 256

        for section_id,section_texts in self.chunks.items():
            for text_item in section_texts:
                current_tokens = 0
                chunk_idx = 0
                text = text_item['text']
                tokens = self.generate_tokens(text)
                tokens_len = len(tokens)
                chunk_list = []
                while current_tokens < tokens_len:
                    end = min(current_tokens + MAX_TOKENS, tokens_len)

                    chunk_list.append({
                        "chunk_id":f"{text_item['source_id']}::chunk_idx_{chunk_idx}",
                        "chunk_start":current_tokens,
                        "chunk_end":end,
                    })

                    if end == tokens_len:
                        break

                    current_tokens = end - OVERlAP_TOKENS
                    chunk_idx += 1
                text_item['token_count'] = tokens_len
                text_item['chunk_ranges'] = chunk_list
                del tokens

if __name__ == '__main__':
    ch = Chunk()
    ch.main()