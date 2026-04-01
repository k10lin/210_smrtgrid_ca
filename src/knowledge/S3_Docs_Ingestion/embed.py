from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoTokenizer
import boto3
from boto3.dynamodb.conditions import Key

class Embed:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            'jinaai/jina-embeddings-v2-base-en',
            trust_remote_code=True
        )
        self.base_embeddings = HuggingFaceEmbeddings(
            model_name="jinaai/jina-embeddings-v2-base-en"
        )
        self.dynamodb = boto3.resource('dynamodb', region_name='us-east-1')

        self.text_db = None

    def prepare_and_embed_payloads(self,chunks,context):
        embedding_payloads = self.prepare_payloads(chunks,context)
        self.store_text_db(embedding_payloads)
        #self.verify_text_db(key)
        vectors = self.embed_payload(embedding_payloads)
        return vectors

    def prepare_payloads(self, chunks,context):
        embedding_payloads = []
        for section_id,section_texts in chunks.items():
            for text_item in section_texts:
                text = text_item['text']
                tokens = self.tokenizer.encode(text, add_special_tokens=False)
                for cr in text_item['chunk_ranges']:
                    chunk_tokens = tokens[cr['chunk_start']:cr['chunk_end']]
                    chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
                    payload ={
                        'embedded_text': chunk_text,
                        'metadata': {
                            "chunk_id": cr['chunk_id'],
                            "source_element_id": text_item['source_id'],
                            "parent_section_id": section_id,
                            "doc_id": context.doc_id,
                            "section_path": text_item.get('section_path', []),
                            "role": text_item['role'],
                            "page_start": text_item['page_start'],
                            "page_end": text_item['page_end'],
                            "token_start": cr['chunk_start'],
                            "token_end": cr['chunk_end'],
                            "pipeline_version": context.pipeline_version,
                        }
                    }
                    embedding_payloads.append(payload)
        return embedding_payloads

    def store_text_db(self,payloads):
        self.text_db = self.dynamodb.Table('Text_Chunks')
        self.text_db.load()
        for pld in payloads:
            key = f"{pld['metadata']['doc_id']}_{pld['metadata']['chunk_id']}"
            self.text_db.put_item(Item={
                'key': key,
                'text': pld['embedded_text'],
            })
        # self.text_db.put_item(Item={
        #         'key': key,
        #         'text': payload['embedded_text']
        #      })
    def verify_text_db(self,test_key):
        print(test_key)
        print(self.text_db.get_item(Key={'key': test_key})['Item']['text'])

    def embed_payload(self,embedding_payloads):
        final_payloads = []
        for payload in embedding_payloads:
            vector = self.base_embeddings.embed_documents([payload['embedded_text']])
            key = f"{payload['metadata']['doc_id']}_{payload['metadata']['chunk_id']}"
            clean_metadata = {k: v for k, v in payload['metadata'].items() if v != []}
            final_payloads.append({
                'key': key,
                'data': {"float32":vector[0]},
                'metadata': clean_metadata
            })
        return final_payloads

if __name__ == '__main__':
    emb = Embed()
    emb.main()