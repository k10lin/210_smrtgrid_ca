from parse import Parse
from Ing_hierarchy import Ing_Hierarchy
from classify import Classify
from chunk import Chunk
from embed import Embed
from S3_Vector_Upload import S3_Vector_Connector
import os
from dataclasses import dataclass
from pathlib import Path
import json
import gc

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
@dataclass(frozen=True)
class DocumentContext:
    doc_id: str
    pipeline_version: str

class S3DocsIngestionPipeline:
    def __init__(self,
                 parser: Parse,
                 hierarcher: Ing_Hierarchy,
                 classifier: Classify,
                 chunker: Chunk,
                 embedder: Embed,
                 uploader: S3_Vector_Connector,
                 ):
        self.parser = parser
        self.hierarcher = hierarcher
        self.classifier = classifier
        self.chunker = chunker
        self.embedder = embedder
        self.uploader = uploader
        self.pipeline_version = 1

        self.OUTPUT_DIR_PHASE_I = Path("/Users/vishnugorur/PycharmProjects/pythonProject/210_cap/src/knowledge/Parsed_S3_Doc_Chunks")
        self.OUTPUT_DIR_PHASE_I.mkdir(exist_ok=True)

        self.OUTPUT_DIR_PHASE_II = Path("/Users/vishnugorur/PycharmProjects/pythonProject/210_cap/src/knowledge/Embedded_S3_Doc_Chunks")
        self.OUTPUT_DIR_PHASE_II.mkdir(exist_ok=True)

    def main(self):
        #self.run_pipeline_phase1()
        #self.run_pipeline_phase2()
        self.run_pipeline_phase3()

    def run_pipeline_phase1(self):
        pdf_files = self.extract_files()
        for file in pdf_files:
            out_path = self.OUTPUT_DIR_PHASE_I / f'{file[1][:file[1].index(".pdf")]}.json'
            parsed_chunks = self.pipeline_phase_1(file)
            if parsed_chunks:
                with open(out_path, "w") as f:
                    json.dump(parsed_chunks, f)
                print(f'Written {file[1]}')
            else:
                print(f'No chunks extracted for {file[1]}')

            if parsed_chunks is not None:
                del parsed_chunks
                gc.collect()

    def run_pipeline_phase2(self):
        for json_file in self.OUTPUT_DIR_PHASE_I.glob("*.json"):
            file_name = json_file.stem
            chunks = json.load(open(json_file))
            out_path = self.OUTPUT_DIR_PHASE_II / f'{file_name}.json'
            embedded_vectors = self.pipeline_phase_2(chunks,file_name)
            if embedded_vectors:
                with open(out_path, "w") as f:
                    json.dump(embedded_vectors, f)
                print(f'Written {file_name}')
            else:
                print(f'No embedded vectors generated for {file_name}')

    def run_pipeline_phase3(self):
        for json_file in self.OUTPUT_DIR_PHASE_II.glob("*.json"):
            with open(json_file, 'r') as f:
                print(f'Reading {json_file.stem}')
                payload = json.load(f)
            self.pipeline_phase_3(payload)


    def extract_files(self):
        src_dir = '/Users/vishnugorur/PycharmProjects/pythonProject/210_cap/src/knowledge/S3_Docs_FAILED'
        files = []
        for file in os.listdir(src_dir):
            full_path = os.path.join(src_dir, file)
            if os.path.isfile(full_path) and file.lower().endswith(".pdf"):
                files.append((full_path,file))
        return files

    def validate_chunks(self,chunks):
        for section_id,section_texts in chunks.items():
            for text_item in section_texts:
                text = text_item['text']
                text_item['text'] = text.replace("\ufffd", "")
        return chunks

    def pipeline_phase_1(self,pdf_file):
        elements = self.parser.parse_file(pdf_file[0])
        print('========Parsed file========')
        elements = self.hierarcher.normalize_hierarchy(elements)
        print('========Normalized hierarchy========')
        elements = self.classifier.classify_elements(elements)
        print('========Classify elements========')
        chunks = self.chunker.chunk_elements(elements)
        print('========Chunked text========')
        chunks = self.validate_chunks(chunks)
        return chunks


    def pipeline_phase_2(self,chunks,pdf_file):
        context = DocumentContext(
            doc_id=str(pdf_file),
            pipeline_version=self.pipeline_version
        )

        embeddings = self.embedder.prepare_and_embed_payloads(chunks,context)
        print('========Embedded elements========')
        return embeddings

    def pipeline_phase_3(self,embeddings):
        self.uploader.upload_chunks(embeddings)
        #self.uploader.verify_chunks()
if __name__ == '__main__':
    vec_pipeline = S3DocsIngestionPipeline(Parse(), Ing_Hierarchy(), Classify(), Chunk(), Embed(), S3_Vector_Connector())
    vec_pipeline.main()

