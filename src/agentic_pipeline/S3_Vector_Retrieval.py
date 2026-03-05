import ollama
import json
import boto3
from FlagEmbedding import FlagReranker
from agentic_pipeline.State import ExpSubgraphState


class S3_Vector_Retrieval_Reranker:
    def __init__(self):
        self.s3vectors = boto3.client('s3vectors', region_name='us-east-1')
        self.s3_bucket = "climate-feat-vector"
        self.reranker = FlagReranker("BAAI/bge-reranker-large")
        self.dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
        self.text_db = self.dynamodb.Table('Text_Chunks')

    def orchestrate_retrieval(self) -> ExpSubgraphState:
        def node(state: ExpSubgraphState):
            results = state.get("subquery_results", [])
            s3vec_queries = [
                res for res in results
                if res["plan"][-1].get("operator", []) in ("document_lookup","concept retrieval")
            ]
            if not s3vec_queries:
                return {}

            tool_results = {}
            sources = []
            citations = []
            for item in s3vec_queries:
                s3vec_query = item["subquery"]
                raw_docs = self.retrieve(s3vec_query)
                reranked_results = self.rerank(raw_docs,s3vec_query)
                tool_results[s3vec_query] = reranked_results

            for topk_res in tool_results.values():
                for score, doc in topk_res:
                    doc_id = doc['metadata']['doc_id']
                    doc_pg_start = doc['metadata']['page_start']
                    doc_pg_end = doc['metadata']['page_end']
                    sources.append(doc_id)
                    citations.append(f"{doc_id}, pg. {doc_pg_start}-{doc_pg_end}")

            return {
                "tools": {
                    "tool_results": tool_results,
                    "tools_called": ["s3_vector_retrieval"]
                },
                "provenance": {
                    "sources":sources,
                    "citations":citations
                }
            }
        return node

    def retrieve(self,query):
        embedded_query = ollama.embed(model='jina/jina-embeddings-v2-base-en',
                     input=query).embeddings[0]

        s3_excerpts = self.s3vectors.query_vectors(
            vectorBucketName="climate-feat-vector",
            indexName="climate-feat-vec-index",
            queryVector={"float32": embedded_query},
            topK=50,
            returnDistance=True,
            returnMetadata=True
        )
        docs = []
        for vec in s3_excerpts["vectors"]:
            docs.append({
                "text": self.retrieve_text_chunk(vec['key']),  # placeholder
                "distance": vec["distance"],
                "metadata": vec["metadata"]
            })

        return docs

    def retrieve_text_chunk(self,key):
        return self.text_db.get_item(Key={'key': key})['Item']['text']

    def rerank(self,raw_docs,query):

        pairs = [[query, doc["text"]] for doc in raw_docs]
        scores = self.reranker.compute_score(pairs)

        reranked = sorted(zip(scores, raw_docs), key=lambda x: x[1]["distance"], reverse=True)
        top_k_docs = reranked[:5]
        return top_k_docs

if __name__ == "__main__":
    retriever = S3_Vector_Retrieval_Reranker()
    node_fn = retriever.orchestrate_retrieval()
    result = node_fn({"retrieved_docs": None})
    print(result)
