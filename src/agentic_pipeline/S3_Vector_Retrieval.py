import ollama
import json
import boto3
from FlagEmbedding import FlagReranker
from agentic_pipeline.State import SubgraphState

class S3_Vector_Retrieval_Reranker:
    def __init__(self):
        self.s3vectors = boto3.client('s3vectors', region_name='us-east-1')
        self.s3_bucket = "climate-feat-vector"
        self.reranker = FlagReranker("BAAI/bge-reranker-large")

    def orchestrate_retrieval(self) -> SubgraphState:
        def node(state: SubgraphState):

            query = "CAISO planning assumptions"
            raw_docs = self.retrieve(query)

            #reranked_results = self.rerank(raw_docs,query)
            top_k = sorted(raw_docs, key=lambda x: x["distance"])[:5]

            return {"retrieved_docs": top_k}
        return node

    def retrieve(self,query):
        embedded_query = ollama.embed(model='jina/jina-embeddings-v2-base-en',
                     input=query).embeddings[0]

        s3_excerpts = self.s3vectors.query_vectors(
            vectorBucketName="climate-feat-vector",
            indexName="climate-feat-vec-index",
            queryVector={"float32": embedded_query},
            topK=10,
            returnDistance=True,
            returnMetadata=True
        )
        print(s3_excerpts)
        docs = []
        keys = []
        for vec in s3_excerpts["vectors"]:
            docs.append({
                "text": vec["metadata"].get("doc_id"),  # placeholder
                "distance": vec["distance"],
                "metadata": vec["metadata"]
            })
            keys.append(vec["key"])
        print(keys)
        # raw_s3_vectors = self.s3vectors.get_vectors(
        #                     vectorBucketName="climate-feat-vector",
        #                     indexName="climate-feat-vec-index",
        #                     keys=keys,
        #                     returnData=True,
        #                     returnMetadata=True
        # )
        return docs

    def rerank(self,raw_docs,query):

        pairs = [[query, doc["text"]] for doc in raw_docs]
        scores = self.reranker.compute_score(pairs)

        reranked = sorted(zip(scores, raw_docs), key=lambda x: x[0], reverse=True)
        top_k_docs = reranked[:5]
        return top_k_docs

if __name__ == "__main__":
    retriever = S3_Vector_Retrieval_Reranker()
    node_fn = retriever.orchestrate_retrieval()
    result = node_fn({"retrieved_docs": None})
    print(result)