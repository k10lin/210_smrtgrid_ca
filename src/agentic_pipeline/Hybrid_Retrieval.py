import ollama
import json
import boto3
from FlagEmbedding import FlagReranker
from tomlkit import item

from agentic_pipeline.State import ExpSubgraphState
from pydantic import BaseModel

class InterpretedQuery(BaseModel):
    interpretations: list[str]

class S3_Vector_Retrieval_Reranker:
    def __init__(self):
        self.s3vectors = boto3.client('s3vectors', region_name='us-east-1')
        self.s3_bucket = "climate-feat-vector"
        self.reranker = FlagReranker("BAAI/bge-reranker-large")
        self.dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
        self.text_db = self.dynamodb.Table('Text_Chunks')
        self.claude_rt_bdrck = boto3.client("bedrock-runtime", region_name="us-east-1")

    def orchestrate_retrieval(self) -> ExpSubgraphState:
        def node(state: ExpSubgraphState):
            print("In S3 Vector Retrieval")
            results = state.get("subquery_results", [])
            s3vec_queries = [
                res for res in results
                if res.get("subquery_plan") and
                   res["subquery_plan"][-1].get("operator") in ("document_lookup", "concept_retrieval")

            ]
            if not s3vec_queries:
                print("S3_retrieval: no document lookups, passing through")
                return {}

            decomposed_tool_results = {}
            decomp_sources = []
            decomp_citations = []
            rewritten_subqueries = [item["subquery"] for item in s3vec_queries]
            interp_prompt = self.create_interpretation_prompt()
            interpreted_queries = self.generate_interpretation(interp_prompt, rewritten_subqueries)
            batched_query_embeddings = self.generate_batch_embeddings(interpreted_queries)

            for q,e in zip(interpreted_queries, batched_query_embeddings):
                raw_docs = self.retrieve(e)
                reranked_results = self.rerank(raw_docs,q)
                decomposed_tool_results[q] = reranked_results

            for topk_res in decomposed_tool_results.values():
                for score, doc in topk_res:
                    doc_id = doc['metadata']['doc_id']
                    doc_pg_start = doc['metadata']['page_start']
                    doc_pg_end = doc['metadata']['page_end']
                    decomp_sources.append(doc_id)
                    decomp_citations.append(f"{doc_id}, pg. {doc_pg_start}-{doc_pg_end}")

            og_tool_results = {}
            og_sources = []
            og_citations = []
            print("input state:", state["input"])
            print("input.input:", state["input"]["input"])
            og_query = state["input"]["input"]["input"]
            embedded_query = self.generate_batch_embeddings([og_query])[0]
            raw_docs = self.retrieve(embedded_query)
            reranked_results = self.rerank(raw_docs,og_query)
            og_tool_results[og_query] = reranked_results
            for topk_res in og_tool_results.values():
                for score, doc in topk_res:
                    doc_id = doc['metadata']['doc_id']
                    doc_pg_start = doc['metadata']['page_start']
                    doc_pg_end = doc['metadata']['page_end']
                    og_sources.append(doc_id)
                    og_citations.append(f"{doc_id}, pg. {doc_pg_start}-{doc_pg_end}")

            return {
                "tools": {
                    "tool_results": {
                        "unstructured_results": {
                            "subquery_docs": decomposed_tool_results,
                            "og_query_docs": og_tool_results
                        }
                    },
                    "tools_called": ["s3_vector_retrieval"]
                },
                "provenance": {
                    "sources":decomp_sources+og_sources,
                    "citations":decomp_citations+og_citations
                }
            }
        return node
    def create_interpretation_prompt(self):

        dense_interpretation_prompt = f"""
        <task>
        For each sub-query, write a context-rich paraphrase of 20-30 words that:
        1. Restates the query in natural language
        2. Includes related concepts or use cases
        3. Highlights implicit relationships or typical scenarios
        "You must generate exactly one interpretation per sub-query. "
        "The number of interpretations must equal the number of input sub-queries."
        </task>

        """
        return dense_interpretation_prompt

    def generate_interpretation(self, prompt, queries):
        query_text = "\n".join([f"Sub_Query_{i + 1}: {q}" for i, q in enumerate(queries)])
        model_id = "us.anthropic.claude-sonnet-4-6"
        schema = InterpretedQuery.model_json_schema()
        response = self.claude_rt_bdrck.converse(
            modelId=model_id,
            system=[{"text": prompt}],
            messages=[
                {"role": "user", "content": [{"text": query_text}]}
            ],
            inferenceConfig={"maxTokens": 2048, "temperature": 0.4},
            toolConfig={
                "tools": [{
                    "toolSpec": {
                        "name": "query_interpretation",
                        "description": "Generate a paraphrased interpretation of a query",
                        "inputSchema": {"json": schema},
                    }
                }],
                "toolChoice": {"tool": {"name": "query_interpretation"}}
            }
        )
        result = response["output"]["message"]["content"][0]["toolUse"]["input"]
        return result["interpretations"]
    def generate_batch_embeddings(self, subqueries):
        embedded_queries = ollama.embed(model='jina/jina-embeddings-v2-base-en',
                                      input=subqueries).embeddings
        return embedded_queries
    def retrieve(self,embedded_query):

        s3_excerpts = self.s3vectors.query_vectors(
            vectorBucketName="climate-feat-vector",
            indexName="climate-feat-vec-index",
            queryVector={"float32": embedded_query},
            topK=20,
            returnDistance=True,
            returnMetadata=True
        )
        docs = []
        keys = [vec['key'] for vec in s3_excerpts["vectors"]]
        texts = self.retrieve_text_chunks(keys)
        for vec in s3_excerpts["vectors"]:
            docs.append({
                "text": texts[vec['key']],
                "distance": vec["distance"],
                "metadata": vec["metadata"]
            })

        return docs

    def retrieve_text_chunks(self,keys):
        response = self.text_db.meta.client.batch_get_item(RequestItems={
            self.text_db.name: {
                'Keys': [{'key': key} for key in keys]
            }
        })
        return {
            item["key"]: item["text"]
            for item in response["Responses"][self.text_db.name]
        }

    def rerank(self,raw_docs,query):

        pairs = [[query, doc["text"]] for doc in raw_docs]
        scores = self.reranker.compute_score(pairs)

        reranked = sorted(zip(scores, raw_docs), key=lambda x: x[0], reverse=True)
        top_k_docs = reranked[:5]
        return top_k_docs
