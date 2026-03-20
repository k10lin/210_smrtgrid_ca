from agentic_pipeline.Bedrock_Utils import bedrock_converse, bedrock_invoke
import uuid

import Stemmer
import ollama
import json
import boto3

from agentic_pipeline.Cache import PipelineCache
from agentic_pipeline.State import ExpSubgraphState
from pydantic import BaseModel
import bm25s
import asyncio

class DenseInterpretedQuery(BaseModel):
    interpretations: list[str]
class SparseInterpretedQuery(BaseModel):
    interpretations: list[str]

class Hybrid_Retrieval_Reranker:
    def __init__(self,cache: PipelineCache):
        self.s3vectors = boto3.client('s3vectors', region_name='us-east-1')
        self.s3_bucket = "climate-feat-vector"
        #self.reranker = FlagReranker("BAAI/bge-reranker-large",use_fp16=True)
        self.dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
        self.text_db = self.dynamodb.Table('Text_Chunks')
        self.cache = cache
        self.claude_rt_bdrck = boto3.client("bedrock-runtime", region_name="us-east-1")

        # self.INDEX_PATH = "/Users/vishnugorur/PycharmProjects/pythonProject/210_cap/src/agentic_pipeline/bm25_index.pkl"
        # self.CORPUS_PATH = "/Users/vishnugorur/PycharmProjects/pythonProject/210_cap/src/agentic_pipeline/bm25_corpus.json"
        # self.ITEM_DUMP_PATH = "/Users/vishnugorur/PycharmProjects/pythonProject/210_cap/src/agentic_pipeline/full_item_dump.json"
        #
        # self.stemmer = Stemmer.Stemmer("english")
        #
        # self.reloaded_retriever = bm25s.BM25.load(self.INDEX_PATH, load_corpus=True)
        # with open(self.ITEM_DUMP_PATH, "r") as f:
        #     self.corpus = json.load(f)

        self.reranker_lock = asyncio.Lock()

    async def retrieve_single_query(self, orig_query, sparse_query, dense_query, embedding, sem):
        async with sem:
            loop = asyncio.get_event_loop()
            bm25_task = loop.run_in_executor(None, self.sparse_retrieval, sparse_query)
            dense_cached = loop.run_in_executor(None, self.cache.get_dense_int, embedding)

            bm25_results, dense_cached = await asyncio.gather(bm25_task, dense_cached)
            if dense_cached: # Dense interpretation rewrite is cached
                print("Dense interpretation rewrite is cached")
                keys = dense_cached['metadata']['dynamo_keys']
                raw_docs = await loop.run_in_executor(None, self.dense_retrieval_key, keys)

            else: # Dense interpretation rewrite is not cached
                print("Dense interpretation rewrite is not cached")
                raw_docs, cache_item = await loop.run_in_executor(None, self.dense_retrieval_std, embedding, True)
                loop.run_in_executor(None, self.cache.set_dense_int, cache_item)

        async with self.reranker_lock:
            loop = asyncio.get_event_loop()
            reranked_results = await loop.run_in_executor(
                None, self.rerank, raw_docs, dense_query
            )
        dense_results = [
            {
                "id": doc["metadata"]["doc_id"],
                "text": doc["text"],
                "score": float(score),
                "rank": rank + 1,
                "metadata": doc["metadata"]
            }
            for rank, (score, doc) in enumerate(reranked_results)
        ]
        return orig_query, self.reciprocal_rank_fusion(bm25_results, dense_results)

    async def retrieve_og_query(self, og_query, og_embedding, sem):
        async with sem:
            loop = asyncio.get_event_loop()
            raw_docs = await loop.run_in_executor(None, self.dense_retrieval_std, og_embedding, False)
        async with self.reranker_lock:
            loop = asyncio.get_event_loop()
            reranked_results = await loop.run_in_executor(
                None, self.rerank, raw_docs, og_query
            )
        return og_query, [
            {
                "id": doc["metadata"]["doc_id"],
                "text": doc["text"],
                "score": float(score),
                "rank": rank + 1,
                "metadata": doc["metadata"]
            }
            for rank, (score, doc) in enumerate(reranked_results)
        ]

    async def run_all_retrievals(self, rewritten_subqueries, sparse_interpreted_queries, dense_interpreted_queries,
                                 batched_query_embeddings, og_query, og_embedding):
        sem = asyncio.Semaphore(11)
        subquery_tasks = [
            self.retrieve_single_query(orig, sparse, dense, emb, sem)
            for orig, sparse, dense, emb in zip(
                rewritten_subqueries, sparse_interpreted_queries,
                dense_interpreted_queries, batched_query_embeddings
            )
        ]
        og_task = self.retrieve_og_query(og_query, og_embedding, sem)
        all_results = await asyncio.gather(*subquery_tasks,og_task,return_exceptions=True)
        for i, result in enumerate(all_results):
            if isinstance(result, Exception):
                print(f"Task {i} failed: {type(result).__name__}: {result}")
                raise result
        subquery_results = all_results[:-1]
        og_result = all_results[-1]
        return subquery_results, og_result

    def orchestrate_retrieval(self) -> ExpSubgraphState:
        async def node(state: ExpSubgraphState):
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
            og_query = state["input"]["input"]["input"]
            rewritten_subqueries = [item["subquery"] for item in s3vec_queries]
            sparse_interp_prompt = self.create_sparse_interpretation_prompt()
            dense_interp_prompt = self.create_dense_interpretation_prompt()
            sparse_interpreted_queries = self.generate_sparse_interpretation(sparse_interp_prompt, rewritten_subqueries)
            dense_interpreted_queries = self.generate_dense_interpretation(dense_interp_prompt, rewritten_subqueries)

            all_embeddings = self.generate_batch_embeddings(dense_interpreted_queries + [og_query])
            batched_query_embeddings = all_embeddings[:-1]
            og_embedding = all_embeddings[-1]

            subquery_results, og_result = await self.run_all_retrievals(rewritten_subqueries, sparse_interpreted_queries,
                                                        dense_interpreted_queries, batched_query_embeddings, og_query,
                                                        og_embedding)

            for item in subquery_results:
                orig_query, fused = item
                decomposed_tool_results[orig_query] = fused

            og_query_key, og_results_list = og_result
            og_tool_results = {og_query_key: og_results_list}
            og_sources = []
            og_citations = []
            for topk_res in decomposed_tool_results.values():
                for doc in topk_res:
                    doc_id = doc['metadata']['doc_id']
                    doc_pg_start = doc['metadata'].get('page_start','')
                    doc_pg_end = doc['metadata'].get('page_end','')
                    decomp_sources.append(doc_id)
                    if doc_pg_start and doc_pg_end:
                        decomp_citations.append(f"{doc_id}, pg. {doc_pg_start}-{doc_pg_end}")
                    else:
                        decomp_citations.append(doc_id)

            for topk_res in og_tool_results.values():
                for doc in topk_res:
                    doc_id = doc['metadata']['doc_id']
                    doc_pg_start = doc['metadata'].get('page_start', '')
                    doc_pg_end = doc['metadata'].get('page_end', '')
                    og_sources.append(doc_id)
                    if doc_pg_start and doc_pg_end:
                        og_citations.append(f"{doc_id}, pg. {doc_pg_start}-{doc_pg_end}")
                    else:
                        og_citations.append(doc_id)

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

    def create_sparse_interpretation_prompt(self):
        sparse_interpretation_prompt = """ 
        <task>
        For each Sub-Query, identify its essential information need and generate a concise yet enriched interpretation 
        to better support retrieval. Your interpretation should be guided by the following steps:
        1. Clarify the core intent: Identify the key concept or problem the sub-query addresses.
        2. Expand semantically and lexically: Include the singular and plural forms of core terms. Add common derivations
         (e.g., "-ing", "-ion", "-ed", etc.). Incorporate 3–5 close synonyms or near-synonyms to improve coverage. 
         Consider relevant domain-specific jargon or frequent phrase variants that are likely to appear in relevant documents.
        3. Consider what supporting information, alternative expressions, or formulations would help capture relevant
        content from the corpus.
        </task>
        <input_format>
        Input Format:
        Sub-queries: {intent}
        </input_format>
        <output_format>
        Output Format:
        Interp1: "<|begin_of_interp|>Concise interpretation of Sub_Query_1.<|end_of_interp|>" Interp2: "<|begin_of_interp|>Concise interpretation of Sub_Query_2.<|end_of_interp|>" ... Interpn: "<|begin_of_interp|>Concise interpretation of Sub_Query_n.<|end_of_interp|>"
        </output_format>
        Now, generate interpretations for each provided sub-query accordingly. """

        return sparse_interpretation_prompt

    def generate_sparse_interpretation(self, prompt, queries):
        query_text = "\n".join([f"Sub_Query_{i + 1}: {q}" for i, q in enumerate(queries)])
        model_id = "global.anthropic.claude-sonnet-4-6"
        schema = SparseInterpretedQuery.model_json_schema()
        response = bedrock_converse(self.claude_rt_bdrck,
            modelId=model_id,
            system=[{"text": prompt}],
            messages=[
                {"role": "user", "content": [{"text": query_text}]}
            ],
            inferenceConfig={"maxTokens": 2048, "temperature": 0.4},
            toolConfig={
                "tools": [{
                    "toolSpec": {
                        "name": "sparse_query_interpretation",
                        "description": "Generate a paraphrased interpretation of a query",
                        "inputSchema": {"json": schema},
                    }
                }],
                "toolChoice": {"tool": {"name": "sparse_query_interpretation"}}
            }
        )
        result = response["output"]["message"]["content"][0]["toolUse"]["input"]
        return result["interpretations"]

    def create_dense_interpretation_prompt(self):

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

    def generate_dense_interpretation(self, prompt, queries):
        query_text = "\n".join([f"Sub_Query_{i + 1}: {q}" for i, q in enumerate(queries)])
        model_id = "global.anthropic.claude-sonnet-4-6"
        schema = DenseInterpretedQuery.model_json_schema()
        response = bedrock_converse(self.claude_rt_bdrck,
            modelId=model_id,
            system=[{"text": prompt}],
            messages=[
                {"role": "user", "content": [{"text": query_text}]}
            ],
            inferenceConfig={"maxTokens": 2048, "temperature": 0.15},
            toolConfig={
                "tools": [{
                    "toolSpec": {
                        "name": "dense_query_interpretation",
                        "description": "Generate a paraphrased interpretation of a query",
                        "inputSchema": {"json": schema},
                    }
                }],
                "toolChoice": {"tool": {"name": "dense_query_interpretation"}}
            }
        )
        result = response["output"]["message"]["content"][0]["toolUse"]["input"]
        return result["interpretations"]

    def sparse_retrieval(self, query):
        return []
    # def sparse_retrieval(self,query):
    #     query_tokens = bm25s.tokenize(query, stemmer=self.stemmer)
    #     results, scores = self.reloaded_retriever.retrieve(query_tokens, k=10)
    #
    #     bm25_results = []
    #     for rank, (doc_idx, score) in enumerate(zip(results[0], scores[0]), start=1):
    #         item = self.corpus[int(doc_idx)]
    #         doc_key = item.get("key", str(doc_idx))
    #         bm25_results.append({
    #             "id": doc_key,
    #             "text": item.get("text", ""),
    #             "score": float(score),
    #             "rank": rank,
    #             "metadata": {
    #                 "doc_id": doc_key.split("_#/")[0],
    #                 "page_start": "",
    #                 "page_end": ""
    #             }
    #         })
    #
    #     return bm25_results

    def generate_batch_embeddings(self, subqueries):
        embedded_queries = ollama.embed(model='jina/jina-embeddings-v2-base-en',
                                      input=subqueries).embeddings
        return embedded_queries

    def dense_retrieval_key(self, keys):
        s3_excerpts = self.s3vectors.get_vectors(
            vectorBucketName="climate-feat-vector",
            indexName="climate-feat-vec-index",
            keys=keys,
            returnData=False,
            returnMetadata=True
        )

        docs = []
        texts = self.retrieve_text_chunks(keys)
        # for vec in s3_excerpts["vectors"]:
        #     docs.append({
        #         "text": texts[vec['key']],
        #         "distance": 0.0,
        #         "metadata": vec["metadata"]
        #     })
        for rank, vec in enumerate(s3_excerpts["vectors"], start=1):
            docs.append({
                "id": vec['key'],
                "text": texts[vec['key']],
                "distance": 0.0,
                "score": 1.0,
                "rank": rank,
                "metadata": vec["metadata"]
            })
        return docs
    def dense_retrieval_std(self,embedded_query, cache=True):

        s3_excerpts = self.s3vectors.query_vectors(
            vectorBucketName="climate-feat-vector",
            indexName="climate-feat-vec-index",
            topK=20,
            queryVector={"float32": embedded_query},
            returnDistance=True,
            returnMetadata=True
        )
        docs = []
        keys = [vec['key'] for vec in s3_excerpts["vectors"]]
        texts = self.retrieve_text_chunks(keys)
        # for vec in s3_excerpts["vectors"]:
        #     docs.append({
        #         "text": texts[vec['key']],
        #         "distance": vec["distance"],
        #         "metadata": vec["metadata"]
        #     })
        for rank, vec in enumerate(s3_excerpts["vectors"], start=1):
            docs.append({
                "id": vec['key'],
                "text": texts[vec['key']],
                "distance": vec.get("distance", 0.0),
                "score": float(1 - vec.get("distance", 0.0)),
                "rank": rank,
                "metadata": vec["metadata"]
            })
        # Need to update cache index in s3vec
        if cache:
            cache_item = {
                'key': str(uuid.uuid4()),
                'data': {'float32': embedded_query},
                'metadata': {'dynamo_keys': keys}
            }
            return docs, cache_item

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

    def rerank(self, raw_docs, query):
    	documents = [doc["text"] for doc in raw_docs]
    
    	response = bedrock_invoke(
        	self.claude_rt_bdrck,
        	modelId="cohere.rerank-v3-5:0",
        	body=json.dumps({
            		"api_version": 2,
           		 "query": query,
   			 "documents": documents,
           		 "top_n": 10
        	}),
        contentType="application/json",
        accept="application/json"
    	)
    
    	result = json.loads(response["body"].read())
    	return [
        	(item["relevance_score"], raw_docs[item["index"]])
        	for item in result["results"]
    	]

    #def rerank(self,raw_docs,query):
        # pairs = [doc for doc in raw_docs]
        # print(pairs)
        
	#pairs = [[query, doc["text"]] for doc in raw_docs]
        #scores = self.reranker.compute_score(pairs)

        #reranked = sorted(zip(scores, raw_docs), key=lambda x: x[0], reverse=True)
        #top_k_docs = reranked[:10]
        #return top_k_docs

    def reciprocal_rank_fusion(self,sparse_results,dense_results, k=60):
        fused_scores = {}

        for rank, doc in enumerate(sparse_results, start=1):
            doc_id = doc["id"]
            if doc_id not in fused_scores:
                fused_scores[doc_id] = {"score": 0, "doc": doc}
            fused_scores[doc_id]["score"] += 1 / (k + doc["rank"])

        for rank, doc in enumerate(dense_results, start=1):
            doc_id = doc["id"]
            if doc_id not in fused_scores:
                fused_scores[doc_id] = {"score": 0, "doc": doc}
            fused_scores[doc_id]["score"] += 1 / (k + doc["rank"])

        reranked_results = sorted(
            fused_scores.values(),
            key=lambda x: x["score"],
            reverse=True
        )

        return [item["doc"] for item in reranked_results]

# def orchestrate_retrieval(self) -> ExpSubgraphState:
    #     def node(state: ExpSubgraphState):
    #         print("In S3 Vector Retrieval")
    #         results = state.get("subquery_results", [])
    #         s3vec_queries = [
    #             res for res in results
    #             if res.get("subquery_plan") and
    #                res["subquery_plan"][-1].get("operator") in ("document_lookup", "concept_retrieval")
    #
    #         ]
    #         if not s3vec_queries:
    #             print("S3_retrieval: no document lookups, passing through")
    #             return {}
    #
    #         decomposed_tool_results = {}
    #         decomp_sources = []
    #         decomp_citations = []
    #         rewritten_subqueries = [item["subquery"] for item in s3vec_queries]
    #         sparse_interp_prompt = self.create_sparse_interpretation_prompt()
    #         dense_interp_prompt = self.create_dense_interpretation_prompt()
    #         sparse_interpreted_queries = self.generate_sparse_interpretation(sparse_interp_prompt, rewritten_subqueries)
    #         dense_interpreted_queries = self.generate_dense_interpretation(dense_interp_prompt, rewritten_subqueries)
    #         batched_query_embeddings = self.generate_batch_embeddings(dense_interpreted_queries)
    #
    #         for orig_query, sparse_query, dense_query, embedding in zip(
    #                 rewritten_subqueries, sparse_interpreted_queries,
    #                 dense_interpreted_queries, batched_query_embeddings):
    #             bm25_results = self.sparse_retrieval(sparse_query)
    #
    #             raw_docs = self.dense_retrieval(embedding)
    #             reranked_results = self.rerank(raw_docs,dense_query)
    #
    #             dense_results = [
    #                 {
    #                     "id": doc["metadata"]["doc_id"],
    #                     "text": doc["text"],
    #                     "score": float(score),
    #                     "rank": rank + 1,
    #                     "metadata": doc["metadata"]
    #                 }
    #                 for rank, (score, doc) in enumerate(reranked_results)
    #             ]
    #
    #             fused_results = self.reciprocal_rank_fusion(bm25_results, dense_results)
    #             decomposed_tool_results[orig_query] = fused_results
    #
    #         for topk_res in decomposed_tool_results.values():
    #             for doc in topk_res:
    #                 doc_id = doc['metadata']['doc_id']
    #                 doc_pg_start = doc['metadata'].get('page_start','')
    #                 doc_pg_end = doc['metadata'].get('page_end','')
    #                 decomp_sources.append(doc_id)
    #                 if doc_pg_start and doc_pg_end:
    #                     decomp_citations.append(f"{doc_id}, pg. {doc_pg_start}-{doc_pg_end}")
    #                 else:
    #                     decomp_citations.append(doc_id)
    #
    #         og_tool_results = {}
    #         og_sources = []
    #         og_citations = []
    #
    #         og_query = state["input"]["input"]["input"]
    #         embedded_query = self.generate_batch_embeddings([og_query])[0]
    #         raw_docs = self.dense_retrieval(embedded_query)
    #         reranked_results = self.rerank(raw_docs,og_query)
    #         og_results = [
    #             {
    #                 "id": doc["metadata"]["doc_id"],
    #                 "text": doc["text"],
    #                 "score": float(score),
    #                 "rank": rank + 1,
    #                 "metadata": doc["metadata"]
    #             }
    #             for rank, (score, doc) in enumerate(reranked_results)
    #         ]
    #         og_tool_results[og_query] = og_results
    #         for topk_res in og_tool_results.values():
    #             for doc in topk_res:
    #                 doc_id = doc['metadata']['doc_id']
    #                 doc_pg_start = doc['metadata'].get('page_start', '')
    #                 doc_pg_end = doc['metadata'].get('page_end', '')
    #                 og_sources.append(doc_id)
    #                 if doc_pg_start and doc_pg_end:
    #                     og_citations.append(f"{doc_id}, pg. {doc_pg_start}-{doc_pg_end}")
    #                 else:
    #                     og_citations.append(doc_id)
    #
    #         return {
    #             "tools": {
    #                 "tool_results": {
    #                     "unstructured_results": {
    #                         "subquery_docs": decomposed_tool_results,
    #                         "og_query_docs": og_tool_results
    #                     }
    #                 },
    #                 "tools_called": ["s3_vector_retrieval"]
    #             },
    #             "provenance": {
    #                 "sources":decomp_sources+og_sources,
    #                 "citations":decomp_citations+og_citations
    #             }
    #         }
    #     return node
