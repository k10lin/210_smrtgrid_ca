import hashlib

from agentic_pipeline.Bedrock_Utils import bedrock_converse, bedrock_invoke
import re
from collections import defaultdict

import boto3

import json
from agentic_pipeline.State import ParentState
from pydantic import BaseModel
from agentic_pipeline.Cache import PipelineCache

class SubQuery(BaseModel):
    question: str
    query_type: str

class DecomposedQuery(BaseModel):
    decomposed_query: str

class Query_Decomposition:
    def __init__(self, cache: PipelineCache):
        self.decomposed_queries = defaultdict(list)
        self.cls_decomposed_queries = defaultdict(list)

        self.claude_bdrck = boto3.client("bedrock", region_name="us-east-1")
        self.claude_rt_bdrck = boto3.client("bedrock-runtime", region_name="us-east-1")
        self.model_id = "global.anthropic.claude-sonnet-4-6"
        self.cache = cache
    def decompose_and_classify_query(self):
        def node(state: ParentState):
            query = state["input"]["query"]
            cache_key = hashlib.sha256(query.encode()).hexdigest()
            cached = self.cache.get_query(cache_key)
            if cached:
                print(f"Cache hit for query: {query}")
                return {
                    "decomposed_input": {
                        "input": {"input": query},
                        "new_output": cached
                    }
                }

            qd_prompt = self.generate_decomp_prompt()
            qd_response = self.generate_decomp_response(qd_prompt, query)
            print(qd_response)

            self.cache.set_query(cache_key, qd_response)

            return {
                "decomposed_input": {
                    "input": {"input": query},
                    "new_output": qd_response
                }
            }

        return node

    def parse_sub_queries(self,text):
        brace_match = re.search(r'\{.*\}', text, re.DOTALL)
        if not brace_match:
            return None
        raw = brace_match.group(0)
        raw = re.sub(r'<begin_of_query>', '', raw)
        raw = re.sub(r'<end_of_query>', '', raw)
        raw = re.sub(r'(?<!["\w])(Sub_Query_\d+)(?!\w)', r'"\1"', raw)

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
        pairs = re.findall(
            r'"Sub_Query_(\d+)"\s*:\s*"(.*?)"(?=\s*[,}])',
            raw,
            re.DOTALL
        )
        if pairs:
            return {f"Sub_Query_{k}": v.strip() for k, v in pairs}

        return None

    def generate_decomp_response(self,prompt,query):

        response = bedrock_converse(self.claude_rt_bdrck,
            modelId=self.model_id ,
            system=[{"text": prompt}],
            messages=[
                {"role": "user", "content": [{"text": query}]}
            ],
            inferenceConfig={"maxTokens": 20000},
            additionalModelRequestFields={
                "thinking": {
                    "type": "enabled",
                    "budget_tokens": 8000
                }
            }
        )

        result = None
        for block in response["output"]["message"]["content"]:
            if "text" in block and "Sub_Query" in block["text"]:
                result = self.parse_sub_queries(block["text"])
                if result:
                    break

        return result

    def generate_cls_response(self,prompt,query):
        schema = SubQuery.model_json_schema()
        response = bedrock_converse(self.claude_rt_bdrck,
            modelId=self.model_id ,
            system=[{"text": prompt}],
            messages=[
                {"role": "user", "content": [{"text": query}]}
            ],
            inferenceConfig={"maxTokens": 512, "temperature": 0.0},
            toolConfig={
                "tools": [{
                    "toolSpec": {
                        "name": "query_sub_classification",
                        "description": "Classify a query into sub-categories",
                        "inputSchema": {"json": schema},
                    }
                }],
                "toolChoice": {"tool": {"name": "query_sub_classification"}}
            }
        )
        result = response["output"]["message"]["content"][0]["toolUse"]["input"]

        return result

    def generate_decomp_prompt(self):

        decomp_prompt = (
            """ You are an expert in search intent analysis living in California.
            <task>
            Please complete the following tasks:
    
            Analyze Core Needs: Extract the primary objective and any implicit requirements of the original query.
            Design Search Sub-Queries: Decompose the original query into between three and ten independent sub-queries, 
            each targeting a single information need (county, topic, or other entity).
            Perform the decomposition according to the following requirements:
    
            Decomposition Requirements
            Single Focus: Each sub-query must address one clear information point; avoid combining multiple entities (like counties) or topics.
            Concise Clarity: Use direct, declarative sentences; avoid complex or compound sentences.
            Independent Retrievability: Sub-queries should be mutually independent with minimal overlap; if ambiguity exists, split into separate sub-queries.
            Quantity Constraint: Produce at least three and not more than ten sub-queries.
            The most available granular information is at the county level, do not decompose county level information any further.
            COUNTERFACTUAL questions ('what would have happened if', 'how would X have changed if') must be preserved as a single sub-query in their original form. 
            Generate supporting data sub-queries separately alongside it. Do not merge a counterfactual with its data dependencies into one sub-query.
            "Time period handling rules:\n"
            "- For trend, year-over-year, or change queries: decompose into one subquery per year "
            "  (e.g. 2018, 2019, 2020 as separate subqueries)\n"
            "- For correlation, total, aggregate, or comparison queries: use the full date range "
            "  in a single subquery (e.g. '2018 to 2020')\n"
            "- Never drop the time period from any subquery\n"
            "- Always inherit the geography from the original question\n"
            " Daily load demand can be used as a proxy for load forecasting accuracy when time period is prior to 2024.\n"
            </task>
            <output_format>
            After reasoning, output your final answer as valid JSON with double-quoted keys and values, 
            with no additional text, no tags outside the JSON:
            {Sub_Query_1: "<begin_of_query>...<end_of_query>",Sub_Query_2: "<begin_of_query>...<end_of_query>"...Sub_Query_n: "<begin_of_query>...<end_of_query>}"
            </output_format>
            """
        )
        return decomp_prompt