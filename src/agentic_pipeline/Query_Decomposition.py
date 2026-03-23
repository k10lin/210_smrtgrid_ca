from agentic_pipeline.Bedrock_Utils import bedrock_converse, bedrock_invoke
import re
from collections import defaultdict

import boto3

import json
from agentic_pipeline.State import ParentState
import os
from pydantic import BaseModel
from typing import List, Literal, Optional
from agentic_pipeline.Cache import PipelineCache

#os.environ["OPENAI_API_KEY"] = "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"

class SubQuery(BaseModel):
    question: str
    query_type: str  # "explanatory" or "predictive"

class DecomposedQuery(BaseModel):
    decomposed_query: str

class Query_Decomposition:
    def __init__(self, cache: PipelineCache):
        self.decomposed_queries = defaultdict(list)
        self.cls_decomposed_queries = defaultdict(list)

        self.claude_bdrck = boto3.client("bedrock", region_name="us-east-1")
        self.claude_rt_bdrck = boto3.client("bedrock-runtime", region_name="us-east-1")
        self.model_id = "global.anthropic.claude-sonnet-4-6"

    def decompose_and_classify_query(self):
        def node(state: ParentState):
            query = state["input"]["query"]
            qd_prompt = self.generate_decomp_prompt()
            qd_response = self.generate_decomp_response(qd_prompt,query)

            #cls_prompt = self.generate_classification_prompt()
            #cls_prompt = self.generate_classification_prompt()

            # for idx, sub_query in qd_response.items():
            #
            #     normalized_sub_query = self.generate_canonical_response(sub_query)
            #     print(normalized_sub_query)
            #     #query_cached = PipelineCache.check_input_cache(normalized_sub_query)
            #
            #     #cls_response = self.generate_cls_response(cls_prompt, sub_query)
            #     #cls_response = self.generate_cls_response(cls_prompt, sub_query)
            #
            #     self.decomposed_queries[normalized_sub_query.classification].append(sub_query)
            # for query_type,sub_queries in self.decomposed_queries.items():
            #         for sub_query in sub_queries:
            #             #cls_response = self.generate_cls_response(cls_prompt,sub_query)
            #             self.cls_decomposed_queries["Decomposed_sub_queries"].append((sub_cls_response["question"],sub_cls_response["query_type"]))
            #      elif query_type == "PREDICTIVE":
                #     for sub_query in sub_queries:
                #         self.cls_decomposed_queries["predictive"].append(sub_query)
            print(qd_response)
            return{
                "decomposed_input":{
                    "input": {"input":query},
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


    # def generate_cls_response(self,prompt,query):
    #     schema = SubQuery.model_json_schema()
    #     response = bedrock_converse(self.claude_rt_bdrck,
    #         modelId=self.model_id ,
    #         system=[{"text": prompt}],
    #         messages=[
    #             {"role": "user", "content": [{"text": query}]}
    #         ],
    #         inferenceConfig={"maxTokens": 512, "temperature": 0.1},
    #         toolConfig={
    #             "tools": [{
    #                 "toolSpec": {
    #                     "name": "query_classification",
    #                     "description": "Classify a query into explanatory or predictive",
    #                     "inputSchema": {"json": schema},
    #                 }
    #             }],
    #             "toolChoice": {"tool": {"name": "query_classification"}}
    #         }
    #     )
    #     result = response["output"]["message"]["content"][0]["toolUse"]["input"]
    #
    #     return result

    def generate_cls_response(self,prompt,query):
        schema = SubQuery.model_json_schema()
        response = bedrock_converse(self.claude_rt_bdrck,
            modelId=self.model_id ,
            system=[{"text": prompt}],
            messages=[
                {"role": "user", "content": [{"text": query}]}
            ],
            inferenceConfig={"maxTokens": 512, "temperature": 0.1},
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
            </task>
            <output_format>
            After reasoning, output your final answer as valid JSON with double-quoted keys and values, 
            with no additional text, no tags outside the JSON:
            {Sub_Query_1: "<begin_of_query>...<end_of_query>",Sub_Query_2: "<begin_of_query>...<end_of_query>"...Sub_Query_n: "<begin_of_query>...<end_of_query>}"
            </output_format>
            """
        )
        return decomp_prompt

    # def generate_classification_prompt(self):
    #     classification_prompt = (
    #         "You are an expert question classifier and the year is 2024.\n\n"
    #         "Classify the question into exactly ONE of: EXPLANATORY or PREDICTIVE\n\n"
    #
    #         "PREDICTIVE — use ONLY if ALL of the following are true:\n"
    #         "  1. The question explicitly names a future year (2025, 2026, 2033, etc.) OR\n"
    #         "     uses unambiguous future forecast language ('will be', 'forecast for', 'projected to')\n"
    #         "  2. The answer requires running a predictive model on future unknown values for LOAD FORECASTING\n"
    #         "  3. The question cannot be answered by historical data, documents, or reports alone\n\n"
    #
    #         "EXPLANATORY — use for everything else, including:\n"
    #         "- Any question where you are uncertain\n"
    #         "- Questions mentioning 2024 or earlier\n"
    #         "- Questions about forecasting methodology or planning documents\n"
    #         "- Questions about what forecasts say or project (retrievable from documents)\n"
    #         "- Questions with future language but answerable from existing reports\n"
    #         "- Counterfactuals about past periods\n"
    #         "- Any question that could plausibly be answered without a predictive model\n\n"
    #
    #         "When in doubt → EXPLANATORY\n\n"
    #
    #         "Return JSON only: {'question': <question>, 'query_type': <EXPLANATORY or PREDICTIVE>}\n"
    #
    #     )
    #     return classification_prompt

    # def generate_classification_prompt(self):
    #     sub_classification_prompt = (
    #             "You are an expert question classifier.\n\n"
    #             "Classify the question into exactly ONE subtype:\n\n"
    #
    #             "1. Definitional: Asks for a definition, meaning, or content of a term, concept, or document.\n"
    #             "   - Triggered by: 'what is', 'what are', 'define', 'which databases', 'what sources', \n"
    #             "     'what methods', 'what criteria', 'what standards'\n"
    #             "   - Use when asking about data sources, systems, platforms, or methodologies\n"
    #             "2. Descriptive: Asks to describe, summarize, or explain patterns/trends from data. No numeric calculation.\n"
    #             "   - Also use for: 'which sources provide', 'what platforms offer', 'which databases contain'\n"
    #             "   - These are descriptive questions about systems/sources, not database lookups\n"
    #             "3. Causal: Asks about cause-effect relationships.\n"
    #             "   - Quantitative_Causal: causal relationship expressible as a numeric estimate, "
    #             "     coefficient, or chart (e.g. 'relationship between X and Y', 'impact of X on Y value').\n"
    #             "   - Qualitative_Causal: causal relationship best described in text "
    #             "     (e.g. 'effect of X on practice/method/behavior', 'how X changed Y process').\n"
    #             "   - Triggered by: 'effect of', 'relationship between', 'impact of', 'how X affects Y'.\n"
    #             "4. Comparative: Asks to compare, rank, or assess entities using qualitative or policy-based criteria.\n"
    #             "   - Use when ranking involves planning documents, frameworks, or qualitative thresholds.\n"
    #             "5. Computational: Asks for a numeric result, aggregate, or filtered metric from structured data.\n"
    #             "   - Use when ranking is purely by numeric value.\n"
    #             "   - Use when explicit calculation is required in addition to retrieval.\n"
    #             "6. Counterfactual: Asks what would happen under a hypothetical change.\n"
    #             "   - Triggered by: 'what if', 'had been', 'would have', 'if X changed'.\n"
    #             "   - Always takes priority over CAUSAL.\n\n"
    #             "7. Historical_Retrieval: Asks to ONLY retrieve specific structured/tabular data values from a database.\n"
    #             "   - Triggered by: 'retrieve the records', 'show me the values', 'list the data', 'what days', 'which dates'\n"
    #             "   - Must reference specific time periods, counties, or measurable thresholds\n"
    #             "   - Do NOT use for: questions about data sources, methods, databases, or systems\n"
    #             "   - Do NOT use for: 'which databases', 'what sources', 'which platforms'\n"
    #             "  A. The question explicitly names a historical year before and excluding 2024 (2018, 2020, 2021, etc.) OR\n"
    #             "     uses unambiguous historical language ('last X years', 'recently')\n"
    #             "8. Future_Retrieval — use ONLY if ALL of the following are true:\n"
    #             "  A. The question explicitly names a future year after and including 2024 (2024, 2026, 2033, etc.) OR\n"
    #             "     uses unambiguous future forecast language ('will be', 'forecast for', 'projected to')\n"
    #             "  B. The answer requires only future load forecasting values.\n"
    #
    #             "Priority order when rules overlap: COUNTERFACTUAL > COMPARATIVE > COMPUTATIONAL > DESCRIPTIVE > RETRIEVAL > PREDICTIVE\n"
    #         )
    #
    #     return sub_classification_prompt


