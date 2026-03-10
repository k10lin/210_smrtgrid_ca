import re
from collections import defaultdict

import boto3
from langchain_core.prompts import ChatPromptTemplate

import json
from ollama._client import Client
from ollama._types import Options
from openai import OpenAI
from agentic_pipeline.State import ParentState
import os
from pydantic import BaseModel
from typing import List, Literal, Optional
from enum import Enum

os.environ["OPENAI_API_KEY"] = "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"

class SubQuery(BaseModel):
    question: str
    query_type: str  # "explanatory" or "predictive"

# class ExplanatoryQuery(str, Enum):
#     DEFINITIONAL = "definitional"
#     DESCRIPTIVE = "descriptive"
#     CAUSAL = "causal"
#     COMPARATIVE = "comparative"
#     COMPUTATIONAL = "computational"
#     COUNTERFACTUAL = "counterfactual"

# class ClassifiedQuery(BaseModel):
#     question: str
#     query_type: Literal["explanatory", "predictive"]
#     explanatory_type: Optional[ExplanatoryQuery] = None

class DecomposedQuery(BaseModel):
    decomposed_query: str

class Query_Decomposition:
    def __init__(self):
        self.client = Client()
        self.decomposed_queries = defaultdict(list)
        self.cls_decomposed_queries = defaultdict(list)
        self.oai_client = OpenAI()

        self.claude_bdrck = boto3.client("bedrock", region_name="us-east-1")
        self.claude_rt_bdrck = boto3.client("bedrock-runtime", region_name="us-east-1")
    def decompose_and_classify_query(self):
        def node(state: ParentState):
            query = state["input"]["query"]
            qd_prompt = self.generate_decomp_prompt()
            qd_response = self.generate_decomp_response(qd_prompt,query)

            # output_text = qd_response.output[0].content[0].text
            # decomposed_query = json.loads(output_text)
            # self.decomposed_queries["predictive"].extend(decomposed_query["predictive"])

            # explanatory = [sq.question for sq in qd_response.subqueries if sq.query_type == "EXPLANATORY"]
            # predictive = [sq.question for sq in qd_response.subqueries if sq.query_type == "PREDICTIVE"]
            # cls_exp_text = cls_response.output[0].content[0].text
            # cls_exp_query = json.loads(cls_exp_text)

            cls_prompt = self.generate_classification_prompt()
            sub_cls_prompt = self.generate_sub_classification_prompt()
            # print(repr(qd_response["decomposed_query"]))
            # raw = qd_response["decomposed_query"]
            #fixed = re.sub(r'(\bSub_Query_\d+\b)', r'"\1"', raw)
            #parsed = json.loads(qd_response)
            #qd_response = qd_response['text'].strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip()
            # parsed = json.loads(clean)
            print(qd_response)
            #print(json.loads(qd_response['decomposed_query']))
            #qd_response = json.loads(qd_response['decomposed_query'])
            for idx, sub_query in qd_response.items():
                #cleaned_sub_query = sub_query[sub_query.index('<begin_of_query>')+len('<begin_of_query>'):sub_query.index('<end_of_query>')]
                cls_response = self.generate_cls_response(cls_prompt, sub_query)
                self.decomposed_queries[cls_response["query_type"]].append(cls_response["question"])
            for query_type,sub_queries in self.decomposed_queries.items():
                if query_type == "EXPLANATORY":
                    for sub_query in sub_queries:
                        sub_cls_response = self.generate_sub_cls_response(sub_cls_prompt,sub_query)
                        self.cls_decomposed_queries["explanatory"].append((sub_cls_response["question"],sub_cls_response["query_type"]))
                elif query_type == "PREDICTIVE":
                    for sub_query in sub_queries:
                        self.cls_decomposed_queries["predictive"].append(sub_query)
            print(self.cls_decomposed_queries)
            return{
                "decomposed_input":{
                    "input": {"input":query},
                    "new_output": self.cls_decomposed_queries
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
        model_id = "us.anthropic.claude-sonnet-4-6"
        models = self.claude_bdrck.list_foundation_models(byProvider="Anthropic")
        for m in models["modelSummaries"]:
            print(m["modelId"], m["modelLifecycle"]["status"])
        schema = DecomposedQuery.model_json_schema()
        response = self.claude_rt_bdrck.converse(
            modelId=model_id,
            system=[{"text": prompt}],
            messages=[
                {"role": "user", "content": [{"text": query}]}
            ],
            inferenceConfig={"maxTokens": 16000},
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

                # fixed = re.sub(r'(\bSub_Query_\d+\b)', r'"\1"', text)
                # if not fixed.strip().startswith("{"):
                #     fixed = "{" + fixed + "}"
                # result = json.loads(fixed)

        # toolConfig = {
        #     "tools": [{
        #         "toolSpec": {
        #             "name": "query_decomposition",
        #             "description": "Decompose a query into sub-queries",
        #             "inputSchema": {"json": schema},
        #         }
        #     }],
        #     "toolChoice": {"tool": {"name": "query_decomposition"}}
        # }
        #result = response["output"]["message"]["content"][0]["toolUse"]["input"]
        # response = self.oai_client.responses.parse(
        #                 model="gpt-5.2",
        #                 input=[
        #                     {"role": "system", "content": f"{prompt}"},
        #                     {
        #                         "role": "user",
        #                         "content": f"{query}",
        #                     },
        #                 ],
        #                 reasoning={"effort":"high"},
        #                 text_format=DecomposedQuery,
        #            )
        # result = response.output_parsed.model_dump()
        return result

    def generate_cls_response(self,prompt,query):
        model_id = "us.anthropic.claude-sonnet-4-6"
        schema = SubQuery.model_json_schema()
        response = self.claude_rt_bdrck.converse(
            modelId=model_id,
            system=[{"text": prompt}],
            messages=[
                {"role": "user", "content": [{"text": query}]}
            ],
            inferenceConfig={"maxTokens": 512, "temperature": 0.1},
            toolConfig={
                "tools": [{
                    "toolSpec": {
                        "name": "query_classification",
                        "description": "Classify a query into explanatory or predictive",
                        "inputSchema": {"json": schema},
                    }
                }],
                "toolChoice": {"tool": {"name": "query_classification"}}
            }
        )
        result = response["output"]["message"]["content"][0]["toolUse"]["input"]
        # response = self.oai_client.responses.parse(
        #                 model="gpt-5.2",
        #                 input=[
        #                     {"role": "system", "content": f"{prompt}"},
        #                     {
        #                         "role": "user",
        #                         "content": f"{query}",
        #                     },
        #                 ],
        #                 temperature=0.0,
        #                 text_format=SubQuery,
        #            )
        # result = response.output_parsed.model_dump()
        return result

    def generate_sub_cls_response(self,prompt,query):
        model_id = "us.anthropic.claude-sonnet-4-6"
        schema = SubQuery.model_json_schema()
        response = self.claude_rt_bdrck.converse(
            modelId=model_id,
            system=[{"text": prompt}],
            messages=[
                {"role": "user", "content": [{"text": query}]}
            ],
            inferenceConfig={"maxTokens": 512, "temperature": 0.1},
            toolConfig={
                "tools": [{
                    "toolSpec": {
                        "name": "query_sub_classification",
                        "description": "Classify an explanatory query into sub-categories",
                        "inputSchema": {"json": schema},
                    }
                }],
                "toolChoice": {"tool": {"name": "query_sub_classification"}}
            }
        )
        result = response["output"]["message"]["content"][0]["toolUse"]["input"]

        # response = self.oai_client.responses.parse(
        #                 model="gpt-5.2",
        #                 input=[
        #                     {"role": "system", "content": f"{prompt}"},
        #                     {
        #                         "role": "user",
        #                         "content": f"{query}",
        #                     },
        #                 ],
        #                 temperature=0.0,
        #                 text_format=SubQuery,
        #            )
        # return response.output_parsed.model_dump()
        return result
    def generate_decomp_prompt(self):
        # decomp_prompt = (
        #     "You are a query decomposition engine.\n\n"
        #
        #     "Classification rule:\n"
        #     "- EXPLANATORY: question uses data or scenarios from before 2024\n"
        #     "- PREDICTIVE: question projects into 2024 or later\n"
        #     "- Default to EXPLANATORY if no future year or forecast horizon is mentioned\n\n"
        #
        #     "Decomposition rules:\n"
        #     "- If the question filters a subset of entities, the FIRST sub-question must resolve that filter:\n"
        #     "  'Which [entities] qualify as [criterion] over [timeframe]?'\n"
        #     "- Each sub-question must be independently answerable\n"
        #     "- If a clause mentions multiple entities or features, you MUST ask one question per entity.\n"
        #     "- Do not combine the filter resolution question with any other sub-question.\n"
        #     "- Historical facts needed to answer counterfactuals must be split into separate explanatory sub-questions.\n"
        #
        #     "- Keep numeric questions numeric — do not rephrase as descriptive\n"
        #     "- Preserve all quantitative specifics from the original question\n"
        #     "- Do not invent concepts, definitions, or relationships\n\n"
        #
        #     "Worked Example:\n\n"
        #
        #     "Input: For top-performing school districts in Ohio from 2015-2020, how would graduation rates have changed if per-pupil "
        #     "funding had been 15% higher over the same period, and which districts faced the highest risk of teacher shortfall under ODOE planning assumptions?\n\n"
        #
        #     "Output:\n"
        #     "{\n"
        #     '  "predictive": [],\n'
        #     '  "explanatory": [\n'
        #     '    "Which school districts in Ohio are classified as top-performing from 2015-2020?",\n'
        #     '    "What were the graduation rates for those top-performing districts from 2015-2020?",\n'
        #     '    "What was the per-pupil funding for those top-performing districts from 2015-2020?",\n'
        #     '    "How would graduation rates have changed for those districts if per-pupil funding had been 15% higher from 2015-2020?",\n'
        #     '    "Which of those districts faced the highest near-term risk of teacher shortfall under ODOE planning assumptions?"\n'
        #     '  ]\n'
        #     "}\n\n"
        # )

        # ONLY DECOMPOSITION
        decomp_prompt = (
            """ You are an expert in search intent analysis.
            <task>
            Please complete the following tasks:
    
            Analyze Core Needs: Extract the primary objective and any implicit requirements of the original query.
            Design Search Sub-Queries: Decompose the original query into between three and ten independent sub-queries, each targeting a single information need.
            Perform the decomposition according to the following requirements:
    
            Decomposition Requirements
            Single Focus: Each sub-query must address one clear information point; avoid combining multiple entities (like counties) or topics.
            Concise Clarity: Use direct, declarative sentences; avoid complex or compound sentences.
            Independent Retrievability: Sub-queries should be mutually independent with minimal overlap; if ambiguity exists, split into separate sub-queries.
            Quantity Constraint: Produce at least three and not more than ten sub-queries.
            COUNTERFACTUAL questions ('what would have happened if', 'how would X have changed if') must be preserved as a single sub-query in their original form. 
            Generate supporting data sub-queries separately alongside it. Do not merge a counterfactual with its data dependencies into one sub-query.
            </task>
            <output_format>
            After reasoning, output your final answer as valid JSON with double-quoted keys and values, 
            with no additional text, no tags outside the JSON:
            {Sub_Query_1: "<begin_of_query>...<end_of_query>",Sub_Query_2: "<begin_of_query>...<end_of_query>"...Sub_Query_n: "<begin_of_query>...<end_of_query>}"
            </output_format>
            """
        )
        return decomp_prompt

    def generate_classification_prompt(self):
        classification_prompt = (
        "You are an expert question classifier and the year is 2024.\n\n"
        "Classify the question into exactly ONE of: EXPLANATORY or PREDICTIVE\n\n"

        "EXPLANATORY: questions about historical data, past trends, existing conditions, "
        "recent research findings, current methods, or what has already occurred. "
        "Includes counterfactual questions about past periods.\n"
        "PREDICTIVE: questions about future projections, forecasts, or scenarios after 2023 "
        "that require predicting an unknown future value.\n\n"

        "Rules:\n"
        "- Default to EXPLANATORY if no future year or forecast horizon is mentioned\n"
        "- 'What would have happened if X' about a past period → EXPLANATORY\n"
        "- 'What will happen if X' or 'project/forecast' → PREDICTIVE\n"
        "- 'Recent research', 'recent findings', 'recent evidence' → EXPLANATORY\n"
        "- 'Current methods', 'existing approaches', 'how X affects Y' → EXPLANATORY\n"
        "- Questions about existing capacity, current infrastructure → EXPLANATORY\n"
        "- Questions referencing 2024 or later as the target period → PREDICTIVE\n"
        "- Causal questions ('what caused', 'effect of') → EXPLANATORY\n"
        "- 'Under a scenario where X increases by Y%' with no year → EXPLANATORY\n\n"

        "Return JSON only without any additional explanation.\n"
        "{'question': <question>, 'query_type': <EXPLANATORY or PREDICTIVE>}\n"
        )
        return classification_prompt

    def generate_sub_classification_prompt(self):
        sub_classification_prompt = (
                "You are an expert question classifier.\n\n"
                "Classify the question into exactly ONE subtype:\n\n"
            
                "1. DEFINITIONAL: Asks for a definition, meaning, or content of a term, concept, or document.\n"
                "2. DESCRIPTIVE: Asks to describe, summarize, or explain patterns/trends from data. No numeric calculation.\n"
                "3. CAUSAL: Asks about cause-effect relationships.\n"
                "   - QUANTITATIVE_CAUSAL: causal relationship expressible as a numeric estimate, "
                "     coefficient, or chart (e.g. 'relationship between X and Y', 'impact of X on Y value').\n"
                "   - QUALITATIVE_CAUSAL: causal relationship best described in text "
                "     (e.g. 'effect of X on practice/method/behavior', 'how X changed Y process').\n"
                "   - Triggered by: 'effect of', 'relationship between', 'impact of', 'how X affects Y'.\n"
                "4. COMPARATIVE: Asks to compare, rank, or assess entities using qualitative or policy-based criteria.\n"
                "   - Use when ranking involves planning documents, frameworks, or qualitative thresholds.\n"
                "5. COMPUTATIONAL: Asks for a numeric result, aggregate, or filtered metric from structured data.\n"
                "   - Use when ranking is purely by numeric value.\n"
                "   - Use when explicit calculation is required in addition to retrieval.\n"
                "6. COUNTERFACTUAL: Asks what would happen under a hypothetical change.\n"
                "   - Triggered by: 'what if', 'had been', 'would have', 'if X changed'.\n"
                "   - Always takes priority over CAUSAL.\n\n"
                "7. RETRIEVAL: Asks to ONLY retrieve specific structured/tabular data values from a database.\n"
                "   - Triggered by 'show me the values', 'list the counties', 'retrieve the records'\n"
                "   - Only use when the query asks for raw data rows or specific numeric values\n"
                "   - Do NOT use for research questions, method descriptions, or causal evidence after retrieving data\n"
                "What has been the effect of X on Y → causal, NOT descriptive"
                "- If the query asks about methods, evidence, or findings → DESCRIPTIVE or CAUSAL, not RETRIEVAL\n"
                "- RETRIEVAL is only for explicit database/table lookups of specific values\n"
                "Priority order when rules overlap: COUNTERFACTUAL > COMPARATIVE > COMPUTATIONAL > DESCRIPTIVE > RETRIEVAL\n"
            )

        return sub_classification_prompt

