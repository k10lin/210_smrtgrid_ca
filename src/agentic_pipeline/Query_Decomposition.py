from collections import defaultdict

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

class ExplanatoryQuery(str, Enum):
    DEFINITIONAL = "definitional"
    DESCRIPTIVE = "descriptive"
    CAUSAL = "causal"
    COMPARATIVE = "comparative"
    COMPUTATIONAL = "computational"
    COUNTERFACTUAL = "counterfactual"

class ClassifiedQuery(BaseModel):
    question: str
    query_type: Literal["explanatory", "predictive"]
    explanatory_type: Optional[ExplanatoryQuery] = None

class DecomposedQuery(BaseModel):
    subqueries: List[SubQuery]

class Query_Decomposition:
    def __init__(self):
        self.client = Client()
        self.decomposed_queries = defaultdict(list)
        self.oai_client = OpenAI()

    def decompose_and_classify_query(self):
        def node(state: ParentState):
            query = state["input"]["query"]
            qd_prompt = self.generate_decomp_prompt()
            qd_response = self.generate_type_response(qd_prompt,query)

            # output_text = qd_response.output[0].content[0].text
            # decomposed_query = json.loads(output_text)
            # self.decomposed_queries["predictive"].extend(decomposed_query["predictive"])

            explanatory = [sq.question for sq in qd_response.subqueries if sq.query_type == "EXPLANATORY"]
            predictive = [sq.question for sq in qd_response.subqueries if sq.query_type == "PREDICTIVE"]
            self.decomposed_queries["predictive"].extend(predictive)
            for exp_query in explanatory:
                cls_prompt = self.generate_classification_prompt()
                cls_response = self.generate_cls_response(cls_prompt,exp_query)
                #cls_exp_text = cls_response.output[0].content[0].text
                #cls_exp_query = json.loads(cls_exp_text)
                self.decomposed_queries["explanatory"].append((exp_query,cls_response.explanatory_type.value))
            print(self.decomposed_queries)
            return{
                "decomposed_input":{
                    "input": {"input":query},
                    "new_output": self.decomposed_queries
                }
            }

        return node

    def generate_type_response(self,prompt,query):

        response = self.oai_client.responses.parse(
                        model="gpt-5.2",
                        input=[
                            {"role": "system", "content": f"{prompt}"},
                            {
                                "role": "user",
                                "content": f"{query}",
                            },
                        ],
                        text_format=DecomposedQuery,
                   )
        return response.output_parsed

    def generate_cls_response(self,prompt,query):

        response = self.oai_client.responses.parse(
                        model="gpt-5.2",
                        input=[
                            {"role": "system", "content": f"{prompt}"},
                            {
                                "role": "user",
                                "content": f"{query}",
                            },
                        ],
                        text_format=ClassifiedQuery,
                   )
        return response.output_parsed

    def generate_decomp_prompt(self):
        # decomp_prompt_template = (
        #     "[INST]"
        #     "Role: Query Decomposition Engine.\n"
        #     "Classification Logic:\n"
        #     "- EXPLANATORY: Any data, forecast, or 'what-if' scenario dated BEFORE 2024.\n"
        #     "- PREDICTIVE: Any data or forecast dated 2024 or later.\n"
        #
        #     "Rules:\n"
        #
        #     "- If the question references a filtered subset of entities, the FIRST sub-question must be:\n"
        #     "  'Which [entities] qualify as [filter criterion] over [timeframe]?'\n"
        #     "- Do not combine the filter resolution question with any other sub-question.\n"
        #     "- If a clause mentions multiple entities, you MUST ask one question per entity.\n"
        #     "- Each sub-question MUST be independently answerable.\n"
        #     "  When breaking a numeric question into sub-questions, keep it as numeric rather than descriptive.\n"
        #     "- Any sub-question asking for a forecast beyond historical data window (2024+) is predictive.\n"
        #     "- Historical facts needed to answer counterfactuals must be split into separate explanatory sub-questions.\n"
        #     "  e.g., peak electricity demand, cumulative utility capacity, baseline extreme events.\n"
        #     "- Questions with no explicit future year or forecast horizon are explanatory by default.\n"
        #     "- Referencing any document/ (e.g., CAISO) using historical assumptions is ALWAYS explanatory.\n"
        #     "- A counterfactual is predictive only if it asks about years beyond the data window (2024+).\n"
        #     "- Counterfactual 'what-if' scenarios applied to a past time window are ALWAYS explanatory.\n"
        #     "- Causal/mechanistic questions used to answer a counterfactual are ALWAYS explanatory.\n"
        #     "- Only mark predictive if projecting into a future period not in the data.\n"
        #     "- Preserve all quantitative specifics from the original question (percentages, timeframes).\n"
        #     "- Do NOT invent concepts, definitions, or relationships.\n"
        #     "- Respond strictly in JSON matching this exact schema, no other keys:\n"
        #     '  {{"predictive": ["question1", ...], "explanatory": ["question1", ...]}}\n'
        #     "- No explanations, no markdown, no extra text.\n"
        #
        #     "Worked Example:\n\n"
        #
        #     "Input: For top-performing school districts in Ohio from 2015-2020, how would graduation rates have changed if per-pupil "
        #     "funding had been 15% higher over the same period, and which districts faced the highest risk of teacher shortfall under ODOE planning assumptions?\n\n"
        #
        #     "Output:\n"
        #     "{{\n"
        #     '  "predictive": [],\n'
        #     '  "explanatory": [\n'
        #     '    "Which school districts in Ohio are classified as top-performing from 2015-2020?",\n'
        #     '    "What were the graduation rates for those top-performing districts from 2015-2020?",\n'
        #     '    "What was the per-pupil funding for those top-performing districts from 2015-2020?",\n'
        #     '    "How would graduation rates have changed for those districts if per-pupil funding had been 15% higher from 2015-2020?",\n'
        #     '    "Which of those districts faced the highest near-term risk of teacher shortfall under ODOE planning assumptions?"\n'
        #     '  ]\n'
        #     "}}\n\n"
        #     "Query:"
        #     "{query}"
        #     "[/INST]"
        # )
        decomp_prompt = (
            "You are a query decomposition engine.\n\n"
    
            "Classification rule:\n"
            "- EXPLANATORY: question uses data or scenarios from before 2024\n"
            "- PREDICTIVE: question projects into 2024 or later\n"
            "- Default to EXPLANATORY if no future year or forecast horizon is mentioned\n\n"
            
            "Decomposition rules:\n"
            "- If the question filters a subset of entities, the FIRST sub-question must resolve that filter:\n"
            "  'Which [entities] qualify as [criterion] over [timeframe]?'\n"
            "- Each sub-question must be independently answerable\n"
            "- If a clause mentions multiple entities, you MUST ask one question per entity.\n"
            "- Do not combine the filter resolution question with any other sub-question.\n"
            "- Historical facts needed to answer counterfactuals must be split into separate explanatory sub-questions.\n"

            "- Keep numeric questions numeric — do not rephrase as descriptive\n"
            "- Preserve all quantitative specifics from the original question\n"
            "- Do not invent concepts, definitions, or relationships\n\n"

            "Worked Example:\n\n"

            "Input: For top-performing school districts in Ohio from 2015-2020, how would graduation rates have changed if per-pupil "
            "funding had been 15% higher over the same period, and which districts faced the highest risk of teacher shortfall under ODOE planning assumptions?\n\n"

            "Output:\n"
            "{\n"
            '  "predictive": [],\n'
            '  "explanatory": [\n'
            '    "Which school districts in Ohio are classified as top-performing from 2015-2020?",\n'
            '    "What were the graduation rates for those top-performing districts from 2015-2020?",\n'
            '    "What was the per-pupil funding for those top-performing districts from 2015-2020?",\n'
            '    "How would graduation rates have changed for those districts if per-pupil funding had been 15% higher from 2015-2020?",\n'
            '    "Which of those districts faced the highest near-term risk of teacher shortfall under ODOE planning assumptions?"\n'
            '  ]\n'
            "}\n\n"
        )
        return decomp_prompt

    def generate_classification_prompt(self):
        classification_prompt = (
                "You are an expert question classifier.\n\n"
                "Classify the question into exactly ONE subtype:\n\n"
            
                "1. DEFINITIONAL: Asks for a definition, meaning, or content of a term, concept, or document.\n"
                "2. DESCRIPTIVE: Asks to describe, summarize, or explain patterns/trends from data. No numeric calculation.\n"
                "3. CAUSAL: Asks why something happens or what drives it. Superseded by COUNTERFACTUAL if hypothetical language is present.\n"
                "4. COMPARATIVE: Asks to compare, rank, or assess entities using qualitative or policy-based criteria.\n"
                "   - Use when ranking involves planning documents, frameworks, or qualitative thresholds.\n"
                "5. COMPUTATIONAL: Asks for a numeric result, aggregate, or filtered metric from structured data.\n"
                "   - Use when ranking is purely by numeric value.\n"
                "6. COUNTERFACTUAL: Asks what would happen under a hypothetical change.\n"
                "   - Triggered by: 'what if', 'had been', 'would have', 'if X changed'.\n"
                "   - Always takes priority over CAUSAL.\n\n"
            
                "Priority order when rules overlap: COUNTERFACTUAL > COMPARATIVE > COMPUTATIONAL > DESCRIPTIVE\n"
            )

        return classification_prompt
