from collections import defaultdict

from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFacePipeline
from huggingface_hub import login

import json
from ollama._client import Client
from ollama._types import Options

from agentic_pipeline.State import ParentState

class Query_Decomposition:
    def __init__(self):
        self.client = Client()
        self.decomposed_queries = defaultdict(list)

    def decompose_and_classify_query(self):
        def node(state: ParentState):
            query = state["input"]["query"]
            qd_prompt = self.generate_decomp_prompt(query)
            qd_response = self.generate_response(qd_prompt)

            decomposed_query = qd_response.response
            print(decomposed_query)
            decomposed_query = decomposed_query[decomposed_query.index('{'):decomposed_query.rindex('}')+1]
            json_decomposed_query = json.loads(decomposed_query)
            self.decomposed_queries["predictive"].extend(json_decomposed_query["predictive"])
            for exp_query in json_decomposed_query["explanatory"]:
                cls_prompt = self.generate_classification_prompt(exp_query)
                cls_response = self.generate_response(cls_prompt)
                cls_exp_query = cls_response.response
                cls_exp_query = cls_exp_query[cls_exp_query.index('{'):cls_exp_query.rindex('}')+1]
                cls_exp_query = json.loads(cls_exp_query)
                self.decomposed_queries["explanatory"].append((exp_query,cls_exp_query["explanatory_type"]))
            print(self.decomposed_queries)
            state["decomposed_input"]["output"] = self.decomposed_queries
            return state
        return node

    def generate_response(self,prompt):
       response = self.client.generate(
           model="qwen2.5:3b",
           prompt=prompt,
           options=Options(temperature=0.01,top_p=0.95,num_predict=256),
           format="json"
       )
       return response

    def generate_decomp_prompt(self,query):
        decomp_prompt_template =(
            "[INST]"
            "You are an expert assistant. Decompose a complex question into atomic sub-questions.\n"
            "Classify each sub-question as:\n"
            "- 'explanatory': answerable from historical data or counterfactual scenarios within a defined past period (BEFORE 2024)\n"
            "- 'predictive': requires forecasting beyond the historical data window(2024 and AFTER)\n"
            "Rules:\n"
            "- If the question references a filtered subset of entities, the FIRST sub-question "
            "  must be: 'Which [entities] qualify as [filter criterion] over [timeframe]?'\n"
            "- Do not combine the filter resolution question with any other question\n"
            "- If a question has no explicit future year or forecast horizon, classify it as explanatory by default\n"
            "- 'Near-term risk' under a named planning framework (e.g. CAISO) using historical assumptions is ALWAYS explanatory\n"
            "- A counterfactual is only predictive if it asks about years beyond the data window (e.g. 2024+)\n"
            "- Counterfactual 'what if' scenarios applied to a past time window are ALWAYS explanatory\n"
            "- Causal/mechanistic questions used to answer a counterfactual are ALWAYS explanatory\n"
            "- Only mark predictive if projecting into a future period not in the data\n"
            "- Preserve all quantitative specifics from the original question (percentages, timeframes)\n"
            "- If a clause mentions multiple entities, ask one question per entity\n"
            "- Each sub-question must be independently answerable\n"
            "- Do NOT invent concepts, definitions, or relationships\n"
            "- Respond strictly in JSON matching this exact schema, no other keys:\n"
            '  {{"predictive": ["question1", ...], "explanatory": ["question1", ...]}}\n'
            "- No explanations, no markdown, no extra text\n\n"
            "Example input: For top-performing school districts in Ohio from 2015-2020, how would "
            "graduation rates have changed if per-pupil funding had been 15% higher over the same "
            "period, and which districts faced the highest risk of teacher shortfall under ODOE planning assumptions?\n"
            'Example output: {{"predictive": [], "explanatory": '
            '["Which school districts in Ohio are classified as top-performing from 2015-2020?", '
            '"What were the graduation rates for those top-performing districts from 2015-2020?", '
            '"What was the per-pupil funding for those top-performing districts from 2015-2020?", '
            '"How would graduation rates have changed for those districts if per-pupil funding had been 15% higher from 2015-2020?", '
            '"Which of those districts faced the highest near-term risk of teacher shortfall under ODOE planning assumptions?"]}}\n\n'
            "Input: {query}[/INST]"
        )

        decomp_prompt = ChatPromptTemplate.from_template(decomp_prompt_template)
        return decomp_prompt.format(query=query)

    def generate_classification_prompt(self, query):
        classification_prompt_template = (
            "[INST]"
            "You are classifying an explanatory question into exactly one subtype.\n"
            "Choose one subtype:\n"
            "1. Definitional: Asks for a definition or meaning\n"
            "2. Descriptive:  Asks to describe, explain, or summarize patterns, trends, or characteristics "
            "   from data WITHOUT requiring a specific numeric result (e.g. 'what were the trends in X?')\n"
            "3. Causal: Asks why something happens or what influences it\n"
            "4. Comparative: Asks to compare or rank entities\n"
            "5. Computational: Asks for a specific numeric result, aggregation, calculation, or filtered "
            "   metric (e.g. totals, averages, counts, ratios, rankings by value)\n"
            "-  If a summary question requires producing a specific number or aggregate statistic, "
            "   classify as Computational, not Descriptive\n"
            "-  If a summary question asks for patterns, trends, or qualitative characterization "
            "   of data, classify as Descriptive\n"
            "If a question involves ranking or selecting the highest/lowest among entities, classify as Comparative.\n"
            "If a question asks how X causes or influences Y, classify as Causal even if numbers are involved.\n"
            "Reserve Computational for questions requiring explicit aggregation or arithmetic on data.\n"

            "Return a single JSON object with exactly one key:"
            "explanatory_type"

            "\nDo not include any other text."
            "Do not explain your choice."

            "Question:"
            "{query}"
            "[/INST]"
        )
        classification_prompt = ChatPromptTemplate.from_template(classification_prompt_template)
        return classification_prompt.format(query=query)
