import calendar
from datetime import datetime
from datetime import date

import pandas as pd

from agentic_pipeline.ToT_Treenode import Treenode
import json
from collections import deque, defaultdict
from copy import deepcopy
from agentic_pipeline.State import ExpSubgraphState, SubqueryBranchState
from langchain_core.prompts import ChatPromptTemplate
from ollama._client import Client
from ollama._types import Options
from openai import OpenAI

from agentic_pipeline.ToTReasoner import ToTReasoner
from pydantic import BaseModel, field_validator
from typing import Optional
from openai.types.responses import ResponseTextConfigParam
from agentic_pipeline.DynamoDB_Tools import DynamoDB_Retrieval_Tool
from agentic_pipeline.Agentic_RAG_Utils import get_base_feature

from pydantic import create_model

class QueryParams(BaseModel):
    county: Optional[str] = None
    start_day: Optional[int] = None
    end_day: Optional[int] = None
    start_month: Optional[int] = None  # 1-12, null if not specified
    end_month: Optional[int] = None
    start_year: Optional[int] = None
    end_year: Optional[int] = None
    date_is_exact: bool = False
    date_is_relative: bool = False
    @field_validator('start_year', 'end_year', mode='before')
    def cast_to_int(cls, v):
        return int(v) if v is not None else None

class Explanatory_Agent:
    def __init__(self):
        self.feature_taxonomy = None
        self.feature_glossary = None
        self.operator_transitions = None
        self.operator_definitions = None
        self.tree_of_thoughts = []
        self.sufficient_terminal = None
        self.client = Client()
        self.oai_client = OpenAI()
        self.dynamo_tool = DynamoDB_Retrieval_Tool()

    def initialize(self) -> ExpSubgraphState:
        def node(state: ExpSubgraphState):
            print("In exp agent")

            self.build_feature_taxonomy()
            self.build_feature_glossary()
            self.build_operator_transitions()
            self.build_operator_glossary()

            return {'reasoning': {
                    **state['reasoning'],
                    'thoughts': ['Initialized explanatory agent']
                }
            } | {"control":{
                **state['control']
                }
            }
        return node

    def build_feature_taxonomy(self):
        self.feature_taxonomy = {
            "Load metrics": {
                "daily_total_load": ["total_daily_electricity_usage","pred_total_daily_electricity_usage"],
            },
            "Population and demographic": {
                "per_capita_load": ["per_capita_personal_income_adjusted", "total_pop"]
            },
            "Weather features": {
                "heating_demand": ["hdd65_pop"],
                "cooling_demand": ["cdd65_pop"],
                "avg_temperature": ["tavg_k"],
                "min_temperature": ["tmin_k_pop"],
                "dew_point_effect": [
                    "dpt_morning_k_pop",
                    "dpt_afternoon_k_pop",
                    "dpt_afternoon_k_mean"
                ],
                "humidity_effect": ["spfh_peak_kgkg_pop"],
                "cloud_effect": ["cloud_cover_pct_pop"],
                "wind_effect": ["wind_low_ms_pop","wind_peak_ms_mean"]
            },
            "Infrastructure features": {
                "utility_capacity": ["cuml_utility_cap"]
            },
            "EV features": {
                "Battery metrics": ["BEV"]
            },
            "Socioeconomic features": {
                "median_income": ["est_median_income"]
            },
            "Document retrieval":{
                "policy_documents":["caiso_planning_docs", "cec_policy_docs",
                                    "ev_climate_docs"]
            },
            "Temporal features": {
                "Time units": ["date","month","hour_of_max"]
            }
        }
    def build_feature_glossary(self):
        self.feature_glossary = {
            "total_daily_electricity_usage": "Actual measured electricity consumption PER day per county in MWh, historical observed values only. Still can be aggregated over timeframes.",
            "pred_total_daily_electricity_usage": "Model-predicted electricity consumption per day per county, forecasted values for 2023 only. Still can be aggregated over timeframes.",
            "total_pop": "Total county population",
            "hdd65_pop":(
                            "Heating degree days at 65°F threshold, population-weighted. "
                            "Measures cumulative cold exposure below 65°F per day. "
                            "A proxy for extreme winter cold days, cold weather events, and heating demand intensity. "
                            "Higher values indicate more extreme cold days. "
                            "Synonyms: cold days, winter cold days, extreme cold events, cold weather days, heating demand days."
                        ),
            "cdd65_pop": (
                            "Cooling degree days at 65°F threshold, population-weighted. "
                            "Measures cumulative heat exposure above 65°F per day. "
                            "A proxy for extreme summer heat days, hot weather events, and heat wave intensity. "
                            "Higher values indicate more extreme heat days. "
                            "Synonyms: heat days, summer heat days, extreme heat events, hot days, heat exposure."
                        ),
            "tavg_k": (
                        "Daily average temperature in Kelvin, population-weighted. "
                        "General temperature level indicator. "
                        "Synonyms: average temperature, mean temperature, daily temperature."
                      ),
            "tmin_k_pop":(
                            "Daily minimum temperature in Kelvin, population-weighted. "
                            "Captures coldest point of the day. "
                            "Synonyms: minimum temperature, overnight temperature, low temperature."
                         ),
            "dpt_morning_k_pop":(
                                    "Morning dew point temperature in Kelvin, population-weighted. "
                                    "Measures atmospheric moisture in the morning. "
                                    "Synonyms: morning humidity, morning moisture, dew point morning."
                                ),
            "dpt_afternoon_k_pop": (
                                        "Afternoon dew point temperature in Kelvin, population-weighted. "
                                        "Measures atmospheric moisture in the afternoon. "
                                        "Synonyms: afternoon humidity, afternoon moisture, dew point afternoon."
                                    ),
            "dpt_afternoon_k_mean": (
                                        "Afternoon dew point temperature in Kelvin, simple spatial area mean across county. "
                                        "Measures atmospheric moisture levels in the afternoon. "
                                        "Synonyms: afternoon humidity, afternoon dew point, afternoon moisture, heat index proxy."
                                    ),
            "spfh_peak_kgkg_pop":(
                                    "Peak daily specific humidity in kg/kg, population-weighted. "
                                    "Measures maximum moisture content in the atmosphere per day. "
                                    "Higher values indicate more humid conditions associated with heat stress. "
                                    "Synonyms: peak humidity, maximum humidity, daily humidity peak, moisture peak, heat stress indicator."
                                 ),
            "cloud_cover_pct_pop": (
                                        "Daily cloud cover as a percentage, population-weighted. "
                                        "Measures fraction of sky covered by clouds per day. "
                                        "Affects solar radiation and temperature extremes. "
                                        "Synonyms: cloud coverage, sky cover, overcast percentage, solar obstruction."
                                    ),
            "wind_low_ms_pop": (
                                    "Daily minimum wind speed in meters per second, population-weighted. "
                                    "Captures calmest wind conditions of the day. "
                                    "Low wind speeds associated with heat retention and poor air quality. "
                                    "Synonyms: minimum wind speed, calm wind, low wind conditions, wind minimum."
                                ),
            "wind_peak_ms_mean": (
                                    "Daily peak wind speed in meters per second, simple spatial area mean across county. "
                                    "Captures strongest wind conditions of the day. "
                                    "Associated with wildfire risk and grid stress events. "
                                    "Synonyms: maximum wind speed, peak wind, wind gust, high wind conditions, wind peak."
                                 ),
            "cuml_utility_cap": (
                                    "Daily cumulative utility-scale generation capacity online in MW, per county. "
                                    "Raw daily measurement of total installed capacity at each point in time. It still needs to be aggregated over the specified time period."
                                    "Requires time_window_filter to restrict to date range, then aggregation to summarize across the period. "
                                    "Synonyms: utility capacity, generation capacity, installed capacity, grid capacity, power capacity."
                                ),
            "per_capita_personal_income_adjusted": "household income in the county adjusted for county population",
            "est_median_income": "Median household income in the county",
            "BEV": "Registered BEV population in the county",
            "caiso_planning_docs": "CAISO planning assumption documents covering capacity shortfall risk and grid reliability",
            "cec_policy_docs": "CEC policy documents covering county growth classifications and utility capacity",
            "ev_climate_docs": "EV adoption and climate change impact documents covering heat events and demand projections",

            "date": "Date of the data point",
            "month": "Month of the data point",
            "hour_of_max": "Hour of the day with the maximum temperature",
        }
    def build_operator_transitions(self):
        self.operator_transitions = {
            None: {"time_window_filter", "extreme_event_subset","document_lookup","concept_retrieval","data_retrieval"},
            "time_window_filter": {"extreme_event_subset", "aggregation"},
            "extreme_event_subset": {"aggregation"},
            "normalization": set(),
            "aggregation": {"normalization"},
            #"data_retrieval":set(),
            "document_lookup": {"concept_retrieval"},
            "concept_retrieval": {"aggregation"}
        }
    def build_operator_glossary(self):
        self.operator_definitions = {
                "time_window_filter": "Retrieve rows for specified counties and date range",
                "extreme_event_subset": "- extreme_event_subset: filter rows to extreme events (95th percentile). "
                                        "No metric needed — always filters at 95th percentile threshold.\n"
                                        "This is for retrieving multiple values not just one",
                "aggregation": """
                                Summarize values across time or counties.
                            
                                Parameters:
                                - metric: one of [sum, mean, max, min]
                                - group_by: optional grouping dimension
                            
                                Use:
                                - max for peak, highest, worst-case
                                - mean for average, typical
                                - sum for total
                                - min for lowest
                                """,
                "normalization": "Compute ratio or relative metric between two features (e.g. demand/capacity)",
                "document_lookup": "Retrieve relevant document chunks from vector store",
                "concept_retrieval": "Extract policy insights or qualitative findings from retrieved documents"
        }

    def orchestrate_explanatory_tools(self):
        def node(state: ExpSubgraphState):
            print("Orchestrating explanatory tools", state["input"])
            routes = []
            for query, cls in state["input"]["new_output"]["explanatory"]:
                cls_lower = cls.lower()
                if cls_lower in ("retrieval", "computational"):
                    routes.append({"subquery": query, "query_type": cls_lower, "route": "ToT_planning"})
                elif cls_lower in ("qualitative_causal", "causal", "descriptive", "definitional"):
                    routes.append({"subquery": query, "query_type": cls_lower, "route": "collect_results"})
                elif cls_lower == "quantitative_causal":
                    routes.append({"subquery": query, "query_type": cls_lower, "route": "unsupported"})
                elif cls_lower == "counterfactual":
                    routes.append({"subquery": query, "query_type": cls_lower, "route": "unsupported"})
                else:
                    routes.append({"subquery": query, "query_type": cls_lower, "route": "unsupported"})
            print("Routes:", routes)
            valid_routes = [r for r in routes if r["route"] != "unsupported"]
            return {
                "internal_routing": routes,
                "expected_subquery_count": len(valid_routes)
            }
        return node

    def build_pruning_schema(self, features: list) -> type:
        fields = {f: (int, ...) for f in features}
        return create_model("FeaturePruningOutput", **fields)

    def get_query_params(self,query):
        reference_date = "2024-01-01"
        response = self.oai_client.responses.parse(
                    model="gpt-5.2",
                    input=[
                        {"role": "system",
                         "content": "Extract the county name, start date and end date."
                                    "Treat all year ranges as inclusive on both ends."
                                    "If no date mentioned set year fields to null."
                                    "- If a year range is given (e.g. '2018 to 2023'), set start_year=2018, end_year=2023, date_is_exact=true"
                                    "- If only one year is given, set both start_year and end_year to that year"
                                    "- If relative ('last year', 'recent'), set date_is_relative=true, start_year and end_year null"
                                    "- Treat all ranges as inclusive on both ends"
                                    "- If no date is mentioned, set all date fields to null"
                                    f"Reference date for relative terms: {reference_date}"},
                        {
                            "role": "user",
                            "content": f"{query}",
                        },
                    ],
                    temperature=0.1,
                    text_format=QueryParams
                   )
        return response.output_parsed

    def plan(self) -> ExpSubgraphState:
        def node(state: ExpSubgraphState):
            subquery = state["subquery"]
            query_type = state["query_type"]
            if query_type not in {"computational", "retrieval"}:
                return {
                    "subquery_results": [{
                        "subquery": subquery,
                        "query_type": state["query_type"],
                        "subquery_plan": [{"operator": "document_lookup"}],
                        "query_params": {}
                    }]
                }
            #Plan and initialize pruned tree
            tot = ToTReasoner(
                client=self.client,
                feature_taxonomy=self.feature_taxonomy,
                feature_glossary=self.feature_glossary,
                operator_transitions=self.operator_transitions,
                operator_definitions=self.operator_definitions
            )
            root,feature_set = tot.construct_tree(subquery)
            schema = self.build_pruning_schema(list(self.feature_glossary.keys()))
            sys_prompt,user_prompt = tot.generate_pruning_prompt(subquery,feature_set)
            feature_relevance = tot.generate_scores_level_1(sys_prompt,user_prompt, schema)
            #json_feature_relevance = json.loads(feature_relevance)
            tot.prune_tree_on_relevance(feature_relevance, root)
            # Traverse and build tree
            tot.traverse_expand_tree()

            # Select best path from the terminal node
            plan = []
            query_params = {}
            if tot.sufficient_terminal is not None:
                for app_op in tot.sufficient_terminal.record["applied_operators"]:
                    plan.append({
                        "operator": app_op["operator"],
                        "input_features": app_op["applied_to"],
                        "output_feature": app_op["output"],
                        "agg_metric": app_op.get("agg_metric"),
                        "extreme_metric": app_op.get("extreme_metric")
                    })

                query_params = self.get_query_params(subquery)
            else:
                print(f"No sufficient terminal found for: {subquery}")
            return {
                "subquery_results": [{
                    "subquery": subquery,
                    "query_type": state["query_type"],
                    "subquery_plan": plan,
                    "query_params": query_params
                }],
                "provenance": {
                    "operator_trace":[{
                        "subquery": subquery,
                        "steps": plan
                    }]
                }
            }
        return node

    def route_after_selection(self) -> str:
        def router(state: ExpSubgraphState):
            print("In action router: ", state.get("reasoning"))
            results = state.get("subquery_results", [])

            needs_db = any(
                any(step["operator"] != "document_lookup"
                    for step in sub_req.get("subquery_plan", []))
                for sub_req in results
            )
            needs_s3 = any(
                any(step["operator"] == "document_lookup"
                    for step in sub_req.get("subquery_plan", []))
                for sub_req in results
            )
            if needs_db and needs_s3:
                return "both"
            elif needs_db:
                return "DynamoDB_retrieval"
            else:
                return "S3_retrieval"

        return router

    def structured_operations(self):
        def node(state: ExpSubgraphState):
            print("In structured operations")
            sub_res = state.get("subquery_results", [])
            results = {}

            for result in sub_res:
                if result["query_type"] not in {"computational", "retrieval"}:
                    continue
                subquery = result["subquery"]
                params = result["query_params"]
                if isinstance(params, dict):
                    params = QueryParams(**params)
                plan = result["subquery_plan"]

                data = None
                start_date, end_date = self.build_date_range(params)
                for step in plan:
                    operator = step["operator"]
                    if operator == "time_window_filter":
                        county_name = params.county.replace(' County', '').strip()

                        data = self.dynamo_tool.time_window_filter(
                            features=step["input_features"],
                            start_date=start_date,
                            end_date=end_date,
                            counties=[county_name],
                        )
                    elif operator == "extreme_event_subset":

                        raw_features = [get_base_feature(f) for f in step["input_features"]]

                        data = self.dynamo_tool.extreme_event_subset(
                            data, input_features=raw_features
                        )
                    elif operator == "aggregation":
                        raw_features = [get_base_feature(f) for f in step["input_features"]]

                        data = self.dynamo_tool.aggregation(data,raw_features,step["agg_metric"])

                    elif operator == "normalization":
                        raw_features = [get_base_feature(f) for f in step["input_features"]]
                        if len(raw_features) < 2:
                            print(f"Normalization needs 2 features, got {raw_features}, skipping")
                            continue
                        data = self.dynamo_tool.normalization(data, raw_features[0], raw_features[1])

                results[subquery] = data.to_dict(orient="records") if isinstance(data, pd.DataFrame) else data
                print("Subquery: ", subquery)
                print("Data: ", data)
            return {
                "tools":{
                    "tool_results": {
                        "structured_results": [
                            {"subquery": k, "answer": v}
                            for k,v in results.items()
                        ]
                    },
                    "tools_called": ["DynamoDB_retrieval"]
                }
            }
        return node

    def build_date_range(self,params):

        DATA_START = date(2018, 1, 1)
        DATA_END = date(2023, 12, 31)
        if params.date_is_relative:
            return DATA_START.strftime("%Y-%m-%d"), DATA_END.strftime("%Y-%m-%d")

        start_year = params.start_year or DATA_START.year
        end_year = params.end_year or DATA_END.year

        start_month = params.start_month or 1
        end_month = params.end_month or 12

        start_day = params.start_day or 1
        end_day = params.end_day or calendar.monthrange(end_year, end_month)[1]

        start_date = max(date(start_year, start_month, start_day), DATA_START)
        end_date = min(date(end_year, end_month, end_day), DATA_END)

        return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")
    # def structured_to_unstructured(self):
    #     def node(state: ExpSubgraphState):
    #
    #         return "internal_synthesis"
    #     return node

    def collate_unstructured_information(self,unstructured_results):
        if not unstructured_results:
            return ""

        sections = []

        subquery_docs = unstructured_results.get("subquery_docs", {})
        for query, results in subquery_docs.items():
            context = "\n".join([
                f"[{doc['metadata']['doc_id']}, pg.{doc['metadata']['page_start']}-{doc['metadata']['page_end']}]\n{doc['text']}"
                for score, doc in results
            ])
            sections.append(f"Q: {query}\nContext:\n{context}")

        og_docs = unstructured_results.get("og_query_docs", {})
        for query, results in og_docs.items():
            context = "\n".join([
                f"[{doc['metadata']['doc_id']}, pg.{doc['metadata']['page_start']}-{doc['metadata']['page_end']}]\n{doc['text']}"
                for score, doc in results
            ])
            sections.append(f"Q: {query}\nContext:\n{context}")

        return "\n\n".join(sections)
    def collate_structured_information(self,structured_results):
        structured_context = "\n\n".join([
            f"Q: {res['subquery']}\nData:\n{json.dumps(res['answer'], indent=2)}"
            for res in structured_results
        ])
        return structured_context
    def exp_internal_synthesis(self):
        def node(state: ExpSubgraphState):
            unstructured_context = self.collate_unstructured_information(
                                state["tools"]["tool_results"].get("unstructured_results", []))
            structured_context = self.collate_structured_information(
                                state["tools"]["tool_results"].get("structured_results", []))
            return {
                "internal_output":{
                    "subgraph_output":{
                        "original_query": state["input"]["input"]["input"],
                        "unstructured_context": unstructured_context,
                        "structured_context": structured_context,
                    }
                }
            }
        return node
