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
from pydantic import BaseModel
from typing import Optional
from openai.types.responses import ResponseTextConfigParam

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
            "total_daily_electricity_usage": "Actual measured electricity consumption per day per county in MWh, historical observed values only",
            "pred_total_daily_electricity_usage": "Model-predicted electricity consumption per day per county, forecasted values for 2023 test set only",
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
                                    "Raw daily measurement of total installed capacity at each point in time. "
                                    "Requires time_window_filter to restrict to date range, then aggregation to summarize across the period. "
                                    "Synonyms: utility capacity, generation capacity, installed capacity, grid capacity, power capacity."
                                ),
            "per_capita_personal_income_adjusted": "Median household income in the county",
            "est_median_income": "Median household income in the county",
            "caiso_planning_docs": "CAISO planning assumption documents covering capacity shortfall risk and grid reliability",
            "cec_policy_docs": "CEC policy documents covering county growth classifications and utility capacity",
            "ev_climate_docs": "EV adoption and climate change impact documents covering heat events and demand projections",

            "date": "Date of the data point",
            "month": "Month of the data point",
            "hour_of_max": "Hour of the day with the maximum temperature",
        }
    def build_operator_transitions(self):
        self.operator_transitions = {
            None: {"time_window_filter", "extreme_event_subset", "normalization","document_lookup","concept_retrieval"},
            "time_window_filter": {"extreme_event_subset", "aggregation"},
            "extreme_event_subset": {"aggregation"},
            "normalization": set(),
            "aggregation": set(),

            "document_lookup": {"concept_retrieval"},
            "concept_retrieval": {"aggregation"}
        }
    def build_operator_glossary(self):
        self.operator_definitions = {
            "time_window_filter": "Restrict data to a specific date range",
            "aggregation": "Summarize values (sum, mean) across counties or time. Use extreme_event_subset first if query "
                           "asks for peak (peak is another word for max), extreme, or worst-case values.",
            "extreme_event_subset": "Filter to extreme events (>= 95th or 99th percentile). Use before aggregation when "
                                    "query asks for peak, worst-case, or extreme conditions.",
            "normalization": "Compute ratio or relative metric between two features (e.g. demand / capacity, per capita)",
            "document_lookup": "Retrieve relevant document chunks from S3 Vector for a given query",
            "concept_retrieval": "Extract a specific concept, policy, or qualitative finding from retrieved chunks"
        }

    def orchestrate_explanatory_tools(self):
        def node(state: ExpSubgraphState):
            print("Orchestrating explanatory tools", state["input"])
            routes = []
            for query, cls in state["input"]["new_output"]["explanatory"]:
                if cls in ("computational", "descriptive"):
                    routes.append({"subquery": query, "query_type": cls, "route": "ToT_planning"})
                elif cls in ("comparative", "causal"):
                    routes.append({"subquery": query, "query_type": cls, "route": "collect_results"})
                elif cls == "definitional":
                    routes.append({"subquery": query, "query_type": cls, "route": "collect_results"})
                else:
                    routes.append({"subquery": query, "query_type": cls, "route": "unsupported"})
            print("Routes:", routes)
            return {"internal_routing": routes}
        return node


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
                    text_format=QueryParams
                   )
        return response.output_parsed

    def plan(self) -> ExpSubgraphState:
        def node(state: ExpSubgraphState):
            subquery = state["subquery"]
            #Plan and initialize pruned tree
            tot = ToTReasoner(
                client=self.client,
                feature_taxonomy=self.feature_taxonomy,
                feature_glossary=self.feature_glossary,
                operator_transitions=self.operator_transitions,
                operator_definitions=self.operator_definitions
            )
            root,feature_set = tot.construct_tree(subquery)

            prompt, schema = tot.generate_pruning_prompt(subquery,feature_set)
            feature_relevance = tot.generate_scores_level_1(prompt, schema)
            json_feature_relevance = json.loads(feature_relevance)
            tot.prune_tree_on_relevance(json_feature_relevance, root)
            #self.tot_instances[subquery] = tot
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
                        "output_feature": app_op["output"]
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
            results = state.get("subquery_results", [])
            if not results:
                return "S3_retrieval"

            first_op = results[-1].get("subquery_plan", [{}])[0].get("operator", "")
            if first_op in {"document_lookup", "concept_retrieval"}:
                return "S3_retrieval"
            else:
                return "DynamoDB_retrieval"

        return router

    def structured_operations(self):
        def node(state: ExpSubgraphState):
            return state
        return node

    def structured_to_unstructured(self):
        def node(state: ExpSubgraphState):

            return "internal_synthesis"
        return node

    def exp_internal_synthesis(self):
        def node(state: ExpSubgraphState):
            return state
        return node