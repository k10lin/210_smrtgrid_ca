import calendar
import hashlib
from datetime import date
import pandas as pd
from langgraph.types import Send

from agentic_pipeline.Cache import PipelineCache
import json
from collections import deque, defaultdict
from copy import deepcopy
from agentic_pipeline.State import ExpSubgraphState
from agentic_pipeline.Query_Decomposition import Query_Decomposition
from ollama._client import Client
from openai import OpenAI

from agentic_pipeline.ToTReasoner import ToTReasoner, QueryIntent
from pydantic import BaseModel, field_validator
from typing import Optional, List, Literal
from agentic_pipeline.DynamoDB_Tools import DynamoDB_Retrieval_Tool
from agentic_pipeline.Agentic_RAG_Utils import get_base_feature
import boto3
from pydantic import create_model
import re
from datetime import datetime
import threading


class QueryClassification(BaseModel):
    classification: Literal["Definitional", "Descriptive", "Quantitative_Causal", "Qualitative_Causal", "Comparative",
                            "Computational", "Counterfactual", "Historical_Retrieval", "Future_Retrieval"]
    concept: str
    time_period: Optional[str]
    geography_level: Optional[Literal["state", "county", "city", "national"]]
    geography_name: Optional[str]
    entity: Optional[str]


class QueryParams(BaseModel):
    counties: list[str] = []
    start_year: int | None = None
    end_year: int | None = None
    start_month: int | None = None
    end_month: int | None = None
    start_day: int | None = None
    end_day: int | None = None
    date_is_exact: bool = False
    date_is_relative: bool = False


class Explanatory_Agent:
    def __init__(self, cache: PipelineCache):
        self.feature_taxonomy = None
        self.feature_glossary = None
        self.operator_transitions = None
        self.operator_definitions = None
        self.tree_of_thoughts = []
        self.sufficient_terminal = None
        self.client = Client()
        self.cache = cache

        self.dynamo_tool = DynamoDB_Retrieval_Tool()
        self.claude_rt_bdrck = boto3.client(
            "bedrock-runtime", region_name="us-east-1")

        self.bedrock_lock = threading.Semaphore(3)

    def initialize(self) -> ExpSubgraphState:
        def node(state: ExpSubgraphState):
            print("In exp agent")
            internal_routing_input = {}
            canonical_map = {}
            self.build_feature_taxonomy()
            self.build_feature_glossary()
            self.build_operator_registry()

            for idx, subquery in state["input"]["new_output"].items():
                print(f"Subquery {idx}: {subquery}")
                print(
                    f"Subquery broken down: {self.generate_canonical_response(subquery)}")
                canonical = self.generate_canonical_response(subquery)
                internal_routing_input[subquery] = canonical
                canonical_map[subquery] = canonical.model_dump()
            print(f"Internal routing input: {internal_routing_input}")
            return {
                "canonical": canonical_map,
                'reasoning': {
                    **state['reasoning'],
                    'thoughts': ['Initialized explanatory agent']
                },
                "control": {
                    **state['control']
                },
                "internal_routing_input": internal_routing_input
            }
        return node

    def build_feature_taxonomy(self):
        self.feature_taxonomy = {
            "Load metrics": {
                "daily_total_load": ["total_daily_electricity_usage"],
            },
            "Population and demographic": {
                "per_capita_load": ["per_capita_personal_income_adjusted", "total_pop"],
                "area": ["area"]
            },
            "Weather features": {
                "heating_demand": ["hdd65"],
                "cooling_demand": ["cdd65"],
                "avg_temperature": ["tavg_k"],
                "min_temperature": ["tmin_k"],
                "dew_point_effect": [
                    "dpt_morning_k_mean",
                    "dpt_afternoon_k_mean"
                ],
                "humidity_effect": ["spfh_peak_kgkg_mean"],
                "cloud_effect": ["cloud_cover_pct_mean"],
                "wind_effect": ["wind_low_ms_mean", "wind_peak_ms_mean"]
            },
            "Infrastructure features": {
                "utility_capacity": ["cuml_utility_cap"]
            },
            "EV features": {
                "Battery metrics": ["bev"]
            },

        }

    def build_feature_glossary(self):
        self.feature_glossary = {
            "total_daily_electricity_usage": {
                "description": "Actual measured electricity consumption PER day per county in MWh, historical observed values only. "
                               "tse to answer load demand/forecast and other load metric based questions.",
                "type": "continuous",
                "agg_default": "sum"
            },
            "area": {
                "description": (
                    "Land area of the county in square kilometers. "
                    "Use for: population density, land area, geographic size, density calculations. "
                    "Synonyms: county area, land area, square kilometers, geographic area."
                ),
                "type": "continuous",
                "agg_default": "mean"
            },
            "total_pop": {
                "description": "Total county population",
                "type": "continuous",
                "agg_default": "sum"
            },
            "hdd65": {
                "description": (
                    "Heating degree days at 65°F threshold. "
                    "Measures cumulative cold exposure below 65°F per day. "
                    "A proxy for extreme winter cold days, cold weather events, and heating demand intensity. "
                    "Synonyms: cold days, winter cold days, extreme cold events, heating demand days."
                ),
                "type": "ordinal",
                "agg_default": "count"
            },
            "cdd65": {
                "description": (
                    "Cooling degree days at 65°F threshold. "
                    "Measures cumulative heat exposure above 65°F per day. "
                    "A proxy for extreme summer heat days, hot weather events, and heat wave intensity. "
                    "Synonyms: heat days, summer heat days, extreme heat events, hot days."
                ),
                "type": "ordinal",
                "agg_default": "count"
            },
            "tavg_k": {
                "description": (
                    "Daily average temperature in Kelvin. "
                    "General temperature level indicator. "
                    "Synonyms: average temperature, mean temperature, daily temperature."
                ),
                "type": "continuous",
                "agg_default": "mean"
            },
            "tmin_k": {
                "description": (
                    "Daily minimum temperature in Kelvin. "
                    "Captures coldest point of the day. "
                    "Synonyms: minimum temperature, overnight temperature, low temperature."
                ),
                "type": "continuous",
                "agg_default": "mean"
            },
            "dpt_morning_k_mean": {
                "description": (
                    "Morning dew point temperature in Kelvin. "
                    "Measures atmospheric moisture in the morning. "
                    "Synonyms: morning humidity, morning moisture, dew point morning."
                ),
                "type": "continuous",
                "agg_default": "mean"
            },
            "dpt_afternoon_k_mean": {
                "description": (
                    "Afternoon dew point temperature in Kelvin, simple spatial area mean across county. "
                    "Measures atmospheric moisture levels in the afternoon. "
                    "Synonyms: afternoon humidity, afternoon dew point, afternoon moisture, heat index proxy."
                ),
                "type": "continuous",
                "agg_default": "mean"
            },
            "spfh_peak_kgkg_mean": {
                "description": (
                    "Peak daily specific humidity in kg/kg. "
                    "Measures maximum moisture content in the atmosphere per day. "
                    "Higher values indicate more humid conditions associated with heat stress. "
                    "Synonyms: peak humidity, maximum humidity, daily humidity peak, moisture peak, heat stress indicator."
                ),
                "type": "continuous",
                "agg_default": "max"
            },
            "cloud_cover_pct_mean": {
                "description": (
                    "Daily mean cloud cover. "
                    "Measures fraction of sky covered by clouds per day. "
                    "Affects solar radiation and temperature extremes. "
                    "Synonyms: cloud coverage, sky cover, overcast percentage, solar obstruction."
                ),
                "type": "continuous",
                "agg_default": "mean"
            },
            "wind_low_ms_mean": {
                "description": (
                    "Daily minimum wind speed in meters per second. "
                    "Captures calmest wind conditions of the day. "
                    "Low wind speeds associated with heat retention and poor air quality. "
                    "Synonyms: minimum wind speed, calm wind, low wind conditions, wind minimum."
                ),
                "type": "continuous",
                "agg_default": "mean"
            },
            "wind_peak_ms_mean": {
                "description": (
                    "Daily peak wind speed in meters per second, simple spatial area mean across county. "
                    "Captures strongest wind conditions of the day. "
                    "Associated with wildfire risk and grid stress events. "
                    "Synonyms: maximum wind speed, peak wind, wind gust, high wind conditions, wind peak."
                ),
                "type": "continuous",
                "agg_default": "max"
            },
            "cuml_utility_cap": {
                "description": (
                    "Daily cumulative utility-scale generation capacity online in MW, per county. "
                    "Requires time_window_filter then aggregation to summarize across the period. "
                    "Synonyms: utility capacity, generation capacity, installed capacity, grid capacity."
                ),
                "type": "continuous",
                "agg_default": "sum"
            },
            "per_capita_personal_income_adjusted": {
                "description": "Per capita personal income adjusted for inflation. "
                               "Primary income feature for the dataset. "
                               "Use for: household income, income levels, income per capita, income brackets, "
                               "median income, income demographics, affordability queries.",
                "type": "continuous",
                "agg_default": "mean"
            },
            "bev": {
                "description": "Registered BEV population in the county",
                "type": "continuous",
                "agg_default": "sum"
            },
        }

    def build_operator_registry(self):
        self.operator_registry = {
            "time_window_filter": {
                "description": "Retrieve rows for specified counties and date range",
                "input_type": "raw",
                "output_type": "row_set",
                "valid_intents": None,  # valid for all intents
                "transitions": {"extreme_event_subset", "aggregation"},
                "terminal_for_output_types": {"row_set"},
                "agg_metric": None,
            },
            "extreme_event_subset": {
                "description": "Filter rows to extreme events (95th percentile threshold). "
                               "For retrieving multiple threshold-crossing records, not single values.",
                "input_type": "row_set",
                "output_type": "row_set",
                "valid_intents": {"threshold_exceedance"},
                "transitions": {"aggregation"},
                "terminal_for_output_types": {"row_set"},
                "agg_metric": None,
            },
            "aggregation": {
                "description": "Summarize values across time or counties. "
                               "metric: max=peak/highest, mean=average/typical, sum=total, min=lowest, count=how many",
                "input_type": "row_set",
                "output_type": "scalar",
                "valid_intents": None,
                "transitions": {"normalization"},
                "agg_metric": {"max", "min", "mean", "sum", "count", "median"},
                "terminal_for_output_types": {"scalar", "row_set"}
            },
            "normalization": {
                "description": "Compute ratio or relative metric between two scalar features (e.g. demand/capacity)",
                "input_type": "scalar",
                "output_type": "ratio",
                "valid_intents": {"ratio", "relative_comparison"},
                "transitions": set(),
                "agg_metric": None,
                "terminal_for_output_types": {"ratio"}
            },
        }
        self.operator_transitions = {
            None: {"time_window_filter"},
            **{op: meta["transitions"] for op, meta in self.operator_registry.items()}
        }

        self.operator_definitions = {
            op: meta["description"] for op, meta in self.operator_registry.items()
        }

    def generate_canonical_response(self, query, input_schema=QueryClassification):
        model_id = "us.anthropic.claude-sonnet-4-6"
        sys_prompt, user_prompt = self.generate_canonical_prompt(query)
        schema = input_schema.model_json_schema()
        with self.bedrock_lock:
            response = self.claude_rt_bdrck.converse(
                modelId=model_id,
                system=[{"text": sys_prompt}],
                messages=[
                    {"role": "user", "content": [{"text": user_prompt}]}
                ],
                inferenceConfig={"maxTokens": 2048, "temperature": 0.1},
                toolConfig={
                    "tools": [{
                        "toolSpec": {
                            "name": "query_normalization",
                            "description": "Convert the question into structured JSON format. ",
                            "inputSchema": {"json": schema},
                        }
                    }],
                    "toolChoice": {"tool": {"name": "query_normalization"}}
                }
            )
            result = response["output"]["message"]["content"][0]["toolUse"]["input"]

        return input_schema(**result)

    def generate_canonical_prompt(self, query):
        c_sys_prompt = (
            "Extract the canonical information need from this query as a structured"
            "JSON object. Strip away phrasing, synonyms, and surface variation."
            "Classify the question into exactly ONE subtype:\n\n"
            "Here are the classification rules:\n"
            "1. Definitional: Asks for a definition, meaning, or content of a term, concept, or document.\n"
            "   - Triggered by: 'what is', 'what are', 'define', 'which databases', 'what sources', \n"
            "     'what methods', 'what criteria', 'what standards'\n"
            "   - Use when asking about data sources, systems, platforms, or methodologies\n"
            "2. Descriptive: Asks to describe, summarize, or explain patterns/trends from data. No numeric calculation.\n"
            "   - Also use for: 'which sources provide', 'what platforms offer', 'which databases contain'\n"
            "   - These are descriptive questions about systems/sources, not database lookups\n"
            "3. Quantitative_Causal: causal relationship expressible as a numeric estimate, "
            "     coefficient, or chart (e.g. 'relationship between X and Y', 'impact of X on Y value').\n"
            "4. Qualitative_Causal: causal relationship best described in text "
            "     (e.g. 'effect of X on practice/method/behavior', 'how X changed Y process').\n"
            "     Triggered by: 'effect of', 'relationship between', 'impact of', 'how X affects Y'.\n"
            "5. Comparative: Asks to compare, rank, or assess entities using qualitative or policy-based criteria.\n"
            "   - Use when ranking involves planning documents, frameworks, or qualitative thresholds.\n"
            "6. Computational: Asks for a numeric result, aggregate, or filtered metric from structured data.\n"
            "   - Use when ranking is purely by numeric value.\n"
            "   - Use when explicit calculation is required in addition to retrieval.\n"
            "7. Counterfactual: Asks what would happen under a hypothetical change.\n"
            "   - Triggered by: 'what if', 'had been', 'would have', 'if X changed'.\n"
            "   - Always takes priority over CAUSAL.\n\n"
            "8. Historical_Retrieval: Asks to ONLY retrieve specific structured/tabular data values.\n"
            "   - Triggered by: 'retrieve the records', 'show me the values', 'list the data', 'what days', 'which dates'\n"
            "   - Also use for: 'which counties had highest X', 'top counties by X', "
            "   'ranking of counties' — these retrieve raw data\n"
            "   - Do NOT use Computational for ranking queries\n"
            "   - Must reference specific time periods, counties, or measurable thresholds\n"
            "   - Do NOT use for: questions about data sources, methods, databases, or systems\n"
            "   - Do NOT use for: 'which databases', 'what sources', 'which platforms'\n"
            "  A. The question explicitly names a historical year before and excluding 2024 (2018, 2020, 2021, etc.) OR\n"
            "     uses unambiguous historical language ('last X years', 'recently')\n"
            "9. Future_Retrieval — use ONLY if ALL of the following are true:\n"
            "  A. The question explicitly names a future year after and including 2024 (2024, 2026, 2033, etc.) OR\n"
            "     uses unambiguous future forecast language ('will be', 'forecast for', 'projected to')\n"
            "  B. The answer requires only future load forecasting values.\n"

            "Priority order when rules overlap: COUNTERFACTUAL > COMPARATIVE > COMPUTATIONAL > DESCRIPTIVE > RETRIEVAL > PREDICTIVE\n"
        )
        c_user_prompt = (
            "<input>"
            f"Query: {query}"
            "</input>"
            "<output_format>"
            "Extract the following fields: "
            "classification (question type), "
            "concept (core concept), "
            "time_period, "
            "geography_level (must be one of: state, county, city, national — "
            "e.g. 'California' is a state not a county, "
            "'Los Angeles' could be a city or county — be precise), "
            "geography_name (the actual name), "
            "entity (what is being measured)"
            "</output_format>"
        )
        return c_sys_prompt, c_user_prompt

    def orchestrate_explanatory_tools(self):
        def node(state: ExpSubgraphState):
            print("Orchestrating explanatory tools")
            routes = []
            print(state["internal_routing_input"])
            for query, cls in state["internal_routing_input"].items():
                if cls.classification in {"Historical_Retrieval", "Computational"}:
                    routes.append({"subquery": query, "query_type": cls.classification, "route": "ToT_reasoning_agent",
                                   "canonical": state["canonical"][query]})
                elif cls.classification == "Future_Retrieval":
                    routes.append({"subquery": query, "query_type": cls.classification, "route": "Predictive_agent",
                                   "canonical": state["canonical"][query]})
                elif cls.classification in {"Qualitative_Causal", "Descriptive", "Definitional", "Comparative"}:
                    routes.append({"subquery": query, "query_type": cls.classification, "route": "Collect_results",
                                   "canonical": state["canonical"][query]})
                elif cls.classification == "Quantitative_Causal":
                    routes.append({"subquery": query, "query_type": cls.classification, "route": "ToT_reasoning_agent",
                                   "needs_graph": True, "canonical": state["canonical"][query]})
                elif cls.classification == "Counterfactual":
                    routes.append({"subquery": query, "query_type": cls.classification, "route": "unsupported",
                                   "canonical": state["canonical"][query]})
                else:
                    routes.append(
                        {"subquery": query, "query_type": cls.classification, "route": "unsupported"})
            print("Routes:", routes)
            # valid_routes = [r for r in routes if r["route"] != "unsupported"]
            return {
                "internal_routing_output": routes,
            }
        return node

    def build_pruning_schema(self, features: list) -> type:
        fields = {f: (bool, ...) for f in features}
        model = create_model("FeaturePruningOutput", **fields)
        return model.model_json_schema()

    def get_excluded_operators_for_intent(self, intent: QueryIntent) -> list[str]:
        return [
            op for op, meta in self.operator_registry.items()
            if meta["valid_intents"] is not None
            and intent.primary_intent not in meta["valid_intents"]
        ]

    def get_valid_operators_for_intent(self, intent: QueryIntent) -> list[str]:
        return [
            op for op, meta in self.operator_registry.items()
            if meta["valid_intents"] is None
            or intent.primary_intent in meta["valid_intents"]
        ]

    def classify_query_intent(self, query):
        schema = QueryIntent.model_json_schema()
        feature_glossary_str = "\n".join([
            f"- {name}: {meta['description']}"
            for name, meta in self.feature_glossary.items()
        ])
        response = self.claude_rt_bdrck.converse(
            modelId="us.anthropic.claude-sonnet-4-6",
            system=[{"text":
                     "You are a query intent classifier for a climate data retrieval pipeline.\n"
                     "Available intents: ratio, peak, count, sum, threshold_exceedance, trend, retrieve, average\n"

                     "Identify the main variable(s) mentioned in the query. "
                     "The variable(s) must be the EXACT feature name from this list that the query is asking about:\n"
                     "total_daily_electricity_usage, pred_total_daily_electricity_usage, hdd65, "
                     "cdd65, tavg_k, tmin_k, dpt_morning_k_mean, "
                     "dpt_afternoon_k_mean, spfh_peak_kgkg_mean, cloud_cover_pct_mean, wind_low_ms_mean, "
                     "wind_peak_ms_mean, cuml_utility_cap, per_capita_personal_income_adjusted, "
                     "bev, area, total_pop\n"
                     " For time_period, always express month ranges using full month names, never:"
                     "- Season names ('winter', 'summer')\n"
                     "- Quarter notation ('Q1', 'Q4')\n"
                     "- Abbreviations ('Nov', 'Feb')\n"

                    "Correct:   2018–2023, November through February\n"
                     "Incorrect: 2018–2023, winter months\n"
                     "Incorrect: 2018–2023, Nov–Feb\n"

                     "Feature glossary to help map query language to exact feature names:\n"
                     f"{feature_glossary_str}\n\n"

                     "Intent definitions:\n"
                     "- ratio: query compares two metrics against each other (hot vs cold, demand vs capacity)\n"
                     "- For population density queries → concept='total_pop', secondary_concept='area', primary_intent='ratio', output_type='ratio'\n"
                     "- peak: query asks for maximum OR minimum single value (e.g. 'what was the peak demand', 'what was the lowest income')\n"
                     "- peak is NOT appropriate for 'which county had highest X' — use retrieve instead\n"
                     "- sum: query asks for total value, sum of values\n"
                     "- count: query asks how many days, events, occurrences\n"
                     "- threshold_exceedance: query asks which/when values crossed a threshold or extreme level\n"
                     "- trend: query asks for change over time, average, typical\n"
                     "- retrieve: query asks to list, show, retrieve raw records, OR asks for year-over-year, month-over-month, or time series data\n"
                     "- retrieve: also use when query asks 'which counties had highest X', 'top counties by X', 'ranking of counties by X'\n"
                     "- average: query asks for mean, typical, average value\n"
                     "- correlation: query asks for statistical relationship, association, or correlation between two variables\n\n"


                     "agg_direction field:\n"
                     "- 'min' if query asks for minimum/lowest\n"
                     "- 'max' if asking for maximum/highest/peak\n"
                     "- 'mean' if asking for average\n"
                     "- 'sum' if asking for total/cumulative\n"
                     "- 'null' if not applicable\n\n"

                     "requires_group_by and group_by_field:\n"
                     "- requires_group_by=true when query asks for a breakdown or comparison ACROSS multiple counties or time periods\n"
                     "- Examples that require group_by:\n"
                     "- 'which county has highest/lowest X' → primary_intent='average', output_type='scalar', "
                     "  requires_group_by=True, group_by_field='county'\n"
                     "- Do NOT use retrieve for these — use average or peak with requires_group_by=True\n"
                     "  'Which county had the most BEVs?' → requires_group_by=true, group_by_field='county'\n"
                     "  'How did load change year over year?' → requires_group_by=true, group_by_field='year'\n"
                     "  'Show monthly average temperature' → requires_group_by=true, group_by_field='month'\n"
                     "- requires_group_by=false when query asks for a single county or aggregate value\n"
                     "- group_by_field options: 'county', 'year', 'month', null\n\n"

                     "requires_comparison field:\n"
                     "- true when query asks for highest AND lowest, or compares two or more entities\n"
                     "- Examples: 'which county has highest and lowest income', 'compare SF and LA'\n\n"

                     "Output type mapping:\n"
                     "- ratio intent → output_type: ratio\n"
                     "- correlation intent → output_type: row_set\n"
                     "- trend intent → output_type: row_set\n"
                     "- average intent without group_by → output_type: scalar\n"
                     "- average intent with requires_group_by=True → output_type: row_set\n"
                     "- peak, sum, count without group_by → output_type: scalar\n"
                     "- peak, sum, count with requires_group_by=True → output_type: row_set\n"
                     "- threshold_exceedance, retrieve intent → output_type: row_set\n"
                     }],
            messages=[{"role": "user", "content": [
                {"text": f"Classify this query: {query}"}]}],
            inferenceConfig={"maxTokens": 512, "temperature": 0.0},
            toolConfig={
                "tools": [{"toolSpec": {
                    "name": "classify_intent",
                    "description": "Classify the query intent",
                    "inputSchema": {"json": schema}
                }}],
                "toolChoice": {"tool": {"name": "classify_intent"}}
            }
        )

        result = response["output"]["message"]["content"][0]["toolUse"]["input"]
        return QueryIntent(**result)

    def generate_tot_plan_cache_key(self, query):
        query_intent = self.classify_query_intent(query)
        plan_determinants = {
            "intent": query_intent.primary_intent,
            "concept": query_intent.concept,
            "output_type": query_intent.output_type,
            "requires_comparison": query_intent.requires_comparison,
            "requires_threshold_filter": query_intent.requires_threshold_filter,
            "agg_direction": query_intent.agg_direction,
            "requires_group_by": query_intent.requires_group_by,
            "group_by_field": query_intent.group_by_field,
        }
        if query_intent.concept == "multiple" and query_intent.secondary_concept:
            plan_determinants["secondary_concept"] = query_intent.secondary_concept

        cache_key = hashlib.sha256(json.dumps(
            plan_determinants, sort_keys=True).encode()).hexdigest()

        return cache_key, plan_determinants, query_intent

    def params_from_canonical(self, canonical: dict) -> dict:
        time_period = canonical.get("time_period") or ""
        parsed = self.parse_time_period(time_period)  # now always a dict

        is_relative = any(
            word in time_period.lower()
            for word in ["last", "recent", "past", "previous"]
        ) and not parsed["start_year"]

        geography_name = canonical.get("geography_name")
        geography_level = canonical.get("geography_level")
        counties = []
        if geography_level in {"county", "city"} and geography_name:
            counties = [geography_name]

        return {
            "counties": counties,
            "start_year": parsed["start_year"],
            "end_year": parsed["end_year"],
            "start_month": parsed["start_month"],
            "end_month": parsed["end_month"],
            "start_day": parsed["start_day"],
            "end_day": parsed["end_day"],
            "date_is_exact": bool(parsed["start_year"] and parsed["end_year"]),
            "date_is_relative": is_relative
        }

    def parse_time_period(self, time_period: str) -> dict:

        time_period = (time_period or "").replace("–", "-").replace("—", "-")

        result = {
            "start_year": None, "end_year": None,
            "start_month": None, "end_month": None,
            "start_day": None, "end_day": None,
        }

        # Try full date parsing first (e.g. "Jan 1, 2018 to Jan 1, 2019")
        date_patterns = [
            r'(\w+ \d{1,2},?\s*\d{4})',
            r'(\d{1,2}/\d{1,2}/\d{4})',
            r'(\d{4}-\d{2}-\d{2})',
        ]
        for pattern in date_patterns:
            matches = re.findall(pattern, time_period)
            if len(matches) >= 2:
                try:
                    formats = ["%B %d, %Y", "%B %d %Y", "%m/%d/%Y", "%Y-%m-%d"]
                    dates = []
                    for m in matches[:2]:
                        for fmt in formats:
                            try:
                                dates.append(datetime.strptime(m.strip(), fmt))
                                break
                            except ValueError:
                                continue
                    if len(dates) == 2:
                        result.update({
                            "start_year": dates[0].year, "end_year": dates[1].year,
                            "start_month": dates[0].month, "end_month": dates[1].month,
                            "start_day": dates[0].day, "end_day": dates[1].day,
                        })
                        return result
                except Exception:
                    continue

        # Extract month range — handles "November through February", "May to August"
        month_names = {m.lower(): i for i, m in enumerate(
            calendar.month_name) if m}
        month_keys = '|'.join(month_names.keys())
        month_match = re.search(
            rf'\b({month_keys})\b.*?\b({month_keys})\b',
            time_period.lower()
        )
        if month_match:
            result["start_month"] = month_names[month_match.group(1)]
            result["end_month"] = month_names[month_match.group(2)]

        # Extract year range
        years = re.findall(r'\b(20\d{2}|19\d{2})\b', time_period)
        if len(years) >= 2:
            result["start_year"] = int(years[0])
            result["end_year"] = int(years[-1])
        elif len(years) == 1:
            result["start_year"] = int(years[0])
            result["end_year"] = int(years[0])

        return result

    def plan(self) -> ExpSubgraphState:
        def node(state: ExpSubgraphState):
            subquery = state["subquery"]
            canonical = state.get("canonical", {})

            query_params = self.params_from_canonical(canonical)

            cache_key, plan_determinants, query_intent = self.generate_tot_plan_cache_key(
                subquery)

            query_intent.geography_level = canonical.get("geography_level")
            query_intent.geography_name = canonical.get("geography_name")
            print(query_intent)

            plan_cached = self.cache.get_tot_plan(cache_key)
            if plan_cached:  # IF THE TOT PLAN IS IN THE CACHE WE CAN SKIP THIS STEP

                print(f"Retrieved plan from cache for: {subquery}")
                print(f"Retrieved plan: {plan_cached}")

                return {
                    "subquery_results": [{
                        "subquery": subquery,
                        "query_type": state["query_type"],
                        "needs_graph": state["query_type"] == "Quantitative_Causal",
                        "subquery_plan": plan_cached,
                        "query_params": query_params,
                        "canonical": canonical
                    }],
                    "provenance": {
                        "operator_trace": [{
                            "subquery": subquery,
                            "steps": plan_cached
                        }]
                    }
                }
            else:  # IF TOT PLAN IS NOT IN THE CACHE WE NEED TO SOLVE THIS QUESTION

                print(f"No plan found in cache for: {subquery}")

                # Plan and initialize pruned tree
                tot = ToTReasoner(
                    client=self.client,
                    feature_taxonomy=self.feature_taxonomy,
                    feature_glossary=self.feature_glossary,
                    operator_transitions=self.operator_transitions,
                    operator_definitions=self.operator_definitions,
                    operator_registry=self.operator_registry,
                )
                root, feature_set = tot.construct_tree(subquery)
                schema = self.build_pruning_schema(
                    list(self.feature_glossary.keys()))
                sys_prompt, user_prompt = tot.generate_pruning_prompt(
                    subquery, feature_set)
                feature_relevance = tot.generate_scores_level_1(
                    sys_prompt, user_prompt, schema)

                tot.prune_tree_on_relevance(feature_relevance, root)

                if not root.children:
                    print(
                        f"All children pruned for: {subquery} → routing to document_lookup")
                    return {
                        "subquery_results": [{
                            "subquery": subquery,
                            "query_type": state["query_type"],
                            "needs_graph": state["query_type"] == "Quantitative_Causal",
                            "subquery_plan": [{"operator": "document_lookup"}],
                            "query_params": query_params,
                            "canonical": canonical
                        }]
                    }

                valid_ops = self.get_valid_operators_for_intent(query_intent)
                excluded_ops = self.get_excluded_operators_for_intent(
                    query_intent)

                # Traverse and build tree
                tot.traverse_expand_tree(valid_ops, excluded_ops, query_intent)

                # Select best path from the terminal node
                plan = []
                cacheable_plan = []

                if tot.sufficient_terminal is not None:
                    for app_op in tot.sufficient_terminal.record["applied_operators"]:
                        plan.append({
                            "operator": app_op.operator,
                            "input_features": app_op.input_features,
                            "output_feature": app_op.output_features,
                            "agg_metric": app_op.agg_metric,
                            "params": app_op.params
                        })
                        cacheable_plan.append({
                            "operator": app_op.operator,
                            "input_features": app_op.input_features,
                            "output_feature": app_op.output_features,
                            "agg_metric": app_op.agg_metric,
                        })
                    # query_params = self.get_query_params(subquery)

                    self.cache.set_tot_plan(
                        cache_key, plan_determinants, cacheable_plan)
                else:
                    print(f"No sufficient terminal found for: {subquery}")
            return {
                "subquery_results": [{
                    "subquery": subquery,
                    "query_type": state["query_type"],
                    "needs_graph": state["query_type"] == "Quantitative_Causal",
                    "subquery_plan": plan,
                    "query_params": query_params,
                    "canonical": canonical
                }],
                "provenance": {
                    "operator_trace": [{
                        "subquery": subquery,
                        "steps": plan
                    }]
                }
            }
        return node

    # def route_after_selection(self) -> str:
    #     def router(state: ExpSubgraphState):
    #
    #         print("In action router: ", state.get("reasoning"))
    #         paths = []
    #         results = state.get("subquery_results", [])
    #
    #         needs_db = any(
    #             any(step["operator"] != "document_lookup"
    #                 for step in sub_req.get("subquery_plan", []))
    #             for sub_req in results
    #         )
    #         needs_s3 = any(
    #             any(step["operator"] == "document_lookup"
    #                 for step in sub_req.get("subquery_plan", []))
    #             for sub_req in results
    #         )
    #         if needs_db:
    #             paths.append(Send("DynamoDB_retrieval", state))
    #         if needs_s3:
    #             paths.append(Send("Unstructured_retrieval", state))
    #         if not paths:
    #             paths = [Send("Collect_final", state)]
    #         return paths
    #         # if needs_db and needs_s3:
    #         #     return "both"
    #         # elif needs_db:
    #         #     return "DynamoDB_retrieval"
    #         # else:
    #         #     return "Unstructured_retrieval"
    #     return router

    def structured_operations(self):
        def node(state: ExpSubgraphState):
            print("In structured operations")
            sub_res = state.get("subquery_results", [])
            results = {}

            for result in sub_res:
                query_type = result["query_type"]
                feature_data = {}
                extreme_applied = False
                if query_type not in {"Computational", "Historical_Retrieval", "Quantitative_Causal"}:
                    continue
                subquery = result["subquery"]
                params = result["query_params"]
                if isinstance(params, dict):
                    params = QueryParams(**params)
                plan = result["subquery_plan"]

                # Extract month filter from params once, reuse across steps
                start_month = getattr(params, "start_month", None)
                end_month = getattr(params, "end_month", None)

                def month_filter(df):
                    """Apply month filtering with wrap-around support for winter ranges"""
                    if not start_month or not end_month:
                        return df
                    if df.empty:
                        return df
                    months_col = pd.to_datetime(df['date']).dt.month
                    if start_month <= end_month:
                        # Normal range: May(5) → August(8)
                        return df[months_col.between(start_month, end_month)]
                    else:
                        # Wrap-around: November(11) → February(2)
                        return df[(months_col >= start_month) | (months_col <= end_month)]

                data = None
                start_date = f"{params.start_year}-01-01" if params.start_year else "2018-01-01"
                end_date = f"{params.end_year}-12-31" if params.end_year else "2023-12-31"
                # start_date, end_date = self.build_date_range(params)
                has_normalization = any(
                    step["operator"] == "normalization" for step in plan)
                accumulated = {} if has_normalization else None
                for step in plan:
                    print(f"Executing step: {step}")
                    operator = step["operator"]
                    if operator == "time_window_filter":
                        raw_features = [get_base_feature(
                            f) for f in step["input_features"]]
                        raw_features = [
                            f for f in raw_features if f in self.dynamo_tool.hist_features]
                        if not raw_features:
                            print(
                                f"[structured_ops] No valid features found for step: {step}, skipping subquery: {subquery}")
                            break
                        known_counties = set(self.dynamo_tool.all_counties)
                        county_names = [c.replace(' County', '').replace(', California', '').replace(', CA', '').strip()
                                        for c in params.counties] if params.counties else None
                        if county_names:
                            county_names = [
                                c for c in county_names if c in known_counties]
                            if not county_names:
                                county_names = None
                        data = self.dynamo_tool.time_window_filter(
                            features=raw_features,
                            start_date=start_date,
                            end_date=end_date,
                            counties=county_names,
                        )

                        # Apply month filter from query_params (replaces step.get("params").get("months"))
                        data = month_filter(data)

                        # Step-level month override still respected if present
                        # (e.g. operator explicitly specifies months different from canonical)
                        step_months = step.get("params", {}).get("months")
                        if step_months and not data.empty:
                            data['date'] = pd.to_datetime(data['date'])
                            data = data[data['date'].dt.month.isin(
                                step_months)]
                        for f in raw_features:
                            #feature_data[f] = data
                            cols = ["county", "date", f] if "county" in data.columns else [f]
                            feature_data[f] = data[[c for c in cols if c in data.columns]]
                    elif operator == "extreme_event_subset":
                        raw_features = [get_base_feature(
                            f) for f in step["input_features"]]
                        step_params = step.get("params") or {}
                        direction = step_params.get(
                            "direction", step_params.get("type", "high"))
                        percent = step_params.get(
                            "percentile_threshold", step_params.get("percent", 95))
                        data = self.dynamo_tool.extreme_event_subset(
                            data, input_features=raw_features, direction=direction, percent=percent
                        )
                        extreme_applied = True

                    elif operator == "aggregation":
                        raw_features = [get_base_feature(
                            f) for f in step["input_features"]]
                        raw_features = [f.lower() for f in raw_features]
                        agg_metric = step["agg_metric"]
                        group_by = step.get("group_by", None)
                        stock_features = {
                            "bev", "cuml_utility_cap", "total_pop"}
                        degree_day_features = {"cdd65", "hdd65"}

                        if group_by == 'year':
                            data["year"] = pd.to_datetime(data["date"]).dt.year
                            agg_result = data.groupby("year")[raw_features].agg(
                                agg_metric).reset_index()
                        elif group_by == 'month':
                            data["month"] = pd.to_datetime(
                                data["date"]).dt.month
                            agg_result = data.groupby("month")[raw_features].agg(
                                agg_metric).reset_index()
                        elif group_by == "county":
                            effective_metric = "mean" if agg_metric in {
                                "max", "min"} else agg_metric
                            agg_result = self.dynamo_tool.aggregation(
                                data, raw_features, effective_metric, group_by="county")
                            if params.requires_comparison:
                                feature_col = raw_features[0]
                                agg_result = pd.DataFrame({
                                    "county": [result[feature_col].idxmax(), agg_result[feature_col].idxmin()],
                                    "rank": ["highest", "lowest"],
                                    feature_col: [
                                        agg_result[feature_col].max(), agg_result[feature_col].min()]
                                })
                        elif "county" in data.columns and data["county"].nunique() > 1:
                            # multi-county comparison — preserve per-county breakdown
                            if agg_metric == "sum" and any(f in stock_features for f in raw_features):
                                agg_result = data.sort_values("date").groupby(
                                    "county")[raw_features].last().reset_index()
                            elif agg_metric == "count" and any(f in degree_day_features for f in raw_features):
                                agg_result = data.groupby("county").apply(
                                    lambda g: pd.Series({
                                        f: (pd.to_numeric(
                                            g[f], errors='ignore') > 0).sum()
                                        for f in raw_features if f in g.columns
                                    })
                                ).reset_index()
                            else:
                                agg_result = data.groupby("county")[raw_features].agg(
                                    agg_metric).reset_index()

                        elif agg_metric == "count" and any(f in degree_day_features for f in raw_features) and not extreme_applied:
                            # single county/state — count days where degree-day > 0
                            agg_result = pd.DataFrame({
                                f: [(pd.to_numeric(data[f], errors='ignore') > 0).sum()]
                                for f in raw_features if f in data.columns
                            })

                        elif agg_metric == "sum" and any(f in stock_features for f in raw_features):
                            # stock features — last value per county then sum
                            last_vals = data.sort_values("date").groupby("county")[
                                raw_features].last()
                            agg_result = last_vals.sum().to_frame(name="sum")
                            agg_result.index.name = None

                        else:
                            agg_result = self.dynamo_tool.aggregation(
                                data, raw_features, agg_metric)
                        data = agg_result
                        # for f in raw_features:
                        #     feature_data[f] = agg_result
                        #
                        if accumulated is not None:
                            for col in raw_features:
                                if col in agg_result.columns:
                                    accumulated[col] = agg_result[col]
                                elif col in agg_result.index:
                                    accumulated[col] = agg_result.loc[col]
                            print(
                                f"accumulated keys after aggregation: {list(accumulated.keys())}")

                    elif operator == "normalization":
                        raw_features = [get_base_feature(
                            f) for f in step["input_features"]]
                        print(f"normalization raw_features: {raw_features}")
                        print(
                            f"accumulated keys at normalization: {list(accumulated.keys()) if accumulated else None}")
                        if accumulated:
                            for k, v in accumulated.items():
                                print(
                                    f"  accumulated[{k}]: {v}, type={type(v)}")
                        if len(raw_features) < 2:
                            print(
                                f"Normalization needs 2 features, got {raw_features}, skipping")
                            continue
                        numerator, denominator = raw_features[0], raw_features[1]
                        merged = pd.DataFrame(
                            {
                                numerator: [accumulated[numerator].iloc[0]],
                                denominator: [accumulated[denominator].iloc[0]]
                            }
                        )
                        data = self.dynamo_tool.normalization(
                            merged, numerator, denominator)

                if query_type == "Quantitative_Causal" and len(feature_data) > 1:
                    merged = None
                    seen_cols = set()
                    for f, df_f in feature_data.items():
                        if df_f is None or df_f.empty or "county" not in df_f.columns:
                            continue
                        data_cols = [c for c in df_f.columns if c not in {"county", "date"}]
                        # Skip if we already have all these data columns
                        if all(c in seen_cols for c in data_cols):
                            continue
                        seen_cols.update(data_cols)
                        if merged is None:
                            merged = df_f
                        else:
                            join_keys = ["county", "date"] if "date" in merged.columns and "date" in df_f.columns else [
                                "county"]
                            new_cols = [c for c in df_f.columns if c not in merged.columns]
                            if new_cols:
                                merged = merged.merge(df_f[join_keys + new_cols], on=join_keys, how="inner")
                    if merged is not None:
                        data = merged
                    # merged = None
                    # for f, df_f in feature_data.items():
                    #     if merged is None:
                    #         merged = df_f
                    #     if "county" not in df_f.columns:
                    #         continue
                    #     else:
                    #         # Merge on county+date if both have date, otherwise county only
                    #         join_keys = [
                    #             "county", "date"] if "date" in merged.columns and "date" in df_f.columns else ["county"]
                    #         merged = merged.merge(
                    #             df_f, on=join_keys, how="inner")
                    # if merged is not None:
                    #     data = merged
                results[subquery] = data.to_dict(
                    orient="records") if isinstance(data, pd.DataFrame) else data
                print("Subquery: ", subquery)
                print("Data: ", data)

            return {
                "tools": {
                    "tool_results": {
                        "structured_results": [
                            {"subquery": k, "answer": v}
                            for k, v in results.items()
                        ]
                    },
                    "tools_called": ["DynamoDB_retrieval"]
                }
            }
        return node

    # def build_date_range(self, params):
    #
    #     DATA_START = date(2018, 1, 1)
    #     DATA_END = date(2023, 12, 31)
    #     if params.date_is_relative:
    #         return DATA_START.strftime("%Y-%m-%d"), DATA_END.strftime("%Y-%m-%d")
    #
    #     start_year = params.start_year or DATA_START.year
    #     end_year = params.end_year or DATA_END.year
    #
    #     start_month = params.start_month or 1
    #     end_month = params.end_month or 12
    #
    #     start_day = params.start_day or 1
    #     end_day = params.end_day or calendar.monthrange(end_year, end_month)[1]
    #
    #     start_date = max(date(start_year, start_month, start_day), DATA_START)
    #     end_date = min(date(end_year, end_month, end_day), DATA_END)
    #
    #     return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")

    def route_after_dynamo(self):
        def router(state: ExpSubgraphState):
            needs_graph = state.get("needs_graph", False)
            has_structured_data = bool(
                state.get("tools", {})
                .get("tool_results", {})
                .get("structured_results")
            )
            if needs_graph and has_structured_data:
                return [Send("Graph_builder", state)]
            return [Send("final_barrier", state)]

            # check if unstructured retrieval is also needed
            # results = state.get("subquery_results", [])
            # needs_unstructured = any(
            #     any(step["operator"] == "document_lookup"
            #         for step in r.get("subquery_plan", []))
            #     for r in results
            # )
            #
            # if needs_unstructured:
            #     return "Unstructured_retrieval"
            # elif needs_graph and has_structured_data:
            #     return "Graph_builder"
            # else:
            #     return "internal_synthesis"

        return router

    def route_to_graph_or_synthesis(self):
        def router(state: ExpSubgraphState):

            needs_graph = state.get("needs_graph", False)
            has_structured_data = bool(
                state.get("tools", {})
                .get("tool_results", {})
                .get("structured_results")
            )
            if needs_graph and has_structured_data:
                return "Graph_builder"
            return "internal_synthesis"

        return router

    def collate_unstructured_information(self, unstructured_results):
        if not unstructured_results:
            return ""

        sections = []

        subquery_docs = unstructured_results.get("subquery_docs", {})
        for query, results in subquery_docs.items():
            context = "\n".join([
                f"[{doc['metadata']['doc_id']}, pg.{doc['metadata']['page_start']}-{doc['metadata']['page_end']}]\n{doc['text']}"
                for doc in results
            ])
            sections.append(f"Q: {query}\nContext:\n{context}")

        og_docs = unstructured_results.get("og_query_docs", {})
        for query, results in og_docs.items():
            context = "\n".join([
                f"[{doc['metadata']['doc_id']}, pg.{doc['metadata']['page_start']}-{doc['metadata']['page_end']}]\n{doc['text']}"
                for doc in results  # no unpacking here either
            ])
            sections.append(f"Q: {query}\nContext:\n{context}")

        return "\n\n".join(sections)

    def summarize_row_set(self, df: pd.DataFrame, features: list[str]) -> str:
        summary = []
        for feat in features:
            if feat not in df.columns:
                continue
            col = pd.to_numeric(df[feat], errors='ignore')
            summary.append(
                f"{feat}: min={col.min():.2f}, max={col.max():.2f}, "
                f"mean={col.mean():.2f}, counties={df['county'].nunique()}"
            )
        if 'date' in df.columns:
            summary.append(
                f"date range: {df['date'].min()} to {df['date'].max()}")
        return "\n".join(summary)

    def summarize_county_level(self, df: pd.DataFrame, feature: str, top_n: int = 10) -> str:
        county_summary = (
            df.groupby("county")[feature]
            .mean()
            .sort_values(ascending=False)
            .head(top_n)
        )
        return f"Top {top_n} counties by {feature}:\n" + county_summary.to_string()

    def collate_structured_information(self, structured_results):
        sections = []
        for res in structured_results:
            subquery = res["subquery"]
            answer = res["answer"]

            if not answer:
                sections.append(f"Q: {subquery}\nData: No data returned")
                continue

            # scalar result — pass directly
            if isinstance(answer, dict):
                sections.append(
                    f"Q: {subquery}\nResult: {json.dumps(answer, indent=2)}")
                continue

            # row-set result — summarize
            if isinstance(answer, list) and len(answer) > 50:
                df = pd.DataFrame(answer)
                features = [
                    c for c in df.columns if c not in {"county", "date"}]
                summary = self.summarize_row_set(df, features)

                # also add county-level summary if county exists
                if "county" in df.columns and features:
                    county_summary = self.summarize_county_level(
                        df, features[0], top_n=len(df["county"].unique()))
                    summary += f"\n\n{county_summary}"

                sections.append(f"Q: {subquery}\nSummary:\n{summary}")
            else:
                # small result — pass directly
                sections.append(
                    f"Q: {subquery}\nData:\n{json.dumps(answer, indent=2)}")

        return "\n\n".join(sections)

    def exp_internal_synthesis(self):
        def node(state: ExpSubgraphState):
            unstructured_context = self.collate_unstructured_information(
                state["tools"]["tool_results"].get("unstructured_results", []))
            structured_context = self.collate_structured_information(
                state["tools"]["tool_results"].get("structured_results", []))

            graph_outputs = state.get("graphs", {}).get("graph_output", [])

            return {
                "internal_output": {
                    "subgraph_output": {
                        "original_query": state["input"]["input"]["input"],
                        "unstructured_context": unstructured_context,
                        "structured_context": structured_context,
                        "structured_results_raw": state["tools"]["tool_results"].get("structured_results", []),
                        "predictive_context": state.get("predictions", {}).get("interpretation", None),
                        "graph_outputs": graph_outputs
                    }
                }
            }
        return node
