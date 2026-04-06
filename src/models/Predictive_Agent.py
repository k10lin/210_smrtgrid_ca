from typing import Optional, Literal

import hashlib
import boto3
from agentic_pipeline.Cache import PipelineCache
from agentic_pipeline.State import ExpSubgraphState
from agentic_pipeline.Bedrock_Utils import bedrock_converse, bedrock_invoke
from agentic_pipeline.DynamoDB_Tools import DynamoDB_Retrieval_Tool
from pydantic import BaseModel

class PredictiveIntent(BaseModel):
    time_period_start: Optional[str] = "2025-01-01"
    time_period_end: Optional[str] = "2040-12-31"
    geography_level: Optional[Literal["state", "county", "city", "national"]] = None
    geography_name: Optional[str] = None
    model: Optional[Literal["ssp245", "ssp370"]] = None

class Predictive_Agent:
    def __init__(self, cache: PipelineCache):
        self.nova_rt_bdrck = boto3.client("bedrock-runtime", region_name="us-east-1")
        self.pred_features = {'model', 'avg_pred_mwh', 'max_pred_mwh', 'std_pred_mwh'}
        self.dynamo_tool = DynamoDB_Retrieval_Tool()
        self.cache = cache

    def retrieve_predictions(self):
        def node(state: ExpSubgraphState):
            cache_key = hashlib.sha256(state["subquery"].encode()).hexdigest()
            predictive_intent = self.cache.get_predictive_intent(state["subquery"])
            if predictive_intent:
                print("Using cached predictive intent and processed data")
                intent = PredictiveIntent(**predictive_intent)
                processed_df = self.cache.get_predictive_processed_df(cache_key)

            else:
                intent = self.classify_predictive_intent(state["subquery"])
                counties = self.resolve_counties(intent)
                raw_data = self.extract_predictions(intent, counties)
                if raw_data.empty:
                    return {
                        "subquery_results": [{
                            "subquery": state["subquery"],
                            "query_type": state["query_type"],
                            "subquery_plan": [{"operator": "document_lookup"}],
                            "query_params": intent.model_dump()
                        }]
                    }
                print("Raw predictive data:")
                print(raw_data)
                processed_df = self.dynamo_tool.predict_call(raw_data)
                print("Processed predictive data:")
                print(processed_df)
                self.cache.set_predictive_intent(cache_key, intent)
                self.cache.set_predictive_processed_df(cache_key, processed_df)

            valid, eval_text = self.evaluate_predictions(state["subquery"], intent, processed_df)
            interpretation = self.interpret_predictions(state["subquery"], intent, processed_df) if valid else eval_text
            print("Interpretation:")
            print(interpretation)

            return {
                "predictions":{
                    "valid": valid,
                    "intent": intent.model_dump(),
                    "results": processed_df.to_dict(orient="records"),
                    "evaluation": eval_text,
                    "interpretation": interpretation
                }
            }
        return node

    def classify_predictive_intent(self, query):
        sys_prompt = (
            "<system>"
            "Extract structured intent from a forecasting query. "
            "Return only the JSON fields requested — no explanation."
            "</system>"
        )
        user_prompt = (
            "<input>"
            f"Query: {query}"
            "</input>"
            "<output_format>"
            "Extract: time_period_start (YYYY-MM-DD), time_period_end (YYYY-MM-DD), "
            "geography_level (state | county | city | national), "
            "geography_name (actual name or null), "
            "model (ssp245 | ssp370 | null — only set if user explicitly specifies a scenario, "
            "otherwise null to return both). "
            "Default time range to 2025-01-01 to 2040-12-31 if not specified."
            "</output_format>"
        )

        schema = PredictiveIntent.model_json_schema()
        response = bedrock_converse(
            self.nova_rt_bdrck,
            modelId="us.amazon.nova-premier-v1:0",
            system=[{"text": sys_prompt}],
            messages=[{"role": "user", "content": [{"text": user_prompt}]}],
            inferenceConfig={"maxTokens": 256, "temperature": 0.0},
            toolConfig={
                "tools": [{
                    "toolSpec": {
                        "name": "predictive_intent",
                        "description": "Extract predictive query intent",
                        "inputSchema": {"json": schema}
                    }
                }],
                "toolChoice": {"tool": {"name": "predictive_intent"}}
            }
        )
        result = response["output"]["message"]["content"][0]["toolUse"]["input"]
        return PredictiveIntent(**result)

    def resolve_counties(self, intent: PredictiveIntent) -> list | None:
        """Map geography to county list for DynamoDB query."""
        if intent.geography_level is None or intent.geography_name is None:
            return None  # all counties
        if intent.geography_level == "county":
            return [intent.geography_name]
        if intent.geography_level in ("city", "state"):
            return [intent.geography_name]
        return None

    def extract_predictions(self, intent, counties):
        # Tool call
        raw_df = self.dynamo_tool.time_window_filter(
            features=self.pred_features,
            start_date=intent.time_period_start,
            end_date=intent.time_period_end,
            counties=counties,
            predict=True
        )
        if intent.model and not raw_df.empty:
            raw_df = raw_df[raw_df["model"] == intent.model]

        return raw_df

    def evaluate_predictions(self, query, intent, df):
        summary = df.to_string(index=False, max_rows=5)
        sys_prompt = (
            "<system>"
            "You are evaluating whether forecast model outputs correctly answer a query."
            "</system>"
        )
        user_prompt = (
            f"<task>"
            f"If no geography was specified, the scenario data is for all counties. Assess whether the correct variables, "
            f"geography and time period were selected to answer the query.\n"
            f"Write 20-30 words on whether the forecast data is appropriate, or explain any limitations."
            f"</task>"
            f"<input>"
            f"Query: {query}\n"
            f"Time range: {intent.time_period_start} to {intent.time_period_end}\n"
            f"Geography: {intent.geography_name} ({intent.geography_level})\n"
            f"Sample results:\n{summary}"
            f"</input>"
            f"<output_format>valid: true/false\nreason: <20-30 word explanation></output_format>"
        )
        response = bedrock_converse(
            self.nova_rt_bdrck,
            modelId="us.amazon.nova-premier-v1:0",
            system=[{"text": sys_prompt}],
            messages=[{"role": "user", "content": [{"text": user_prompt}]}],
            inferenceConfig={"maxTokens": 128, "temperature": 0.0},
        )
        text = response["output"]["message"]["content"][0]["text"].strip()
        valid = "valid: true" in text.lower()
        return valid, text

    def interpret_predictions(self, query, intent, df):
        summary = df.to_string(index=False)

        sys_prompt = (
            "<system>"
            "You are interpreting climate energy forecast predictions to answer a user query. "
            "Focus on trends, magnitude, and what the numbers mean in plain language. The units for load forecasts are MWh."
            "</system>"
        )
        user_prompt = (
            f"<task>"
            f"Interpret the forecast results below to answer the query. "
            f"Highlight differences between SSP245 and SSP370 scenarios if both present. "
            f"Be concise — 3 to 5 sentences."
            f"</task>"
            f"<input>"
            f"Query: {query}\n"
            f"Time range: {intent.time_period_start} to {intent.time_period_end}\n"
            f"Geography: {intent.geography_name} ({intent.geography_level})\n"
            f"Forecast results:\n{summary}"
            f"</input>"
        )

        response = bedrock_converse(
            self.nova_rt_bdrck,
            modelId="us.amazon.nova-premier-v1:0",
            system=[{"text": sys_prompt}],
            messages=[{"role": "user", "content": [{"text": user_prompt}]}],
            inferenceConfig={"maxTokens": 256, "temperature": 0.0},
        )
        return response["output"]["message"]["content"][0]["text"]



