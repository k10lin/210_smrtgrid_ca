import json

from agentic_pipeline.Bedrock_Utils import bedrock_converse, bedrock_invoke
from agentic_pipeline.State import ExpSubgraphState
from agentic_pipeline.State import ParentState
import boto3
import uuid
import asyncio

class Output_Generation:
    def __init__(self):
        self.claude_rt_bdrck = boto3.client("bedrock-runtime", region_name="us-east-1")
        self.dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
        self.table = self.dynamodb.Table('Final_state_logging') # change to Final_state_logging_EVALS for gold set q/a

    def parent_synthesis(self) -> ParentState:
        def node(state: ParentState):
            # query = state["input"]["query"]
            unstructured_context = state["explanatory"]["internal_output"]["subgraph_output"].get("unstructured_context", None)
            structured_context = state["explanatory"]["internal_output"]["subgraph_output"].get("structured_context", None)
            predictive_context = state["explanatory"]["internal_output"]["subgraph_output"].get("predictive_context", None)
            routed_subqueries = []
            for routing in state["explanatory"]["internal_routing_output"]:
                routed_subqueries.append((routing["subquery"], routing["route"]))
            graphs = state["explanatory"].get("graphs", None)
            if graphs:
                graph_contexts = [graph["graph_eval"] for graph in graphs["graph_output"]]
            else:
                graph_contexts = []
            #ctextualized_routes= "\n".join([f"{subquery}: {route}" for subquery, route in routed_subqueries])

            return {
                "output": {
                    'subqueries': [subquery for subquery, route in routed_subqueries],
                    'unstructured_context': unstructured_context,
                    'structured_context': structured_context,
                    "structured_results_raw": state["explanatory"]["internal_output"]["subgraph_output"].get(
                        "structured_results_raw", []),
                    'predictive_context': predictive_context,
                    "graph_context": graph_contexts,
                    "graph_outputs": graphs.get("graph_output", []) if graphs else [],
                    "citations": state["explanatory"]["provenance"]["citations"]
                }
            }
        return node

    async def stream_final_response(self,sub_queries, question, unstructured_context, structured_context, predictive_context,
                                    graph_context):
        system = ("You are an expert in energy and public utilities. Answer based only on the provided context."
                  "Cite data values where available and always provide citations from the textual context.")
        user = (
            "<input>\n"
            f"Unstructured context:\n{unstructured_context or 'None'}\n\n"
            f"Structured context:\n{structured_context or 'None'}\n\n"
            f"Predictive context:\n{predictive_context or 'None'}\n\n"
            f"Graph context:\n{graph_context or 'None'}\n\n"
            "</input>\n\n"
            "If any of the following sub-queries were routed to 'unsupported' you must answer with 'I cannot answer this question':\n"
            f"<subqueries>{sub_queries}</subqueries>"
            "The provided context represents all the information necessary to answer the decomposed sub-questions."
            "You have two sources that may conflict:\n"
            "- Predictive model output and Unstructured document findings.\n"
    
            "If they agree, synthesize them together."
            "If they conflict, report both findings clearly and explain possible reasons for the discrepancy "
            "(e.g. model forecast vs historical observed data, different time horizons, etc)."
            "Do not silently prefer one over the other."
            "If the main question cannot be answered, but the supporting questions can be answered, answer those in the answer.\n"
            f"Now put everything together to answer the original question: {question}"
            
            "Never generate a ASCII visualization of data in the final answer. That job belongs to the graph builder agent.\n"
            f"Units reference — always include units when reporting these values:\n"
            "- total_daily_electricity_usage: MWh\n"
            "- pred_total_daily_electricity_usage: MWh\n"
            "- hdd65: degree-days\n"
            "- cdd65: degree-days\n"
            "- tavg_k: Kelvin (convert to °F or °C if reporting to user: K - 273.15 = °C)\n"
            "- tmin_k: Kelvin (convert to °F or °C)\n"
            "- dpt_morning_k_mean: Kelvin (convert to °F or °C)\n"
            "- dpt_afternoon_k_mean: Kelvin (convert to °F or °C)\n"
            "- spfh_peak_kgkg_mean: kg/kg\n"
            "- cloud_cover_pct_mean: %\n"
            "- wind_low_ms_mean: m/s\n"
            "- wind_peak_ms_mean: m/s\n"
            "- cuml_utility_cap: MW\n"
            "- per_capita_personal_income_adjusted: USD\n"
            "- bev: registered vehicles\n"
            "- total_pop: persons\n"
            "For temperature values in Kelvin, always convert and report in °F (formula: (K - 273.15) × 9/5 + 32) "
            "unless the user explicitly asks for Kelvin.\n"
            #"For each graph evaluation, add a caption above each graph that will be rendered in the final answer.\n"
            )

        # FOR FAST API
        response = self.claude_rt_bdrck.converse_stream(
            modelId="global.anthropic.claude-sonnet-4-6",
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": 8192, "temperature": 0.4}
        )

        for event in response["stream"]:
            if "contentBlockDelta" in event:
                chunk = event["contentBlockDelta"]["delta"].get("text", "")
                if chunk:
                    yield chunk
                    await asyncio.sleep(0.02)

    def log_outputs(self, state, answer):
        def sanitize_for_dynamo(obj, max_list_len=50):
            if isinstance(obj, list):
                return [sanitize_for_dynamo(i) for i in obj[:max_list_len]]
            elif isinstance(obj, dict):
                return {k: sanitize_for_dynamo(v) for k, v in obj.items()}
            return obj

        structured_results_raw = state["explanatory"]["internal_output"]["subgraph_output"].get(
            "structured_results_raw", [])
        raw_lookup = {r["subquery"]: r["answer"] for r in structured_results_raw}

        self.table.load()
        operator_trace = [
            {
                "subquery": trace["subquery"],
                "steps": [
                    {
                        "operator": s["operator"],
                        "input_features": s.get("input_features", []),
                        "agg_metric": s.get("agg_metric")
                    }
                    for s in trace["steps"]
                ],
                "result": sanitize_for_dynamo(raw_lookup.get(trace["subquery"], []))
            }
            for trace in state["explanatory"]["provenance"]["operator_trace"]
        ]
        item = {
            'key': str(uuid.uuid4()),
            'input': state["input"]["query"],
            'answer': answer,
            'unstructured_context': state["explanatory"]["internal_output"]["subgraph_output"].get(
                "unstructured_context", None),
            'predictive_context': state["explanatory"]["internal_output"]["subgraph_output"].get("predictive_context",
                                                                                                 None),
            # 'graph_context': state["explanatory"]["internal_output"]["subgraph_output"].get(
            #     "graph_outputs", None).get("graph_eval",None),
            'citations': state["output"]["citations"],
            'operator_trace': json.dumps(operator_trace, indent=2)
        }
        item = sanitize_for_dynamo(item)
        self.table.put_item(Item=item)
