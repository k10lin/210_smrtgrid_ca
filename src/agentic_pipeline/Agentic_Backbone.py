from langgraph.graph import START, END
from transformers.commands.serving import ToolState
from typing_extensions import TypedDict
from langgraph.types import Send
from langgraph.graph import StateGraph
from agentic_pipeline.Orchestrator_Module import Orchestrator_Module
from agentic_pipeline.Query_Decomposition import Query_Decomposition
from agentic_pipeline.DynamoDB_Tools import DynamoDB_Retrieval_Tool
from agentic_pipeline.S3_Vector_Retrieval import S3_Vector_Retrieval_Reranker
from models.Explanatory_Agent import Explanatory_Agent
from models.Stats_Agent import Counterfactual_Agent
from models.Graph_Builder_Agent import GraphBuilderAgent

from models.Predictive_Agent import Predictive_Agent
from agentic_pipeline.Output_Generation import Output_Generation
from agentic_pipeline.State import ParentState, OutputState, ExpSubgraphState, \
    PredSubgraphState, SubqueryBranchState
import json

class Agentic_Backbone:
    def __init__(self, query_module, orchestrator_module, dynamo_tools_module, s3_module,
                 exp_agent_module, stats_agent_module, graph_builder_agent_module, pred_agent_module, output_module):

        self.graph_builder = StateGraph(ParentState)
        self.graph = None

        self.query_module = query_module
        self.orchestrator_module = orchestrator_module
        self.dynamo_tools_module = dynamo_tools_module
        self.s3_module = s3_module
        self.exp_agent_module = exp_agent_module
        self.stats_agent_module = stats_agent_module
        self.graph_builder_agent_module = graph_builder_agent_module
        self.pred_agent_module = pred_agent_module
        self.synthesizer = output_module

    def main(self):
        exp_subgraph = self.build_exp_subgraph()
        pred_subgraph = self.build_pred_subgraph()
        self.parent_build_graph(exp_subgraph,pred_subgraph)
        self.run()

    # def merge_dicts(self,a: dict, b: dict) -> dict:
    #     return {**a, **b}
    def build_exp_subgraph(self):
        def entry_node(state: ExpSubgraphState):
            query = state["input"]["input"]
            decomposed_queries = state["input"]["new_output"]
            return self.make_exp_subgraph(query, decomposed_queries)

        def explanatory_tools_adapter(state: ExpSubgraphState):
            paths = []
            for route_dict in state["internal_routing"]:
                if route_dict['route'] != "unsupported":
                    paths.append(Send('ToT_planning', {
                        "subquery": route_dict["subquery"],
                        "query_type": route_dict["query_type"],
                    }))

            return paths if paths else [Send("unsupported", state)]

        # def collect_results(state: ExpSubgraphState):
        #     if state.get("subquery_results"):
        #         return {}
        #
        #     return {
        #         "subquery_results": [{
        #             "subquery": state["subquery"],
        #             "query_type": state["query_type"],
        #             "subquery_plan": state.get("plan",[{'operator':'document_lookup'}]),
        #         }],
        #     }

        def barrier(state: ExpSubgraphState):
            subq_res = state.get("subquery_results", [])
            expected = state.get("expected_subquery_count", 0)
            seen_features = set()
            deduplicated_steps = []
            print("In barrier: ", subq_res)
            if len(subq_res) < expected:
                print(f"barrier waiting: {len(subq_res)}/{expected}")
                return {}
            # reasoning_st = state.get("reasoning", {})
            # if isinstance(reasoning_st, list):
            #     reasoning_st = reasoning_st[-1] if reasoning_st else {}
            #
            # existing = reasoning_st.get("deduplicated_plan", {})
            # if existing and existing.get("features_to_retrieve"):
            #     print("barrier already processed, skipping")
            #     return {}

            for result in subq_res:
                for step in result.get("subquery_plan", []):
                    input_features = step.get("input_features", "")
                    base_features = []
                    for base_feature in input_features:
                        base_name = base_feature
                        for op in ["time_window_filter_", "extreme_event_subset_",
                           "aggregation_", "normalization_"]:
                            base_name = base_name.replace(op, "")
                        base_features.append(base_name)

                    for base in base_features:
                        if base not in seen_features:
                            seen_features.add(base)
                            deduplicated_steps.append({
                                "base_feature": base,
                                "full_plan_step": step,
                                "subquery": result["subquery"]
                            })

            return {
                "reasoning":{
                    "deduplicated_plan": {
                        "features_to_retrieve": list(seen_features),
                        "deduplicated_steps": deduplicated_steps,
                    }
                }
            }

        def passthrough(state: ExpSubgraphState):
            return {}

        exp_subgraph_builder = StateGraph(ExpSubgraphState)
        exp_subgraph_builder.add_node("entry", entry_node)
        exp_subgraph_builder.add_edge(START, "entry")
        exp_subgraph_builder.add_node("explanatory_agent",self.exp_agent_module.initialize())
        exp_subgraph_builder.add_edge("entry", "explanatory_agent")
        exp_subgraph_builder.add_node("internal_router",self.exp_agent_module.orchestrate_explanatory_tools())
        exp_subgraph_builder.add_node("ToT_planning",self.exp_agent_module.plan())
        #exp_subgraph_builder.add_node("Counterfactual_planning",self.stats_agent_module.counterfactual_planning())
        #exp_subgraph_builder.add_node("Graph_builder",self.graph_builder_agent_module.graph_builder())
        #exp_subgraph_builder.add_node("collect_results",collect_results)

        exp_subgraph_builder.add_edge("explanatory_agent","internal_router")
        exp_subgraph_builder.add_conditional_edges(
            "internal_router",
            explanatory_tools_adapter,
            ["ToT_planning"]
        )

        exp_subgraph_builder.add_node("barrier",barrier)
        exp_subgraph_builder.add_node("action_router",passthrough)
        exp_subgraph_builder.add_edge("ToT_planning","barrier")
        #exp_subgraph_builder.add_edge("collect_results", "barrier")
        exp_subgraph_builder.add_edge("barrier", "action_router")

        exp_subgraph_builder.add_node("DynamoDB_retrieval",self.exp_agent_module.structured_operations())
        exp_subgraph_builder.add_node("S3_retrieval",self.s3_module.orchestrate_retrieval())
        exp_subgraph_builder.add_conditional_edges(
            "action_router",
            self.exp_agent_module.route_after_selection(),
            {
                "DynamoDB_retrieval": "DynamoDB_retrieval",
                "S3_retrieval": "S3_retrieval",
                "both": "DynamoDB_retrieval"
            }
        )

        exp_subgraph_builder.add_edge("DynamoDB_retrieval", "S3_retrieval")
        #exp_subgraph_builder.add_edge("S3_retrieval", "Graph_builder")

        exp_subgraph_builder.add_node("internal_synthesis", self.exp_agent_module.exp_internal_synthesis())

        exp_subgraph_builder.add_edge("S3_retrieval", "internal_synthesis")
        exp_subgraph_builder.add_edge("internal_synthesis", END)

        exp_subgraph = exp_subgraph_builder.compile()
        png_bytes = exp_subgraph.get_graph().draw_mermaid_png()

        with open("exp_workflow.png", "wb") as f:
            f.write(png_bytes)
        return exp_subgraph

    def build_pred_subgraph(self):
        def entry_node(state: PredSubgraphState):
            query = state["input"]["input"]
            decomposed_queries = state["input"]["new_output"]
            return self.make_pred_subgraph(query, decomposed_queries)

        pred_subgraph_builder = StateGraph(PredSubgraphState)
        pred_subgraph_builder.add_node("entry", entry_node)
        pred_subgraph_builder.add_edge(START, "entry")
        pred_subgraph_builder.add_node("predictive_agent", self.pred_agent_module.initialize())
        pred_subgraph_builder.add_edge("entry", "predictive_agent")
        pred_subgraph_builder.add_node("Long_term_forecast", self.pred_agent_module.long_forecast())
        pred_subgraph_builder.add_node("Simulation_forecast", self.pred_agent_module.simulate())
        pred_subgraph_builder.add_conditional_edges("predictive_agent",self.orchestrator_module.orchestrate_predictive_tools())
        pred_subgraph_builder.add_node("internal_synthesis", self.pred_agent_module.pred_internal_synthesis())
        pred_subgraph_builder.add_edge("Long_term_forecast", "internal_synthesis")
        pred_subgraph_builder.add_edge("Simulation_forecast", "internal_synthesis")
        pred_subgraph_builder.add_edge("internal_synthesis", END)
        pred_subgraph = pred_subgraph_builder.compile()
        png_bytes = pred_subgraph.get_graph().draw_mermaid_png()

        with open("pred_workflow.png", "wb") as f:
            f.write(png_bytes)
        return pred_subgraph

    def parent_build_graph(self, exp_subgraph, pred_subgraph):
        self.graph_builder.add_node("reset_state",self.reset_state())
        self.graph_builder.add_edge(START,"reset_state")
        self.graph_builder.add_node("query_decomposition",self.query_module.decompose_and_classify_query())
        self.graph_builder.add_edge("reset_state","query_decomposition")
        self.graph_builder.add_node("orchestrator",self.orchestrator_module.orchestrator())
        self.graph_builder.add_edge("query_decomposition","orchestrator")
        self.graph_builder.add_node("explanatory_agent",self.parent_child_subgraph_connector(exp_subgraph,"explanatory"))
        self.graph_builder.add_node("predictive_agent",self.parent_child_subgraph_connector(pred_subgraph,"predictive"))
        self.graph_builder.add_conditional_edges(
            "orchestrator",
            self.orchestrator_module.orchestrate_agents(),
            {
                "explanatory_agent": "explanatory_agent",
                "predictive_agent": "predictive_agent"
            }
        )
        self.graph_builder.add_node("synthesizer_node",self.synthesizer.parent_synthesis())
        self.graph_builder.add_conditional_edges(
            "explanatory_agent",
            self.orchestrator_module.explanatory_to_predictive(),
            {
                "predictive_agent": "predictive_agent",
                "synthesizer_node": "synthesizer_node",
            }
        )
        self.graph_builder.add_edge("predictive_agent","synthesizer_node")

        # def debug_final_state(state: ParentState):
        #     print("FINAL STATE OUTPUT:", state.get("output"))
        #     return {}

        #self.graph_builder.add_node("debug", debug_final_state)
        #self.graph_builder.add_node("store_output",self.synthesizer.log_outputs())
        #self.graph_builder.add_edge("synthesizer_node", "store_output")
        #self.graph_builder.add_edge("debug", END)
        self.graph_builder.add_edge("synthesizer_node",END)

    def parent_child_subgraph_connector(self,subgraph,output_key):
        def node(state: ParentState):
            decomposed_input = state["decomposed_input"]
            subgraph_state = {
                "input": {
                    "input": decomposed_input["input"],
                    "new_output": decomposed_input["new_output"]
                }
            }
            response = subgraph.invoke(subgraph_state)
            return {
                output_key: response,
            }

        return node

    # def child_grand_child_subgraph_connector(self,subgraph,output_key):
    #     def node(state: ExpSubgraphState):
    #         decomposed_input = state["input"]["new_output"]
    #         child_subgraph_state = {
    #             "input": {
    #                 "input": decomposed_input,
    #                 "new_output": decomposed_input["new_output"]
    #             }
    #         }
    #         response = subgraph.invoke(child_subgraph_state)
    #         return {
    #             output_key: response,
    #         }
    #
    #     return node

    def initialize_state(self,query: str, decomposed_queries) -> ParentState:
        return {
            "input": {"query": query},
            "decomposed_input": {
                "input": {
                    "query": query,
                },
                "new_output": {
                    "state": {},
                }
            },
            "routing": {},
            "explanatory": self.make_exp_subgraph(query,decomposed_queries),
            "predictive": self.make_pred_subgraph(query,decomposed_queries),
        }

    def make_exp_subgraph(self,query,decomposed_queries) -> ExpSubgraphState:
        return {
            "input": {
                "input": query,
                "new_output": decomposed_queries
            },
            "internal_routing": [],
            "expected_subquery_count": 0,
            "internal_output": {
                "subgraph_output": {}
            },
            "control": {
                "unsupported": False
            },
            "reasoning": {
                "deduplicated_plan": {}
            },
            "tools": {
                "tools_called": [],
                "tool_results": {},
                "tool_errors": [],
            },
            "provenance": {
                "sources": [],
                "citations": [],
                "assumptions": [],
                "operator_trace": []
            },
            "subquery_results":[],
            "subquery": "",
            "query_type": "",
        }
    def make_pred_subgraph(self,query,decomposed_queries) -> PredSubgraphState:
        return {
            "input": {
                "input": query,
                "new_output":decomposed_queries
            },
            "internal_routing":[],
            "internal_output": {
                "subgraph_output": {}
            }
        }
    def reset_state(self):
        def node(state: ParentState):
            new_state = self.initialize_state(state["input"]["query"],decomposed_queries={})
            state.update(new_state)
            return state
        return node

    def run(self):
        # initial_state = self.initialize_state("Compare the total load in San Mateo county on January 1, 2023 with the load "
        #                                       "in Alameda county on the same day. What would happen if the temperature range was 10% wider that day?")
        # initial_state = self.initialize_state("How did CAISO improve their summer assessment modeling and what is their methodology to calculate planning reserve margin? ")
        # ===== Question 1 =====

        # ===== Question 2 (Compound example with pure s3 retrieval)=====
        # initial_state = self.initialize_state(
        #     "What has been the effect of EV vehicles on load forecasting in recent times?"
        #     "On the other hand, what has been the effect of datacenters on load forecasting in recent times?",
        #     decomposed_queries={})

        # ===== Question 3 (Compound example with pure computation)=====
        # initial_state = self.initialize_state(
        #     "For San Francisco county and Los Angeles county from 2018 to 2023, how would the peak "
        #     "electricity demand relative to existing cumulative utility capacity have "
        #     "changed if there was an 10% increase in extreme summer heat days over the "
        #     "same timeframe.", decomposed_queries={})

        # ===== Question 4 (Compound example with pure computation + 1 s3 retrieval)=====
        initial_state = self.initialize_state(
            "For San Francisco county and Los Angeles county from 2018 to 2023, how would the peak "
            "electricity demand relative to existing cumulative utility capacity have "
            "changed if there was an 10% increase in extreme summer heat days over the "
            "same timeframe. What has been the effect of EV vehicles on load forecasting in recent times?", decomposed_queries={})

        # ===== Question 5 (Most complex example) =====
        # initial_state = self.initialize_state(
        #     "For high-growth counties in California such as San Francisco and Los Angeles from 2018 to 2023, how would the peak "
        #     "electricity demand relative to existing cumulative utility capacity have "
        #     "changed if there was an 10% increase in extreme summer heat days over the "
        #     "same timeframe. What was the forecasted value for the daily electricity usage "
        #     "on March 1, 2023 and what will it be in 2033?"
        #     "Based on CAISO planning assumptions which counties are at risk "
        #     "of capacity shortfall?",decomposed_queries={})

        self.graph = self.graph_builder.compile()

        result = self.graph.invoke(input=initial_state)

        print("Final answer after end:\n")
        print(result["output"]["answer"])
        png_bytes = self.graph.get_graph().draw_mermaid_png()

        with open("workflow.png", "wb") as f:
            f.write(png_bytes)

        print("Saved workflow.png")
        # print(json.dumps({k: str(v) for k, v in result.items()}, indent=2))

        #print(result["outputs"]["output"]["answer"])

if __name__ == "__main__":
    qd = Query_Decomposition()
    dynamo = DynamoDB_Retrieval_Tool()
    orchestrator = Orchestrator_Module()
    s3 = S3_Vector_Retrieval_Reranker()
    exp_agent = Explanatory_Agent()
    stats_agent = Counterfactual_Agent()
    graph_builder_agent = GraphBuilderAgent()
    pred_agent = Predictive_Agent()
    output = Output_Generation()
    e2e_pipeline = Agentic_Backbone(qd, orchestrator, dynamo, s3,
                                    exp_agent, stats_agent, graph_builder_agent,
                                    pred_agent, output)
    e2e_pipeline.main()