import asyncio
from datetime import datetime

from langgraph.graph import START, END
from typing_extensions import TypedDict
from langchain_core.runnables.graph import MermaidDrawMethod

from langgraph.types import Send
from langgraph.graph import StateGraph

from agentic_pipeline.Cache import PipelineCache
# from agentic_pipeline.Orchestrator_Module import Orchestrator_Module
from agentic_pipeline.Query_Decomposition import Query_Decomposition
from agentic_pipeline.DynamoDB_Tools import DynamoDB_Retrieval_Tool
from agentic_pipeline.Hybrid_Retrieval import Hybrid_Retrieval_Reranker
from models.Explanatory_Agent import Explanatory_Agent
from models.Stats_Agent import Counterfactual_Agent
from models.Graph_Builder_Agent import GraphBuilderAgent

from models.Predictive_Agent import Predictive_Agent
from agentic_pipeline.Output_Generation import Output_Generation
from agentic_pipeline.State import ParentState, OutputState, ExpSubgraphState
from pydantic import BaseModel
from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI,Request
from fastapi.responses import StreamingResponse
from starlette.datastructures import State

class QueryRequest(BaseModel):
    query: str

e2e_pipeline = None

class Agentic_Backbone:
    def __init__(self, query_module, dynamo_tools_module, text_module,
                 exp_agent_module, stats_agent_module, graph_builder_agent_module, pred_agent_module, output_module):

        self.graph_builder = StateGraph(ParentState)
        self.graph = None
        self.query_module = query_module
        # self.orchestrator_module = orchestrator_module
        self.dynamo_tools_module = dynamo_tools_module
        self.text_module = text_module
        self.exp_agent_module = exp_agent_module
        self.stats_agent_module = stats_agent_module
        self.graph_builder_agent_module = graph_builder_agent_module
        self.pred_agent_module = pred_agent_module
        self.synthesizer = output_module

        # Build and compile graph on startup
        exp_subgraph = self.build_exp_subgraph()
        self.parent_build_graph(exp_subgraph)
        self.graph = self.graph_builder.compile()


    def build_exp_subgraph(self):
        def entry_node(state: ExpSubgraphState):
            query = state["input"]["input"]
            decomposed_queries = state["input"]["new_output"]
            return self.make_exp_subgraph(query, decomposed_queries)

        def explanatory_tools_adapter(state: ExpSubgraphState):
            paths = []
            seen_subqueries = set()
            for route_dict in state["internal_routing_output"]:
                if route_dict['route'] == "unsupported":
                    continue
                if route_dict["subquery"] in seen_subqueries:
                    continue
                seen_subqueries.add(route_dict["subquery"])
                if route_dict["query_type"] in {"Historical_Retrieval", "Computational", "Quantitative_Causal"}:
                    paths.append(Send('ToT_reasoning_agent', {
                        "subquery": route_dict["subquery"],
                        "query_type": route_dict["query_type"],
                        "canonical": route_dict.get("canonical", {}),
                        "needs_graph": route_dict.get("needs_graph", False)
                    }))
                elif route_dict["query_type"] == "Future_Retrieval":
                    paths.append(Send('Predictive_agent', {
                        "subquery": route_dict["subquery"],
                        "query_type": route_dict["query_type"],
                        "canonical": route_dict.get("canonical", {})
                    }))
                else:
                    paths.append(Send('Collect_results', {
                        "subquery": route_dict["subquery"],
                        "query_type": route_dict["query_type"],
                        "subquery_results": [{
                            "subquery_plan": [{"operator": "document_lookup"}],
                            "query_params": {}
                        }]
                    }))

            return paths if paths else [Send("Collect_results", state)]

        def collect_results(state: ExpSubgraphState):

            return {
                "subquery_results": [{
                    "subquery": state["subquery"],
                    "query_type": state["query_type"],
                    "needs_graph": False,
                    "subquery_plan": [{"operator": "document_lookup"}]
                }]
            }

        def barrier(state: ExpSubgraphState):
            subq_res = state.get("subquery_results", [])
            seen_features = set()
            deduplicated_steps = []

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
            needs_graph = any(
                result.get("needs_graph", False)
                for result in subq_res
            )
            return {
                "needs_graph": needs_graph,
                "reasoning": {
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
        exp_subgraph_builder.add_node(
            "explanatory_agent", self.exp_agent_module.initialize())
        exp_subgraph_builder.add_edge("entry", "explanatory_agent")
        exp_subgraph_builder.add_node(
            "internal_router", self.exp_agent_module.orchestrate_explanatory_tools())
        exp_subgraph_builder.add_node(
            "ToT_reasoning_agent", self.exp_agent_module.plan())
        # exp_subgraph_builder.add_node("Counterfactual_planning",self.stats_agent_module.counterfactual_planning())
        exp_subgraph_builder.add_node(
            "Predictive_agent", self.pred_agent_module.retrieve_predictions())

        exp_subgraph_builder.add_edge("explanatory_agent", "internal_router")
        exp_subgraph_builder.add_node("Collect_results", collect_results)

        exp_subgraph_builder.add_conditional_edges(
            "internal_router",
            explanatory_tools_adapter,
            ["ToT_reasoning_agent", "Predictive_agent", "Collect_results"]
        )

        exp_subgraph_builder.add_node("Barrier", barrier)
        exp_subgraph_builder.add_node("action_router", passthrough)
        exp_subgraph_builder.add_edge("ToT_reasoning_agent", "Barrier")
        exp_subgraph_builder.add_edge("Collect_results", "Barrier")
        exp_subgraph_builder.add_edge("Predictive_agent", "Barrier")
        exp_subgraph_builder.add_edge("Barrier", "action_router")

        exp_subgraph_builder.add_node(
            "DynamoDB_retrieval", self.exp_agent_module.structured_operations())
        exp_subgraph_builder.add_node(
            "Unstructured_retrieval", self.text_module.orchestrate_retrieval())
        exp_subgraph_builder.add_conditional_edges(
            "action_router",
            self.exp_agent_module.route_after_selection(),
            {
                "DynamoDB_retrieval": "DynamoDB_retrieval",
                "Unstructured_retrieval": "Unstructured_retrieval",
                "both": "DynamoDB_retrieval"
            }
        )

        # exp_subgraph_builder.add_edge("DynamoDB_retrieval", "Unstructured_retrieval")
        exp_subgraph_builder.add_node(
            "Graph_builder", self.graph_builder_agent_module.init_graph_workflow())
        exp_subgraph_builder.add_node(
            "internal_synthesis", self.exp_agent_module.exp_internal_synthesis())

        exp_subgraph_builder.add_conditional_edges(
            "DynamoDB_retrieval",
            self.exp_agent_module.route_after_dynamo(),
            {
                "Unstructured_retrieval": "Unstructured_retrieval",
                "Graph_builder": "Graph_builder",
                "internal_synthesis": "internal_synthesis"
            }
        )

        exp_subgraph_builder.add_conditional_edges(
            "Unstructured_retrieval",
            self.exp_agent_module.route_to_graph_or_synthesis(),
            {
                "Graph_builder": "Graph_builder",
                "internal_synthesis": "internal_synthesis"
            }
        )

        exp_subgraph_builder.add_edge("Graph_builder", "internal_synthesis")
        exp_subgraph_builder.add_edge("internal_synthesis", END)

        exp_subgraph = exp_subgraph_builder.compile()
        png_bytes = exp_subgraph.get_graph().draw_mermaid_png()
        with open("exp_workflow.png", "wb") as f:
            f.write(png_bytes)

        return exp_subgraph

    def parent_build_graph(self, exp_subgraph):
        self.graph_builder.add_node("reset_state", self.reset_state())
        self.graph_builder.add_edge(START, "reset_state")
        self.graph_builder.add_node(
            "query_decomposition", self.query_module.decompose_and_classify_query())
        self.graph_builder.add_edge("reset_state", "query_decomposition")
        # self.graph_builder.add_node("orchestrator",self.orchestrator_module.orchestrator())
        self.graph_builder.add_node(
            "explanatory_agent", self.parent_child_subgraph_connector(exp_subgraph, "explanatory"))
        self.graph_builder.add_edge("query_decomposition", "explanatory_agent")

        self.graph_builder.add_node(
            "synthesizer_node", self.synthesizer.parent_synthesis())

        self.graph_builder.add_edge("explanatory_agent", "synthesizer_node")

        # self.graph_builder.add_node(
        #     "store_output", self.synthesizer.log_outputs())
        self.graph_builder.add_edge("synthesizer_node", END )
        #self.graph_builder.add_edge("store_output", END)

    def parent_child_subgraph_connector(self, subgraph, output_key):
        async def node(state: ParentState):
            decomposed_input = state["decomposed_input"]
            subgraph_state = {
                "input": {
                    "input": decomposed_input["input"],
                    "new_output": decomposed_input["new_output"]
                }
            }
            response = await subgraph.ainvoke(subgraph_state)
            return {
                output_key: response,
            }

        return node

    def initialize_state(self, query: str, decomposed_queries) -> ParentState:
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
            "explanatory": self.make_exp_subgraph(query, decomposed_queries),
        }

    def make_exp_subgraph(self, query, decomposed_queries) -> ExpSubgraphState:
        return {
            "input": {
                "input": query,
                "new_output": decomposed_queries
            },
            "internal_routing_input": {},
            "internal_routing_output": {},
            "needs_graph": bool,
            "canonical": dict,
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
            "subquery_results": [],
            "subquery": "",
            "query_type": "",
        }

    def reset_state(self):
        def node(state: ParentState):
            new_state = self.initialize_state(
                state["input"]["query"], decomposed_queries={})
            state.update(new_state)
            return state
        return node

    async def run(self,query):
        # initial_state = self.initialize_state("Compare the total load in San Mateo county on January 1, 2023 with the load "
        #                                       "in Alameda county on the same day. What would happen if the temperature range was 10% wider that day?")
        # initial_state = self.initialize_state("How did CAISO improve their summer assessment modeling and what is their methodology to calculate planning reserve margin? ")
        # ===== Question 1 =====
        # initial_state = self.initialize_state(
        #     "Retrieve the extreme humidity days between 2019-2020.", decomposed_queries={}
        # )
        # initial_state = self.initialize_state(
        #     "What was the relationship between the number of battery electric vehicles (BEVs) and the income per capita "
        #     "in Alameda between Jan 1, 2018 - Jan 1, 2019? ", decomposed_queries={})

        # ===== Question 2 (Compound example with pure s3 retrieval)=====
        # initial_state = self.initialize_state(
        # "What has been the effect of EV vehicles on load forecasting in recent times?"
        # "On the other hand, what has been the effect of datacenters on load forecasting in recent times?",
        # decomposed_queries={})

        # ===== Question 3 (Compound example with pure computation)=====
        # initial_state = self.initialize_state(
        #     "For San Francisco county and Los Angeles county from 2018 to 2023, how would the peak "
        #     "electricity demand relative to existing cumulative utility capacity have "
        #     "changed if there was an 10% increase in extreme summer heat days over the "
        #     "same timeframe.", decomposed_queries={})

        # ===== Question 4 (Compound example with pure computation + 1 s3 retrieval)=====
        # initial_state = self.initialize_state(
        #     "For San Francisco county and Los Angeles county from 2018 to 2023, how would the peak "
        #     "electricity demand relative to existing cumulative utility capacity have "
        #     "changed if there was an 10% increase in extreme summer heat days over the "
        #     "same timeframe. What was the ratio of hot days to cold days from 2019 to 2020. "
        #     "What has been the effect of EV vehicles on load forecasting in recent times?", decomposed_queries={})

        # ===== Question 5 (Most complex example) =====
        # initial_state = self.initialize_state(
        #     "For high-growth counties in California such as San Francisco and Los Angeles from 2018 to 2023, how would the peak "
        #     "electricity demand relative to existing cumulative utility capacity have "
        #     "changed if there was an 10% increase in extreme summer heat days over the "
        #     "same timeframe. What was the forecasted value for the daily electricity usage "
        #     "on March 1, 2023 and what will it be in 2033?"
        #     "Based on CAISO planning assumptions which counties are at risk "
        #     "of capacity shortfall?",decomposed_queries={})

        # Question 6
        # initial_state = self.initialize_state(
        #     "What WRF model runs did the CEC use for the 2024 IEPR?",decomposed_queries={}
        # )

        # Question 7
        # initial_state = self.initialize_state(
        #     "What planned improvements did the CEC identify for the 2025 IEPR?", decomposed_queries={}
        # )

        # Question 8
        # initial_state = self.initialize_state(
        #     "How much incremental data center load does the Planning Forecast include versus 2023?", decomposed_queries={}
        # )
        # Question 9
        # initial_state = self.initialize_state(
        #     "What is the Alternative Local Reliability scenario?", decomposed_queries={}
        # )

        # Question 10
        # initial_state = self.initialize_state(
        #     "How do known loads affect the peak hour timing?", decomposed_queries={}
        # )

        # Question 11
        # initial_state = self.initialize_state(
        #     "How does the CEC categorize data center applications by confidence level?", decomposed_queries={}
        # )

        #  Question 12
        # initial_state = self.initialize_state(
        #     "What is the MOU between the CEC, CPUC, and CAISO?", decomposed_queries={}
        # )

        # GOLD QUESTION TESTS:

        # Question 1
        # initialState = self.initialize_state("What metric is used in Climatefeat Model Performance to evaluate model accuracy?",decomposed_queries={})

        # Question 2
        # initialState = self.initialize_state(
        #     "According to Data Centers and Their Energy Consumption: Frequently Asked Questions, what major technological "
        #     "trend is driving increased electricity demand from data centers?", decomposed_queries={})

        # Question 3
        # initialState = self.initialize_state(
        #     "What is ClimateFEAT's model architecture?", decomposed_queries={})

        # Question 4
        # initialState = self.initialize_state(
        #     "Which document best evaluates summer electricity demand, generation availability, and reliability risks "
        #     "under extreme heat conditions?", decomposed_queries={})

        # Question 5
        # initialState = self.initialize_state(
        #     "What is the projected peak electricity load in 2045 according to the transmission outlook?", decomposed_queries={})

        # Question 6
        # initialState = self.initialize_state(
        #     "What are the main stages of the ClimateFEAT data pipeline?", decomposed_queries={})

        # Question 7
        # initialState = self.initialize_state(
        #     "What are the main drivers of electricity demand growth in the US and in California?", decomposed_queries={})

        # Question 8
        # initialState = self.initialize_state(
        #     "How do extreme heat events impact electricity demand and grid reliability, and h"
        #     "ow are these effects incorporated into forecasting models?",
        #     decomposed_queries={})

        # Question 9
        # initialState = self.initialize_state(
        #     "Which county has the highest and lowest average income?",
        #     decomposed_queries={})

        # Question 10
        # initialState = self.initialize_state(
        #     "What was the load forecast measured in 2022, and what will it be in 2032?",
        #     decomposed_queries={})

        # Question 11
        # initialState = self.initialize_state(
        #     "How many extreme heat days happened during the summer (june to august) of 2019?",
        #     decomposed_queries={})

        # Question 12
        # initialState = self.initialize_state(
        #     "What is the county in Oregon that has the most load forecast projected in 2028?",
        #     decomposed_queries={})

        # Question 13
        # initialState = self.initialize_state(
        #     "Which county had the smallest number of people entering for their commute who didn’t live there on "
        #     "January 1st, 2018?",
        #     decomposed_queries={})

        # Question 14
        # initialState = self.initialize_state(
        #     "How many more Electric Vehicles (BEVs) were there in San Mateo at the start of 2021 compared to 2020?",
        #     decomposed_queries={})

        # Question 15
        # initialState = self.initialize_state(
        #     "Which county saw the largest % increase in population density between Jan 1, 2019 and Jan 1, 2021?",
        #     decomposed_queries={})

        # Question 16
        # initialState = self.initialize_state(
        #     "What was the min and max cloud cover percentage for Monterey county in 2018?",
        #     decomposed_queries={})

        # Question 17
        # initialState = self.initialize_state(
        #     "Was the peak max daily electricity demand higher in San Francisco or San Mateo county in 2021?",
        #     decomposed_queries={})

        # Question 18
        # initialState = self.initialize_state(
        #     "Retrieve extreme humidity days for San Francisco between 2019-2020?",
        #     decomposed_queries={})

        # Question 19
        # initialState = self.initialize_state(
        #     "What was the ratio of hot days to cold days in Santa Cruz between 2018-2020?",
        #     decomposed_queries={})

        # Question 20
        # initialState = self.initialize_state(
        #     "What was the relationship between the number of battery electric vehicles (BEVs) and the income per capita "
        #     "in Alameda between Jan 1, 2018 - Jan 1, 2019?",
        #     decomposed_queries={})

        # Hard questions
        # Question 21
        # initialState = self.initialize_state(
        #     "How will the increased usage of AI over the next 10 years contribute to load forecast, and which 3 "
        #     "counties are likely to be most affected by this?",
        #     decomposed_queries={})

        # Question 22
        # initialState = self.initialize_state(
        #     "Are there any factors in the data which are driving the load forecast down opposed to up over the next 10 years? ",
        #     decomposed_queries={})

        # Question 23
        # initialState = self.initialize_state(
        #     "What is the impact of weather on load forecasting in San Francisco compared to Inyo county in 2020?",
        #     decomposed_queries={})

        # Question 24
        # initialState = self.initialize_state(
        #     "How many counties in California saw average temperatures above 95 degrees F for 10 days straight in 2020?",
        #     decomposed_queries={})

        # Question 25
        # initialState = self.initialize_state(
        #     "What are the main drivers of electricity demand growth in the US and in California?",
        #     decomposed_queries={})
        initial_state = self.initialize_state(query, decomposed_queries={})

        result = await self.graph.ainvoke(input=initial_state)

        png_bytes = self.graph.get_graph().draw_mermaid_png()

        with open("workflow.png", "wb") as f:
            f.write(png_bytes)

        print("Saved workflow.png")
        return result

@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.info("Starting up ClimateFeat AI assistant API")

    # Load the Model on Startup
    global e2e_pipeline
    pc = PipelineCache()
    qd = Query_Decomposition(cache=pc)
    dynamo = DynamoDB_Retrieval_Tool()
    s3 = Hybrid_Retrieval_Reranker(cache=pc)
    exp_agent = Explanatory_Agent(cache=pc)
    stats_agent = Counterfactual_Agent()
    graph_builder_agent = GraphBuilderAgent()
    pred_agent = Predictive_Agent()
    output = Output_Generation()

    app.state = State()
    app.state.pipeline = Agentic_Backbone(qd, dynamo, s3,
                                    exp_agent, stats_agent, graph_builder_agent,
                                    pred_agent, output)
    logging.info("ClimateFeat AI assistant API loaded and ready")
    yield

    logging.info("Shutting down ClimateFeat AI assistant API")

app = FastAPI(lifespan=lifespan)
@app.get("/health")
async def health():
    return {"time": datetime.now().isoformat()}

@app.post("/query")
async def run_pipeline(request: Request, body: QueryRequest):
    e2e_pipeline = request.app.state.pipeline
    final_state = await e2e_pipeline.run(body.query)
    final_state_outputs = final_state.get("output", {})

    async def stream_and_log():
        answer_parts = []
        async for chunk in e2e_pipeline.synthesizer.stream_final_response(
                sub_queries="\n".join(final_state_outputs.get("subqueries", [])),
                question=body.query,
                unstructured_context=final_state_outputs.get("unstructured_context"),
                structured_context=final_state_outputs.get("structured_context"),
                predictive_context=final_state_outputs.get("predictive_context")
            ):
            answer_parts.append(chunk)
            yield chunk

        graph_outputs = final_state_outputs.get("graph_outputs", [])
        for graph_output in graph_outputs:
            if graph_output.get("graph_b64"):
                yield f"\n__GRAPH__{graph_output['graph_b64']}__GRAPH__"

        full_answer = "".join(answer_parts)
        e2e_pipeline.synthesizer.log_outputs(
	    state=final_state,
            answer=full_answer
        )

    return StreamingResponse(
        stream_and_log(),
        media_type="text/event-stream",
        headers={"X-Accel-Buffering": "no"}
    )


# if __name__ == "__main__":
#     pc = PipelineCache()
#     qd = Query_Decomposition(cache=pc)
#     dynamo = DynamoDB_Retrieval_Tool()
#     # orchestrator = Orchestrator_Module()
#     s3 = Hybrid_Retrieval_Reranker(cache=pc)
#     exp_agent = Explanatory_Agent(cache=pc)
#     stats_agent = Counterfactual_Agent()
#     graph_builder_agent = GraphBuilderAgent()
#     pred_agent = Predictive_Agent()
#     output = Output_Generation()
#     e2e_pipeline = Agentic_Backbone(qd, dynamo, s3,
#                                     exp_agent, stats_agent, graph_builder_agent,
#                                     pred_agent, output)
#     e2e_pipeline.main()
