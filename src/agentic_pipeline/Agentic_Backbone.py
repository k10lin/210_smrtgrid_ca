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

NODE_MESSAGES = {
    "query_decomposition": "🔍 Decomposing query...",
    "explanatory_agent": "🧠 Analyzing intent...",
    "ToT_reasoning_agent": "💭 Extended thinking...",
    "DynamoDB_retrieval": "📊 Retrieving structured data...",
    "Unstructured_retrieval": "📄 Retrieving documents...",
    "Predictive_agent": "🔮 Retrieving future forecasts...",
    "Graph_builder": "📈 Building visualizations...",
    "synthesizer_node": "✍️ Synthesizing answer...",
}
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
        png_bytes = self.graph.get_graph(xray=True).draw_mermaid_png()
        with open("/home/ec2-user/210_cap/src/full_workflow.png", "wb") as f:
            f.write(png_bytes)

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

        def barrier_to_retrieval_adapter(state: ExpSubgraphState):
            print("In action router: ", state.get("reasoning"))
            paths = []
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
            if needs_db:
                paths.append(Send("DynamoDB_retrieval", state))
            if needs_s3:
                paths.append(Send("Unstructured_retrieval", state))
            if not paths:
                paths = [Send("Collect_final", state)]
            return paths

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
        #exp_subgraph_builder.add_edge("Predictive_agent", "Barrier")
        exp_subgraph_builder.add_edge("Barrier", "action_router")

        exp_subgraph_builder.add_node(
            "DynamoDB_retrieval", self.exp_agent_module.structured_operations())
        exp_subgraph_builder.add_node(
            "Unstructured_retrieval", self.text_module.orchestrate_retrieval())
        exp_subgraph_builder.add_edge("Predictive_agent", "Unstructured_retrieval")

        # exp_subgraph_builder.add_conditional_edges(
        #     "action_router",
        #     self.exp_agent_module.route_after_selection(),
        #     {
        #         "DynamoDB_retrieval": "DynamoDB_retrieval",
        #         "Unstructured_retrieval": "Unstructured_retrieval",
        #         "both": "DynamoDB_retrieval"
        #     }
        # )
        exp_subgraph_builder.add_conditional_edges(
            "action_router",
            barrier_to_retrieval_adapter,
            ["DynamoDB_retrieval", "Unstructured_retrieval"]
        )

        # exp_subgraph_builder.add_edge("DynamoDB_retrieval", "Unstructured_retrieval")
        exp_subgraph_builder.add_node(
            "Graph_builder", self.graph_builder_agent_module.init_graph_workflow())

        exp_subgraph_builder.add_conditional_edges(
            "DynamoDB_retrieval",
            self.exp_agent_module.route_after_dynamo(),
            ["Graph_builder", "final_barrier"]
        )
        exp_subgraph_builder.add_node("final_barrier", passthrough)

        exp_subgraph_builder.add_node(
            "internal_synthesis", self.exp_agent_module.exp_internal_synthesis())

        exp_subgraph_builder.add_edge("Graph_builder", "final_barrier")
        exp_subgraph_builder.add_edge("Unstructured_retrieval", "final_barrier")
        exp_subgraph_builder.add_edge("final_barrier", "internal_synthesis")

        # exp_subgraph_builder.add_conditional_edges(
        #     "DynamoDB_retrieval",
        #     self.exp_agent_module.route_after_dynamo(),
        #     {
        #         "Unstructured_retrieval": "Unstructured_retrieval",
        #         "Graph_builder": "Graph_builder",
        #         "internal_synthesis": "internal_synthesis"
        #     }
        # )
        #
        # exp_subgraph_builder.add_conditional_edges(
        #     "Unstructured_retrieval",
        #     self.exp_agent_module.route_to_graph_or_synthesis(),
        #     {
        #         "Graph_builder": "Graph_builder",
        #         "internal_synthesis": "internal_synthesis"
        #     }
        # )

        # exp_subgraph_builder.add_edge("Graph_builder", "internal_synthesis")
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

        self.graph_builder.add_edge("synthesizer_node", END )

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

        initial_state = self.initialize_state(query, decomposed_queries={})
        final_state = None

        async for event in self.graph.astream_events(input=initial_state, version="v2"):
            if event["event"] == "on_chain_start":
                node_name = event.get("name", "")
                if node_name in NODE_MESSAGES:
                    yield "status", node_name
            elif event["event"] == "on_chain_end" and event.get("name") == "LangGraph":
                final_state = event["data"].get("output")

        yield "result", final_state
        #result = await self.graph.ainvoke(input=initial_state)

        #png_bytes = self.graph.get_graph().draw_mermaid_png()

        # with open("workflow.png", "wb") as f:
        #     f.write(png_bytes)
        #
        # print("Saved workflow.png")
        # return result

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

    async def stream_all():
        final_state = None
        async for event_type, data in e2e_pipeline.run(body.query):
            if event_type == "status":
                msg = NODE_MESSAGES.get(data, f"Processing {data}...")
                yield f"STATUS: {msg}\n"
            elif event_type == "result":
                final_state = data
        if final_state is None:
            yield "__STATUS__Error: pipeline returned no result__STATUS__"
            return

        final_state_outputs = final_state.get("output", {})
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
        stream_all(),
        media_type="text/event-stream",
        headers={"X-Accel-Buffering": "no"}
    )
