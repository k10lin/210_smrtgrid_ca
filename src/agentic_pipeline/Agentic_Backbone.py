from langgraph.graph import START, END
from transformers.commands.serving import ToolState
from typing_extensions import TypedDict

from langgraph.graph import StateGraph
from agentic_pipeline.Orchestrator_Module import Orchestrator_Module
from agentic_pipeline.Query_Decomposition import Query_Decomposition
from agentic_pipeline.DynamoDB_Tools import DynamoDB_Tools
from agentic_pipeline.S3_Vector_Retrieval import S3_Vector_Retrieval_Reranker
from models.Explanatory_Agent import Explanatory_Agent
from models.Predictive_Agent import Predictive_Agent
from agentic_pipeline.Output_Reasoning import Output_Reasoning
from agentic_pipeline.State import ParentState, SubgraphState, InputState, OutputState

class Agentic_Backbone:
    def __init__(self, query_module, orchestrator_module, dynamo_tools_module, s3_module,
                 exp_agent_module, pred_agent_module, output_module):

        self.graph_builder = StateGraph(ParentState,output_schema=OutputState)
        self.graph = None

        self.query_module = query_module
        self.orchestrator_module = orchestrator_module
        self.dynamo_tools_module = dynamo_tools_module
        self.s3_module = s3_module
        self.exp_agent_module = exp_agent_module
        self.pred_agent_module = pred_agent_module
        self.synthesizer = output_module

    def main(self):
        exp_subgraph = self.build_exp_subgraph()
        pred_subgraph = self.build_pred_subgraph()
        self.parent_build_graph(exp_subgraph,pred_subgraph)
        self.run()

    def build_exp_subgraph(self):
        def entry_node(state: SubgraphState):
            return {
                "input": state.get("input", {"input": {}, "output": {"state": {}}}),
                "internal_output": state.get("internal_output", {"state": {}}),
                "control": state.get("control", {
                    "step": 0, "max_steps": 5, "next_action": "", "terminate": False, "confidence": 0.0
                }),
                "reasoning": state.get("reasoning", {
                    "thoughts": [], "candidates": [], "scores": [], "selected": {}
                }),
                "tools": state.get("tools", {
                    "tools_called": [], "tool_results": {}, "tool_errors": []
                }),
                "provenance": state.get("provenance", {
                    "sources": [], "citations": [], "assumptions": []
                })
            }

        exp_subgraph_builder = StateGraph(SubgraphState)
        exp_subgraph_builder.add_node("entry", entry_node)
        exp_subgraph_builder.add_edge(START, "entry")
        exp_subgraph_builder.add_node("explanatory_agent",self.exp_agent_module.initialize())
        exp_subgraph_builder.add_edge("entry", "explanatory_agent")
        #exp_subgraph_builder.add_conditional_edges("internal_router",self.orchestrator_module.orchestrate_explanatory_tools())
        exp_subgraph_builder.add_node("ToT_planning",self.exp_agent_module.plan())
        exp_subgraph_builder.add_node("ToT_scoring",self.exp_agent_module.score())
        exp_subgraph_builder.add_node("ToT_selection",self.exp_agent_module.select())
        exp_subgraph_builder.add_edge("explanatory_agent","ToT_planning")
        exp_subgraph_builder.add_edge("ToT_planning","ToT_scoring")
        exp_subgraph_builder.add_edge("ToT_scoring","ToT_selection")
        exp_subgraph_builder.add_node("DynamoDB_retrieval",self.dynamo_tools_module.orchestrate_retrieval())
        exp_subgraph_builder.add_node("S3_retrieval",self.s3_module.orchestrate_retrieval())
        exp_subgraph_builder.add_conditional_edges("ToT_selection", self.exp_agent_module.route_after_selection())
        exp_subgraph_builder.add_node("internal_synthesis",self.synthesizer.internal_synthesis())
        exp_subgraph_builder.add_edge("DynamoDB_retrieval", "internal_synthesis")
        exp_subgraph_builder.add_edge("S3_retrieval", "internal_synthesis")
        exp_subgraph_builder.add_edge("internal_synthesis",END)
        exp_subgraph = exp_subgraph_builder.compile()
        return exp_subgraph

    def build_pred_subgraph(self):
        def entry_node(state: SubgraphState):
            return {
                "input": state.get("input", {"input": {}, "output": {"state": {}}}),
                "internal_output": state.get("internal_output", {"state": {}}),
                "control": state.get("control", {
                    "step": 0, "max_steps": 3, "next_action": "", "terminate": False, "confidence": 0.0
                }),
                "reasoning": state.get("reasoning", {
                    "thoughts": [], "candidates": [], "scores": [], "selected": {}
                }),
                "tools": state.get("tools", {
                    "tools_called": [], "tool_results": {}, "tool_errors": []
                }),
                "provenance": state.get("provenance", {
                    "sources": [], "citations": [], "assumptions": []
                }),
            }

        pred_subgraph_builder = StateGraph(SubgraphState)
        pred_subgraph_builder.add_node("entry", entry_node)
        pred_subgraph_builder.add_edge(START, "entry")
        pred_subgraph_builder.add_node("predictive_agent", self.pred_agent_module.initialize())
        pred_subgraph_builder.add_edge("entry", "predictive_agent")
        pred_subgraph_builder.add_node("Short_term_forecast", self.pred_agent_module.short_forecast())
        pred_subgraph_builder.add_node("Long_term_forecast", self.pred_agent_module.long_forecast())
        pred_subgraph_builder.add_node("Simulation_forecast", self.pred_agent_module.simulate())
        pred_subgraph_builder.add_conditional_edges("predictive_agent",self.orchestrator_module.orchestrate_predictive_tools())
        pred_subgraph_builder.add_node("internal_synthesis", self.synthesizer.internal_synthesis())
        pred_subgraph_builder.add_edge("Short_term_forecast", "internal_synthesis")
        pred_subgraph_builder.add_edge("Long_term_forecast", "internal_synthesis")
        pred_subgraph_builder.add_edge("Simulation_forecast", "internal_synthesis")
        pred_subgraph_builder.add_edge("internal_synthesis", END)
        pred_subgraph = pred_subgraph_builder.compile()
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
        self.graph_builder.add_edge("synthesizer_node",END)

    def parent_child_subgraph_connector(self,subgraph,output_key):
        def node(state: ParentState):
            response = subgraph.invoke({"input": state["decomposed_input"]})
            return {
                output_key: response["internal_output"]
            }

        return node

    def initialize_state(self,query: str) -> ParentState:
        return {
            "input": {"query": query},
            "decomposed_input": {
                "input": query,
                "output": {}
            },
            "routing": {},
            "explanatory": self.make_subgraph(query, max_steps=5),
            "predictive": self.make_subgraph(query, max_steps=3),
            "output": {"answer": ""}
        }

    def make_subgraph(self,query, max_steps: int) -> SubgraphState:
        return {
            "input": {
                "input": query,  # original query copy
                "output": {}  # internal decomposition / placeholder
            },
            "internal_output": {},
            "control": {
                "step": 0,
                "max_steps": max_steps,
                "next_action": "",
                "terminate": False,
                "confidence": 0.0
            },
            "reasoning": {
                "thoughts": [],
                "candidates": [],
                "scores": [],
                "selected": {}
            },
            "tools": {
                "tools_called": [],
                "tool_results": {},
                "tool_errors": []
            },
            "provenance": {
                "sources": [],
                "citations": [],
                "assumptions": []
            }
        }
    def reset_state(self):
        def node(state: ParentState):
            new_state = self.initialize_state(state["input"]["query"])
            state.update(new_state)
            return state
        return node

    def run(self):
        # initial_state = self.initialize_state("Compare the total load in San Mateo county on January 1, 2023 with the load "
        #                                       "in Alameda county on the same day. What would happen if the temperature range was 10% wider that day?")
        #initial_state = self.initialize_state("How did CAISO improve their summer assessment modeling and what is their methodology to calculate planning reserve margin? ")
        initial_state = self.initialize_state("For high-growth counties in California from 2018 to 2023, how would the peak "
                                              "electricity demand relative to existing cumulative utility capacity have "
                                              "changed if there was an 10% increase in extreme summer heat days over the "
                                              "same timeframe. Which of those counties faced the highest near-term risk "
                                              "of capacity shortfall under CAISO planning assumptions?")
        self.graph = self.graph_builder.compile()
        png_bytes = self.graph.get_graph().draw_mermaid_png()

        with open("workflow.png", "wb") as f:
            f.write(png_bytes)

        print("Saved workflow.png")
        self.graph.invoke(input=initial_state)

if __name__ == "__main__":
    qd = Query_Decomposition()
    dynamo = DynamoDB_Tools()
    orchestrator = Orchestrator_Module()
    s3 = S3_Vector_Retrieval_Reranker()
    exp_agent = Explanatory_Agent()
    pred_agent = Predictive_Agent()
    output = Output_Reasoning()
    e2e_pipeline = Agentic_Backbone(qd, orchestrator, dynamo, s3,
                                    exp_agent, pred_agent, output)
    e2e_pipeline.main()