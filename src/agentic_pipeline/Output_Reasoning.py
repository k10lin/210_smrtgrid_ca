from agentic_pipeline.State import SubgraphState
from agentic_pipeline.State import ParentState

class Output_Reasoning:
    def __init__(self):
        pass
    def internal_synthesis(self) -> SubgraphState:
        def node(state: SubgraphState):
            state["output"] = {
                "summary": "Synthesized internal answer",
                "used_tools": state["tools"]["tools_called"]
            }
            return state
        return node


    def parent_synthesis(self) -> ParentState:
        def node(state: SubgraphState):
            state["output"] = {
                "answer": "Final answer (stub)",
                "confidence": 0.75
            }
            return state
        return node


