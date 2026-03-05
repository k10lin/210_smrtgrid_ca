from agentic_pipeline.State import PredSubgraphState, ParentState


class Orchestrator_Module:
    def __init__(self):
        pass
    def orchestrator(self):
        def node(state: ParentState):
            print("Full state at orchestrator:", state)
            has_explanatory = bool(state["decomposed_input"]["new_output"].get("explanatory"))
            has_predictive = bool(state["decomposed_input"]["new_output"].get("predictive"))

            return {
                "routing": {
                    "run_explanatory": has_explanatory,
                    "run_predictive": has_predictive
                }
            }
        return node

    def orchestrate_agents(self):
        def node(state: ParentState):

            if state["routing"]["run_explanatory"]:
                return "explanatory_agent"
            return "predictive_agent"
        return node

    def explanatory_to_predictive(self):
        def node(state: ParentState) -> str:
            if state["routing"]["run_predictive"]:
                return "predictive_agent"
            return "synthesizer_node"
        return node

    def orchestrate_predictive_tools(self):
        def node(state: PredSubgraphState):
            # query = state["input"]["input"]["state"].lower()
            #
            # # Default decision logic (very conservative)
            # if any(k in query for k in ["simulate", "scenario", "what if"]):
            #     decision = "Simulation_forecast"
            #
            # elif any(k in query for k in ["10 year", "20 year", "long term", "decade", "2050", "2040"]):
            #     decision = "Long_term_forecast"
            #
            # else:
            #     # Safe default
            #     decision = "Short_term_forecast"
            #
            # # Track decision in state (for debugging / observability)
            # state["control"]["next_action"] = decision
            return state
        return node


