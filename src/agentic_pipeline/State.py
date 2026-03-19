from typing_extensions import TypedDict, List, Dict
from typing import Annotated, Optional
from operator import add
from agentic_pipeline.ToT_Treenode import Treenode


class InputState(TypedDict):
    query: str

class InternalState(TypedDict):
    subgraph_output: dict

class OutputState(TypedDict):
    answer: str
    citations: list[str]

class DecomposedState(TypedDict):
    input: InputState
    new_output: dict

# class SubqueryBranchState(TypedDict, total=False):
#     subquery: str
#     query_type: str
#     tree: Annotated[list[Treenode],add]
#     plan: Annotated[list[dict],add]
#     result: dict

class ControlState(TypedDict,total=False):
    unsupported: bool

class ReasoningState(TypedDict,total=False):
    deduplicated_plan: dict

def merge_dicts(a: dict, b: dict) -> dict:
    merged_dict = dict(a)
    for key, value in b.items():
        if key in merged_dict:
            if isinstance(merged_dict[key], list) and isinstance(value, list):
                merged_dict[key] = merged_dict[key] + value
            elif isinstance(merged_dict[key], dict) and isinstance(value, dict):
                merged_dict[key] = {**merged_dict[key], **value}  # merge dicts
            else:
                merged_dict[key] = value  # overwrite scalar
        else:
            merged_dict[key] = value
    return merged_dict
class ToolState(TypedDict,total=False):
    tools_called: Annotated[list[str],add]
    operators_called: Annotated[list[str],add]
    tool_results: Annotated[dict, merge_dicts]
    tool_errors: Annotated[list[str],add]

class ProvenanceState(TypedDict,total=False):
    sources: Annotated[list[str],add]
    citations: Annotated[list[str],add]
    assumptions: Annotated[list[str],add]
    operator_trace: Annotated[list[dict], add]
#
# class CounterfactualState(TypedDict,total=False):
#     counterfactual_query: str
#     counterfactual_data: dict
#     counterfactual_answer: str

class ExpSubgraphState(TypedDict,total=False):
    input: DecomposedState
    internal_output: Annotated[InternalState, merge_dicts]
    internal_routing_input: dict
    internal_routing_output: list[dict]
    needs_graph: bool
    canonical: dict
    control: Annotated[ControlState,merge_dicts]
    reasoning: Annotated[ReasoningState,merge_dicts]
    tools: Annotated[ToolState,merge_dicts]
    provenance: Annotated[ProvenanceState,merge_dicts]
    subquery_results: Annotated[list[dict],add]
    #subquery_branches
    subquery: str
    query_type: str
    result: dict

class PredSubagentState(TypedDict,total=False):
    subquery: str
    query_type: str
    prediction_results: dict
    provenance: Annotated[ProvenanceState, merge_dicts]

class GraphBuilderState(TypedDict, total=False):
    subquery: str
    query_type: str
    retrieved_data: dict        # passed in from exp agent
    graph_output: dict          # populated by graph builder
    provenance: Annotated[ProvenanceState, merge_dicts]

class ParentState(TypedDict,total=False):
    input: InputState
    decomposed_input: DecomposedState
    routing: dict
    explanatory: Annotated[ExpSubgraphState, merge_dicts]
    output: Annotated[OutputState, merge_dicts]
