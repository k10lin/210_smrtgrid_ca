from typing_extensions import TypedDict, List, Dict
from typing import Annotated
from operator import add
from agentic_pipeline.ToT_Treenode import Treenode


class InputState(TypedDict):
    query: str

class InternalState(TypedDict):
    subgraph_output: dict

class OutputState(TypedDict):
    answer: str

class DecomposedState(TypedDict):
    input: InputState
    new_output: dict

class SubqueryBranchState(TypedDict, total=False):
    subquery: str
    query_type: str
    tree: Annotated[list[Treenode],add]
    plan: Annotated[list[dict],add]
    result: dict

class ControlState(TypedDict,total=False):
    unsupported: bool

class ReasoningState(TypedDict,total=False):
    deduplicated_plan: dict

def merge_dicts(a: dict, b: dict) -> dict:
   merged_dict = dict(a)
   for key, value in b.items():
       if key in merged_dict and isinstance(merged_dict[key], list) and isinstance(value, list):
           merged_dict[key] = merged_dict[key] + value
       else:
           merged_dict[key] = [value]
   return merged_dict

class ToolState(TypedDict,total=False):
    tools_called: Annotated[list[str],add]
    operators_called: Annotated[list[str],add]
    tool_results: dict
    tool_errors: Annotated[list[str],add]

class ProvenanceState(TypedDict,total=False):
    sources: Annotated[list[str],add]
    citations: Annotated[list[str],add]
    assumptions: Annotated[list[str],add]
    operator_trace: Annotated[list[dict], add]

class ExpSubgraphState(TypedDict,total=False):
    input: DecomposedState
    internal_output: InternalState
    internal_routing : Annotated[list[dict],add]
    control: Annotated[ControlState,merge_dicts]
    reasoning: Annotated[ReasoningState,merge_dicts]
    tools: Annotated[ToolState,merge_dicts]
    provenance: Annotated[ProvenanceState,merge_dicts]
    subquery_results: Annotated[list[dict],add]
    #subquery_branches
    subquery: str
    query_type: str
    subquery_plan: Annotated[list[dict],add]
    result: dict

class PredSubgraphState(TypedDict,total=False):
    input: DecomposedState
    internal_routing : Annotated[list[dict],add]
    internal_output: InternalState

class ParentState(TypedDict,total=False):
    input: InputState
    decomposed_input: DecomposedState
    routing: dict
    explanatory: ExpSubgraphState
    predictive: PredSubgraphState
    output: OutputState
