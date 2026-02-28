from typing_extensions import TypedDict, List, Dict
from typing import Annotated
from operator import add

class InputState:
    query: str

class InternalState:
    state: dict

class OutputState:
    answer: str

class DecomposedState(TypedDict):
    input: InputState
    output: InternalState

class ControlState(TypedDict,total=False):
    step: int
    max_steps: int
    next_action: str
    terminate: bool
    confidence: float

class ReasoningState(TypedDict,total=False):
    thoughts: Annotated[list[str],add]
    candidates: Annotated[list[dict],add]
    scores: Annotated[list[float],add]
    selected: dict

class ToolState(TypedDict,total=False):
    tools_called: Annotated[list[str],add]
    tool_results: dict
    tool_errors: Annotated[list[str],add]

class ProvenanceState(TypedDict,total=False):
    sources: Annotated[list[str],add]
    citations: Annotated[list[str],add]
    assumptions: Annotated[list[str],add]

class SubgraphState(TypedDict):
    input: DecomposedState
    internal_output: InternalState
    control: ControlState
    reasoning: ReasoningState
    tools: ToolState
    provenance: ProvenanceState

class ParentState(TypedDict):
    input: InputState
    decomposed_input: DecomposedState
    routing: dict
    explanatory: SubgraphState
    predictive: SubgraphState
    output: OutputState

class InternalSynthesisState(TypedDict):
    input: InternalState
    output: InternalState

class ExternalSynthesisState(TypedDict):
    input: InternalState
    output: OutputState