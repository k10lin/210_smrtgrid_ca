from agentic_pipeline.Bedrock_Utils import bedrock_converse, bedrock_invoke
from dataclasses import dataclass

import boto3

from agentic_pipeline.ToT_Treenode import Treenode
import json
from collections import deque, defaultdict
from copy import deepcopy, copy
from agentic_pipeline.State import ExpSubgraphState
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import ChatPromptTemplate
from ollama._client import Client
from ollama._types import Options
import editdistance
from openai import OpenAI
from pydantic import BaseModel
from typing import List, Optional, Literal
from agentic_pipeline.Agentic_RAG_Utils import get_base_feature
from pydantic import field_validator


class AppliedOperator(BaseModel):
    operator: str
    input_features: List[str]  # was applied_to
    output_features: List[str]  # was output
    agg_metric: Optional[str] = None
    params: Optional[dict] = None
    group_by: Optional[str] = None


class OperatorEvalOutput(BaseModel):
    output_features: List[str]
    sufficient: bool
    applied_operators: List[AppliedOperator]


class FeatureEvalOutput(BaseModel):
    sufficient: bool
    missing_operators: List[str]
    missing_feature_groups: List[str]


class BestPlanSelection(BaseModel):
    best_index: int


class QueryIntent(BaseModel):
    primary_intent: Literal["ratio", "peak", "count", "threshold_exceedance", "trend", "retrieve",
                            "average", "cumulative", "correlation"]

    @field_validator("primary_intent", mode="before")
    @classmethod
    def normalize_intent(cls, v):
        mapping = {
            "sum": "cumulative",
            "total": "cumulative",
            "aggregate": "cumulative",
            "maximum": "peak",
            "minimum": "peak",
            "max": "peak",
            "min": "peak",
            "frequency": "count",
            "relationship": "correlation",
            "comparison": "ratio",
        }
        return mapping.get(v.lower(), v)
    agg_direction: Optional[Literal["min", "max", "mean", "sum"]] = None

    concept: Literal[
        "total_daily_electricity_usage",
        "hdd65",
        "cdd65",
        "tavg_k",
        "tmin_k",
        "dpt_morning_k_mean",
        "dpt_afternoon_k_mean",
        "spfh_peak_kgkg_mean",
        "cloud_cover_pct_mean",
        "wind_low_ms_mean",
        "wind_peak_ms_mean",
        "cuml_utility_cap",
        "per_capita_personal_income_adjusted",
        "bev",
        "total_pop",
        "multiple"
    ]
    secondary_concept: Optional[Literal[
        "total_daily_electricity_usage",
        "hdd65",
        "cdd65",
        "tavg_k",
        "tmin_k",
        "dpt_morning_k_mean",
        "dpt_afternoon_k_mean",
        "spfh_peak_kgkg_mean",
        "cloud_cover_pct_mean",
        "wind_low_ms_mean",
        "wind_peak_ms_mean",
        "cuml_utility_cap",
        "per_capita_personal_income_adjusted",
        "bev",
        "total_pop",
        "area"
    ]] = None
    requires_comparison: bool
    requires_group_by: bool = False
    group_by_field: Optional[Literal["county", "date", "year", "month"]] = None
    requires_threshold_filter: bool
    output_type: Literal["scalar", "row_set", "ratio"]
    geography_level: Optional[str] = None
    geography_name: Optional[str] = None


class ToTReasoner:
    def __init__(self, client, feature_taxonomy, feature_glossary, operator_transitions, operator_definitions, operator_registry):
        # self.client = client
        self.feature_taxonomy = feature_taxonomy
        self.feature_glossary = feature_glossary
        self.operator_transitions = operator_transitions
        self.operator_definitions = operator_definitions
        self.operator_registry = operator_registry
        self.tree_of_thoughts = []
        self.sufficient_terminal = None
        self.claude_rt_bdrck = boto3.client(
            "bedrock-runtime", region_name="us-east-1")
        self.OPERATOR_FEATURE_ELIGIBILITY = {
            "extreme_event_subset": {
                "total_daily_electricity_usage",
                "hdd65",
                "cdd65",
                "tavg_k",
                "tmin_k",
                "wind_peak_ms_mean",
                "cloud_cover_pct_mean",
                "spfh_peak_kgkg_mean",
                "dpt_morning_k_mean",
                "dpt_afternoon_k_mean",
            }
            # time_window_filter, aggregation, normalization = all features
        }

    def construct_tree(self, query: str):
        self.tree_of_thoughts = []
        added_features = set()
        root = Treenode(hypothesis=query, parent=None)
        self.tree_of_thoughts.append(root)

        for riu, atomic_riu in self.feature_taxonomy.items():
            for key, values in atomic_riu.items():
                for feature in values:
                    if feature not in added_features:
                        hypothesis = f"{feature} may provide evidence relevant to answering the sub-question"
                        parent = root
                        child = Treenode(feature=feature, feature_grp=riu, hypothesis=hypothesis, node_type="feature",
                                         parent=parent)
                        parent.add_child(child)
                        added_features.add(feature)

        print("Root:", root.hypothesis)

        return root, added_features

    def generate_pruning_prompt(self, query, intent, feature_set):

        sys_prompt = (
            """You are a binary feature selection expert for a data retrieval pipeline.
    
            <task>
            Score each feature as RELEVANT (1) or IRRELEVANT (0) based on whether it directly measures 
            a concept in the query.
            </task>
    
            <critical_rule>
            Before scoring any feature, ask yourself:
            "Does this query ask about a SPECIFIC sub-category of a broader concept?"
    
            If YES — a feature is only relevant if it measures that specific sub-category directly.
            A broader feature that measures the parent category is NOT a valid substitute, 
            regardless of what operators are applied. Operators transform data, they do not 
            change what the underlying data measures.
    
            If NO domain-specific feature exists in the candidate list for that sub-category, 
            return 0 for ALL features. Do not substitute. Do not approximate.
    
            Examples of specific vs broad:
            - "data center load" is a sub-category of "electricity load" → general load features score 0
            - "EV charging load" is a sub-category of "electricity load" → general load features score 0  
            - "industrial electricity usage" is a sub-category of "electricity usage" → general usage scores 0
            - "peak demand" is NOT a sub-category — it is a transformation of load → load features score 1
            - "per capita electricity usage" is NOT a sub-category — it is load/population → load + pop score 1
    
            The test: would a domain expert say "this feature measures exactly what the query asks about, 
            not just something related to it"? If no, score 0.
            </critical_rule>
    
            <rules>
            - Match on semantics not keywords: 'peak demand' matches electricity usage features, not capacity features
            - 'existing', 'actual', 'historical' → exclude pred_ prefixed features
            - 'forecasted', 'predicted', 'projected' → exclude non-pred_ features
            - 'per capita', 'per person' → include total_pop
            - 'ratio', 'relative to', 'as a percentage of' → include BOTH numerator and denominator features
            - total_pop → 0 unless query asks for per-capita values
            - Prefer domain-specific features over general ones:
               cdd65 is more specific than tavg_k for extreme heat day queries
            - Only include tavg_k if no degree-day feature (cdd65, hdd65) is available
            - When multiple features measure the same concept, select the one whose name most closely 
              matches the query terminology
            - If genuinely ambiguous between two features, output 1 for both
            </rules>
    
            <scoring_procedure>
            For each query, follow these steps in order:
            1. Identify what concept the query is specifically asking about
            2. Determine if that concept is a sub-category of something broader
            3. If yes — scan the candidate features for one that measures that sub-category directly
            4. If no direct match exists → return 0 for all candidates
            5. If a direct match exists → score 1 for it, 0 for broader substitutes
            6. If the concept is a transformation (aggregation, ratio, per-capita) of a broader 
               feature → score 1 for the broader feature since operators can derive the answer
            </scoring_procedure>
    
            <output_format>
            Return a single JSON object only. Keys must exactly match the provided feature names. 
            Values must be 0 or 1. No additional text, no markdown, no explanation.
            </output_format>"""
        )
        user_prompt = (
            f"<query>{query}</query>\n\n"
        )

        # Inject secondary concept hint for correlation intents
        if intent.primary_intent == "correlation" and intent.secondary_concept:
            user_prompt += (
                f"<note>This query asks about the relationship between TWO concepts: "
                f"'{intent.concept}' AND '{intent.secondary_concept}'. "
                f"Features that measure EITHER concept are relevant and should score 1.</note>\n\n"
            )

        user_prompt += (
                "<features>\n"
                + "\n".join(
            [f"  <feature name='{f}'>{self.feature_glossary[f]['description']}</feature>" for f in feature_set])
                + "\n</features>"
        )

        return sys_prompt, user_prompt

    def generate_scores_level_1(self, sys_prompt, user_prompt, schema):
        model_id = "us.anthropic.claude-sonnet-4-6"
        response = bedrock_converse(self.claude_rt_bdrck,
                                    modelId=model_id,
                                    system=[{"text": sys_prompt}],
                                    messages=[
                                        {"role": "user", "content": [
                                            {"text": user_prompt}]}
                                    ],
                                    inferenceConfig={
                                        "maxTokens": 512, "temperature": 0.1},
                                    toolConfig={
                                        "tools": [{
                                            "toolSpec": {
                                                "name": "feature_classification",
                                                "description": "Classify a feature as relevant or irrelevant to a query",
                                                "inputSchema": {"json": schema},
                                            }
                                        }],
                                        "toolChoice": {"tool": {"name": "feature_classification"}}
                                    }
                                    )
        result = response["output"]["message"]["content"][0]["toolUse"]["input"]
        result = [feature.lower() for feature, rel in result.items() if rel]
        return result

    def prune_tree_on_relevance(self, relevant_features, root):

        pruned_children = []
        for child in root.children:
            if child.feature in set(relevant_features):
                pruned_children.append(child)
        root.children = pruned_children
        print("Pruned level 1 children:")
        for child in root.children:
            print("-", child.hypothesis)

    def generate_feature_eval_prompt(self, root, node, valid_ops, excluded_ops, intent):
        feature_desc_records = []
        sys_prompt = (
            "You are evaluating whether a feature needs additional operators to answer a query.\n\n"
            "<task>\n"
            " Determine if the current feature is sufficient, or if additional operators or feature groups are needed.\n\n"
            " You must assess SEMANTIC SUFFICIENCY — does this feature's name and meaning "
            "directly correspond to what the hypothesis asks for?\n"
            "Operators transform data — they do NOT change what the underlying data measures."
            "Available operators:\n"
            "- time_window_filter: restrict to contiguous date range\n"
            "- extreme_event_subset: filter rows exceeding 95th percentile threshold. "
            "ONLY valid for threshold_exceedance intent.\n"
            "- aggregation: summarize values. Valid metrics: max, min, median, mean, sum, count\n"
            "- normalization: ratio between two scalar features\n\n"

            "Available feature groups: Load metrics, Weather features, "
            "Population and demographic, Infrastructure features\n\n"

            "Operator ordering rules — CRITICAL:\n"
            "- time_window_filter MUST always be the first operator suggested\n"
            "- aggregation can ONLY follow time_window_filter, never directly on a raw feature\n"
            "- missing_operators must reflect only the NEXT immediate operator needed\n"
            "- If time_window_filter has not been applied yet, ALWAYS suggest time_window_filter first\n"
            "- NEVER suggest aggregation as the first/only missing operator\n\n"

            "Rules:\n"
            "- Only suggest operators listed as valid in the query context below.\n"
            "- Never suggest operators listed as excluded in the query context below.\n"
            "- Only suggest missing_feature_groups if strictly required to answer the query.\n"
            "- Do NOT suggest groups already in visited feature groups.\n"
            "- List only operators not yet applied that are needed.\n"
            "- NEVER suggest pred_ prefixed features unless query specifies predicted/forecasted values.\n"
            "</task>\n\n"

            "<output_format>\n"
            "Return JSON only: {\"sufficient\": bool, \"missing_feature_groups\": [], \"missing_operators\": []}\n"
            "</output_format>"
        )

        user_prompt = (
            "<query_context>\n"
            "Query: {query}\n"
            "Intent: {intent_primary}\n"
            "Requires comparison: {intent_requires_comparison}\n"
            "Requires threshold filtering: {intent_requires_threshold}\n"
            "Valid operators for this intent: {valid_operators}\n"
            "Excluded operators for this intent: {excluded_operators}\n"
            "</query_context>\n\n"
            "<feature_context>\n"
            "Current feature: {current_feature} — {current_feature_description}\n"
            "Operators already applied: {applied_operators}\n"
            "Visited feature groups: {visited_feature_groups}\n"
            "</feature_context>"
        )

        for ft in node.record["features"]:
            if ft in self.feature_glossary:
                feature_desc_records.append(
                    f"- {ft}: {self.feature_glossary[ft]}")
            else:
                feature_desc_records.append(f"- {ft}: derived feature")
        filled_user_prompt = user_prompt.format(
            query=root.hypothesis,
            intent_primary=intent.primary_intent,
            intent_requires_comparison=intent.requires_comparison,
            intent_requires_threshold=intent.requires_threshold_filter,
            valid_operators=valid_ops,
            excluded_operators=excluded_ops,
            current_feature=node.feature,
            current_feature_description=self.feature_glossary.get(
                node.feature, "").get("description", ""),
            applied_operators=", ".join(
                f"{op.operator}({', '.join(op.input_features)}) -> {op.output_features}"
                for op in node.record.get("applied_operators", [])
            ) or "none",
            visited_feature_groups=", ".join(
                node.record["feature_groups"]) or "none"

        )

        return sys_prompt, filled_user_prompt

    def generate_operator_eval_prompt(self, root, node, valid_ops, valid_next_ops, excluded_ops, intent: QueryIntent):
        feature_desc_records = []
        # valid_next_operators = self.operator_transitions.get(node.feature, set())
        # valid_operators = self.get_valid_operators_for_intent(intent)

        system_prompt = (
            "<task>"
            "Apply the operator to the most relevant feature(s).\n\n"
            "Rules:\n"
            "- Only use operators listed as valid in the query context below.\n"
            "- Prefer derived features over raw features.\n"
            "- Copy feature names EXACTLY.\n"
            "- Name output as <operator>_<base_feature_name>.\n"
            "- missing_feature_groups: ONLY for ratio intent, otherwise return [].\n\n"
	    "- extreme_event_subset: ONLY valid for threshold_exceedance intent — never suggest it for any other intent\n"
	    "- valid_operators in query context is the authoritative list — never suggest operators outside it\n"
	    "- For count intent: ALWAYS use agg_metric='count' regardless of agg_direction\n"
	    "- agg_direction only applies to peak, average, cumulative intents\n"
	    "Metric selection (aggregation only, never null):\n"
            "- max → peak, highest, worst-case, maximum\n"
            "- sum → total, cumulative, combined\n"
            "- count → how many, number of, count of days\n"
            "- mean → average, typical, mean\n"
            "- min → lowest, minimum\n\n"
            "- If requires_group_by is True, aggregation must include a group_by field\n"
            "- group_by options: county (for multi-county comparisons), date, year, month\n"
            "- ALWAYS use agg_direction from query context to set agg_metric when provided\n"
            "- agg_direction='max' → agg_metric='max'\n"
            "- agg_direction='min' → agg_metric='min'\n"
            "- agg_direction='mean' → agg_metric='mean'\n"
            "- agg_direction='sum' → agg_metric='sum'\n"
            "Sufficiency rules:\n"
            "- sufficient=True ONLY when the current operator produces the expected output type from context.\n"
            "- time_window_filter output type: row_set → never sufficient unless intent is 'retrieve'.\n"
            "- extreme_event_subset output type: row_set → never sufficient unless intent is 'retrieve'.\n"
            "- aggregation output type: scalar → sufficient if intent is 'peak', 'count', 'average' AND requires_group_by=False.\n"
            "- aggregation with group_by → output type: row_set → sufficient if requires_group_by=True.\n"
            "- normalization output type: ratio → sufficient if intent is 'ratio' or 'relative_comparison'.\n"
            "</task>"
        )
        user_prompt = (
            "<query_context>\n"
            "Query: {query}\n"
            "Intent: {intent_primary}\n"
            "Geography level: {geography_level}\n"
            "Geography name: {geography_name}\n"
            "Requires comparison: {intent_requires_comparison}\n"
            "Requires group by: {requires_group_by}\n"
            "Group by field: {group_by_field}\n"
            "Requires threshold filtering: {intent_requires_threshold}\n"
            "Agg direction from query: {agg_direction}\n"
            "Expected output type: {intent_output_type}\n"
            "Valid operators for this intent: {valid_operators}\n"
            "Excluded operators for this intent: {excluded_operators}\n"
            "</query_context>\n\n"

            "<operator_context>\n"
            "Operator: {operator} — {operator_definition}\n"
            "Input features: {features}\n"
            "Feature types: {feature_types}\n"
            "Derived features: {derived_features}\n"
            "Already applied: {applied_operators}\n"
            "Valid next operators: {valid_next_operators}\n"
            "</operator_context>"
        )
        for ft in node.record["features"]:
            if ft in self.feature_glossary:
                feature_desc_records.append(
                    f"- {ft}: {self.feature_glossary[ft]['description']}")
            else:
                feature_desc_records.append(f"- {ft}: derived feature")

        filled_user_prompt = user_prompt.format(
            query=root.hypothesis,
            intent_primary=intent.primary_intent,
            geography_level=intent.geography_level or "unknown",
            geography_name=intent.geography_name or "unknown",
            intent_requires_comparison=intent.requires_comparison,
            requires_group_by=intent.requires_group_by,
            group_by_field=intent.group_by_field or "none",
            intent_requires_threshold=intent.requires_threshold_filter,
            agg_direction=intent.agg_direction or "none",
            intent_output_type=intent.output_type,
            valid_operators=valid_ops,
            excluded_operators=excluded_ops,
            features="\n".join(f"- {f}" for f in node.record["features"]),
            feature_description="\n".join(feature_desc_records),
            feature_types="\n".join(
                f"- {f}: {self.feature_glossary[f]['type']} (default agg: {self.feature_glossary[f]['agg_default']})"
                for f in node.record["features"]
                if f in self.feature_glossary
            ),
            derived_features="\n".join(
                f"- {f}" for f in node.record["derived_features"]) or "none",
            operator=node.feature,
            operator_definition=self.operator_definitions.get(
                node.feature, "No definition available"),
            applied_operators=", ".join(
                f"{op.operator}({', '.join(op.input_features)}) -> {op.output_features}"
                for op in node.record.get("applied_operators", [])
            ) or "none",
            valid_next_operators=", ".join(valid_next_ops) or "none"
        )

        return system_prompt, filled_user_prompt

    def get_next_valid_operators(self, current_operator: str, valid_ops) -> list[str]:
        structural = self.operator_transitions.get(current_operator, set())
        semantic = set(valid_ops)
        return list(structural & semantic)

    def get_parent_operator(self, node):
        current = node.parent
        while current:
            if current.node_type == "operator":
                return current.feature
            current = current.parent
        return None

    def copy_record(self, record):
        return {
            "features": record["features"].copy(),
            "derived_features": record["derived_features"].copy(),
            "feature_groups": record["feature_groups"].copy(),
            "operators": record["operators"].copy(),
            "applied_operators": [copy(op) for op in record["applied_operators"]]
        }

    def get_all_visited_nodes(self):
        visited = []
        nodes_queue = deque([self.tree_of_thoughts[0]])
        while nodes_queue:
            node = nodes_queue.popleft()
            if node.evidence:
                visited.append(node)
            for child in node.children:
                nodes_queue.append(child)
        return visited

    def canonical_derived_name(self, operator: str, features: List[str]) -> str:
        return [f"{operator}_{get_base_feature(f)}" for f in features]

    def is_operator_eligible_for_features(self, operator: str, features: set) -> bool:
        if operator not in self.OPERATOR_FEATURE_ELIGIBILITY:
            return True  # no restriction — all features eligible
        eligible = self.OPERATOR_FEATURE_ELIGIBILITY[operator]
        # at least one feature in the node must be eligible
        return any(
            get_base_feature(f) in eligible
            for f in features
        )

    def traverse_expand_tree(self, valid_operators, excluded_operators, intent: QueryIntent):
        root = self.tree_of_thoughts[0]
        root.depth = 0
        max_depth = 5
        nodes_queue = deque([root])
        sufficient_terminals = []
        SKIP_FEATURES = {"date", "month", "hour_of_max"}
        print(
            f"traverse start - root children: {[c.feature for c in root.children]}")
        print(f"traverse start - root hypothesis: {root.hypothesis}")
        while nodes_queue:

            node = nodes_queue.popleft()
            print(f"[DEQUEUE] type={node.node_type}, name={node.feature}, depth={node.depth}")
            if node.terminal:
                continue
            print(f"[SKIP] {node.feature} in SKIP_FEATURES")
            if node.node_type == "feature":
                if node.feature in SKIP_FEATURES:
                    node.terminal = True
                    continue
                # print(f"evaluating feature node: {node.feature}, record: {node.record}")
                node.record["features"].add(node.feature)
                node.record["feature_groups"].add(node.feature_grp)
                parent_op = self.get_parent_operator(node)
                feature_sys_prompt, feature_user_prompt = self.generate_feature_eval_prompt(root, node, valid_operators,
                                                                                            excluded_operators, intent)
                assessed_evidence = self.generate_suff_score(
                    feature_sys_prompt, feature_user_prompt, intent, node_type="feature")
                # print(f"RAW feature eval {node.feature}: {assessed_evidence}")

                if assessed_evidence.sufficient:
                    assessed_evidence.sufficient = False
                    if not assessed_evidence.missing_operators:
                        assessed_evidence.missing_operators = [
                            "time_window_filter"]

                    # print(f"Overriding sufficient=True for feature node: {node.feature}")

                node.evidence = assessed_evidence
                # add here
                print(
                    f"[ToT DEBUG FEATURE] feature={node.feature}, missing_operators={assessed_evidence.missing_operators}, missing_groups={assessed_evidence.missing_feature_groups}")

                # Add missing feature groups and operators to node's children
                existing_children = {c.feature for c in node.children}

                if assessed_evidence.missing_feature_groups:
                    for missing_feature_group in assessed_evidence.missing_feature_groups:
                        if missing_feature_group not in self.feature_taxonomy:
                            continue
                        for features in self.feature_taxonomy[missing_feature_group].values():
                            for feature in features:
                                if feature in node.record["features"]:
                                    continue
                                if feature in existing_children:
                                    continue
                                child_node = Treenode(feature=feature, feature_grp=missing_feature_group,
                                                        node_type="feature", parent=node)
                                node.add_child(child_node)
                                existing_children.add(feature)
                                print(f"[ADD_CHILD] {node.feature} → {child_node.feature} ({child_node.node_type})")

                if assessed_evidence.missing_operators:
                    for missing_operator in assessed_evidence.missing_operators:
                        if missing_operator not in node.record["operators"]:
                            structural_next = self.operator_transitions.get(
                                parent_op, set())
                            if missing_operator in structural_next and missing_operator in set(valid_operators):
                                child_node = Treenode(feature=missing_operator, node_type="operator", parent=node)
                                node.add_child(child_node)
                                print(f"[ADD_CHILD] {node.feature} → {child_node.feature} ({child_node.node_type})")

            elif node.node_type == "operator":
                # print(f"evaluating operator: {node.feature}, depth: {node.depth}, "
                #      f"features in record: {node.record['features']}")
                if not self.is_operator_eligible_for_features(
                        node.feature,
                        node.record["features"] | node.record["derived_features"]):
                    node.terminal = True
                    print(
                        f"Skipping {node.feature} — no eligible features in record")
                    continue
                if node.feature == "normalization":
                    for sibling in root.children:
                        if sibling.node_type == "feature" and sibling.feature not in SKIP_FEATURES:
                            node.record["features"].add(sibling.feature)
                            for visited in self.get_all_visited_nodes():
                                if sibling.feature in visited.record.get("features", set()):
                                    node.record["derived_features"].update(
                                        visited.record.get(
                                            "derived_features", set())
                                    )
                                    for op in visited.record.get("applied_operators", []):
                                        base_features = {get_base_feature(f) for f in
                                                         op.input_features + op.output_features}
                                        if sibling.feature in base_features:
                                            if op not in node.record["applied_operators"]:
                                                node.record["applied_operators"].append(
                                                    op)
                node.record["operators"].add(node.feature)
                valid_next_ops = self.get_next_valid_operators(
                    node.feature, valid_operators)
                operator_sys_prompt, operator_user_prompt = self.generate_operator_eval_prompt(root, node, valid_operators,
                                                                                               valid_next_ops, excluded_operators, intent)
                assessed_evidence = self.generate_suff_score(
                    operator_sys_prompt, operator_user_prompt, intent, node_type="operator")
                # add this
                print(f"[ToT DEBUG] operator={node.feature}, sufficient={assessed_evidence.sufficient if assessed_evidence else None}, intent={intent.primary_intent}, requires_group_by={intent.requires_group_by}, output_type={intent.output_type}")

                if assessed_evidence and assessed_evidence.applied_operators:
                    for op in assessed_evidence.applied_operators:
                        if op.operator == "time_window_filter":
                            if not hasattr(op, "params") or op.params is None:
                                op.params = {}
                            if intent.geography_level == "state":
                                op.params["state"] = intent.geography_name
                                op.params.pop("county", None)
                            elif intent.geography_level == "county":
                                op.params["county"] = intent.geography_name
                                op.params.pop("state", None)
                        op.output_features = self.canonical_derived_name(
                            op.operator, op.input_features)
                node.evidence = assessed_evidence
                # print(f"RAW operator eval {node.feature}: {assessed_evidence}")

                # normalize and track derived features
                valid_features = node.record["features"] | node.record["derived_features"]
                cleaned_ops = []
                for op in assessed_evidence.applied_operators:
                    op.output_features = [
                        f.replace(":", "_").replace(" ", "_").strip()
                        for f in op.output_features
                    ]
                    op.input_features = [
                        f.replace(":", "_").replace(" ", "_").strip()
                        for f in op.input_features
                    ]
                    # fuzzy match back to valid features
                    op.input_features = [
                        min(valid_features, key=lambda v: editdistance.eval(f, v))
                        if f not in valid_features else f
                        for f in op.input_features
                    ]
                    # rebuild output canonically
                    if op.input_features:

                        op.output_features = self.canonical_derived_name(
                            op.operator, op.input_features)
                        cleaned_ops.append(op)

                assessed_evidence.applied_operators = cleaned_ops

                for i, feat in enumerate(assessed_evidence.output_features):
                    assessed_evidence.output_features[i] = feat.replace(
                        ":", "_").replace(" ", "_").strip()

                node.record["applied_operators"].extend(
                    assessed_evidence.applied_operators)
                # print(f"after extend: {node.record['applied_operators']}")

                for op in assessed_evidence.applied_operators:
                    node.record["derived_features"].update(op.output_features)

                if node.evidence.sufficient:
                    if intent.primary_intent == "correlation":
                        covered = {
                            get_base_feature(f)
                            for op in node.record["applied_operators"]
                            for f in op.input_features
                        }
                        if intent.concept not in covered or intent.secondary_concept not in covered:
                            node.evidence.sufficient = False  # override — not actually sufficient yet
                    if node.evidence.sufficient:
                        node.terminal = True
                        sufficient_terminals.append(node)
                        print(f"[TERMINAL] {node.feature} marked sufficient")
                    valid_next = self.get_next_valid_operators(
                        node.feature, valid_operators)
                    for next_op in valid_next:
                        if next_op not in node.record["operators"]:
                            child_node = Treenode(feature=next_op, node_type="operator", parent=node)
                            node.add_child(child_node)
                            print(f"[ADD_CHILD] {node.feature} → {child_node.feature} ({child_node.node_type})")

            for child in node.children:
                child.record = self.copy_record(node.record)
                child.depth = node.depth + 1

                if child.depth >= max_depth:
                    child.terminal = True
                    # print(f"marked terminal (depth={child.depth}): {child.feature}")

                if not child.terminal:
                    nodes_queue.append(child)
        if intent.primary_intent == "correlation":
            primary = intent.concept
            secondary = intent.secondary_concept

            def covers_both(terminal):
                covered = {
                    get_base_feature(f)
                    for op in terminal.record["applied_operators"]
                    for f in op.input_features
                }
                return primary in covered and secondary in covered

            both_covered = [t for t in sufficient_terminals if covers_both(t)]

            if both_covered:
                # pick the one with the shortest clean plan (simplest sufficient path)
                self.sufficient_terminal = min(
                    both_covered,
                    key=lambda t: len(t.record["applied_operators"])
                )
            elif sufficient_terminals:
                # fallback: try to merge the best primary + best secondary terminal
                primary_term = next(
                    (t for t in sufficient_terminals
                     if primary in {get_base_feature(f)
                                    for op in t.record["applied_operators"]
                                    for f in op.input_features}),
                    None
                )
                secondary_term = next(
                    (t for t in sufficient_terminals
                     if secondary in {get_base_feature(f)
                                      for op in t.record["applied_operators"]
                                      for f in op.input_features}),
                    None
                )
                if primary_term and secondary_term:
                    for op in secondary_term.record["applied_operators"]:
                        if op not in primary_term.record["applied_operators"]:
                            primary_term.record["applied_operators"].append(op)
                    primary_term.record["features"].update(secondary_term.record["features"])
                    primary_term.record["derived_features"].update(secondary_term.record["derived_features"])
                    self.sufficient_terminal = primary_term
                else:
                    self.sufficient_terminal = sufficient_terminals[0]
            else:
                self.sufficient_terminal = None

            if self.sufficient_terminal:
                self.sufficient_terminal.record["applied_operators"] = self.clean_plan(
                    self.sufficient_terminal.record["applied_operators"]
                )
            # terminals_by_feature = {}
            # for t in sufficient_terminals:
            #     root_feature = next(
            #         (c.feature for c in root.children
            #          if c.node_type == "feature" and
            #          any(get_base_feature(f) == c.feature
            #              for op in t.record["applied_operators"]
            #              for f in op.input_features)),
            #         None
            #     )
            #     if root_feature and root_feature not in terminals_by_feature:
            #         terminals_by_feature[root_feature] = t
            #
            # # Prefer primary and secondary concept features specifically
            # primary = intent.concept
            # secondary = intent.secondary_concept
            # chosen = {}
            # for feat, term in terminals_by_feature.items():
            #     if feat == primary:
            #         chosen[feat] = term
            #     elif feat == secondary:
            #         chosen[feat] = term
            #
            # # Fallback: just take first two if concept matching fails
            # if len(chosen) < 2:
            #     chosen = dict(list(terminals_by_feature.items())[:2])
            #
            # if chosen:
            #     best = list(chosen.values())[0]
            #     for other in list(chosen.values())[1:]:
            #         for op in other.record["applied_operators"]:
            #             if op not in best.record["applied_operators"]:
            #                 best.record["applied_operators"].append(op)
            #         best.record["features"].update(other.record["features"])
            #         best.record["derived_features"].update(other.record["derived_features"])
            #     self.sufficient_terminal = best
            #     self.sufficient_terminal.record["applied_operators"] = self.clean_plan(
            #         self.sufficient_terminal.record["applied_operators"]
            #     )
            # elif sufficient_terminals:
            #     self.sufficient_terminal = sufficient_terminals[0]
            # else:
            #     self.sufficient_terminal = None
        else:
            if len(sufficient_terminals) == 1:
                self.sufficient_terminal = sufficient_terminals[0]
            else:
                self.sufficient_terminal = self.select_best_terminal(
                    sufficient_terminals, root.hypothesis)
            if self.sufficient_terminal is not None:
                self.sufficient_terminal.record["applied_operators"] = self.clean_plan(
                    self.sufficient_terminal.record["applied_operators"]
                )
            else:
                print(
                    f"WARNING: No sufficient terminal found for: {root.hypothesis}")


    def select_best_terminal(self, terminals, hypothesis, max_retries=3):
        if not terminals:
            return None
        if len(terminals) == 1:
            return terminals[0]

        terminal_descriptions = "\n".join([
            f"{i}: operators={[op.operator for op in t.record['applied_operators']]}, "
            f"output={[op.output_features for op in t.record['applied_operators']]}"
            for i, t in enumerate(terminals)
        ])

        prompt = (
            f"Query: {hypothesis}\n\n"
            f"Execution plans:\n{terminal_descriptions}\n\n"
            f"Select the most appropriate plan index (0 to {len(terminals) - 1})."
            f"Rules:\n"
            f"- Prefer shorter operator chains unless an intermediate operator is semantically required.\n"
            f"- extreme_event_subset is semantically required ONLY when the query asks to count or analyze "
            f"occurrences of a condition being met (e.g. days above a threshold, events exceeding a limit). "
            f"It is NOT required when the query asks for a peak, maximum, total, or average value.\n"
            f"- If extreme_event_subset is not semantically required, prefer the plan without it."
            f"- Never select a plan that uses pred_ prefixed features unless the query "
            f"explicitly asks for predicted or forecasted values.\n"
        )

        schema = BestPlanSelection.model_json_schema()

        for attempt in range(max_retries):
            try:
                response = bedrock_converse(self.claude_rt_bdrck,
                                            modelId="us.anthropic.claude-sonnet-4-6",
                                            system=[
                                                {"text": "You are an expert at selecting optimal query execution plans."}],
                                            messages=[
                                                {"role": "user", "content": [{"text": prompt}]}],
                                            inferenceConfig={
                                                "maxTokens": 256, "temperature": 0.1},
                                            toolConfig={
                                                "tools": [{"toolSpec": {
                                                    "name": "best_plan_selection",
                                                    "description": "Select the best execution plan index",
                                                    "inputSchema": {"json": schema}
                                                }}],
                                                "toolChoice": {"tool": {"name": "best_plan_selection"}}
                                            }
                                            )
                for block in response["output"]["message"]["content"]:
                    if "toolUse" in block:
                        best_index = block["toolUse"]["input"]["best_index"]
                        if 0 <= best_index < len(terminals):
                            return terminals[best_index]
            except Exception as e:
                print(f"Attempt {attempt + 1} failed: {e}")

        print(
            f"select_best_terminal failed after {max_retries} retries, defaulting to index 0")
        return terminals[0]

    def clean_plan(self, applied_operators: List[AppliedOperator]) -> List[AppliedOperator]:
        derived = {}  # base_feature -> latest derived name, ordered by insertion
        cleaned = []

        for op in applied_operators:
            resolved_inputs = []
            for f in op.input_features:
                base = get_base_feature(f)
                # use most recent derived version of this base feature
                resolved_inputs.append(derived.get(base, f))

            op.input_features = resolved_inputs
            cleaned.append(op)

            # register outputs — overwrites previous derived version for same base
            for out in op.output_features:
                derived[get_base_feature(out)] = out

        return cleaned

    def generate_suff_score(self, sys_prompt, user_prompt, intent, node_type="feature"):
        model_id = "us.anthropic.claude-opus-4-6-v1"
        if node_type == "feature":
            schema = FeatureEvalOutput.model_json_schema()
            tool_name = "feature_eval"
        else:
            schema = OperatorEvalOutput.model_json_schema()
            tool_name = "operator_eval"

        response = bedrock_converse(self.claude_rt_bdrck,
                                    modelId=model_id,
                                    system=[{"text": sys_prompt}],
                                    messages=[
                                        {"role": "user", "content": [{"text": user_prompt}]}],
                                    inferenceConfig={"maxTokens": 16000},
                                    toolConfig={
                                        "tools": [{"toolSpec": {
                                            "name": tool_name,
                                            "description": f"Output the {node_type} evaluation result",
                                            "inputSchema": {"json": schema}
                                        }}],
                                        "toolChoice": {"tool": {"name": tool_name}}
                                    }
                                    )

        for block in response["output"]["message"]["content"]:
            if "toolUse" in block:
                data = block["toolUse"]["input"]
                try:
                    result = FeatureEvalOutput(
                        **data) if node_type == "feature" else OperatorEvalOutput(**data)

                    # Post-LLM guard — runs AFTER result is constructed
                    if node_type == "operator" and intent is not None:
                        if not result.applied_operators:
                            result.sufficient = False
                        else:
                            last_op = result.applied_operators[-1].operator
                            valid_terminals = self.operator_registry[last_op]["terminal_for_output_types"]
                            print(
                                f"DEBUG: last_op={last_op}, output_type={intent.output_type}, valid_terminals={valid_terminals}")

                            if intent.output_type in valid_terminals:
                                # Promote: this operator CAN terminate, force it sufficient
                                if last_op == "time_window_filter" and intent.requires_threshold_filter:
                                    result.sufficient = False  # must continue to extreme_event_subset
                                else:
                                    result.sufficient = True

                                # if not result.sufficient:
                                #     print(f"Sufficiency promote: {last_op} is valid terminal for {intent.output_type}")
                                #     result.sufficient = True
                            else:
                                # Demote: this operator CANNOT terminate, force it insufficient
                                if result.sufficient:
                                    print(
                                        f"Sufficiency override: {last_op} cannot terminate {intent.output_type} query")
                                    result.sufficient = False
                            # if intent.output_type not in valid_terminals:
                            #     print(f"Sufficiency override: {last_op} cannot terminate {intent.output_type} query")
                            #     result.sufficient = False

                    return result
                except Exception as e:
                    print(
                        f"Schema validation failed for {node_type}: {e}\nData: {data}")
                    return None

        print(f"No toolUse block found for {node_type}")
        return None
