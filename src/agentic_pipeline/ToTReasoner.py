from agentic_pipeline.ToT_Treenode import Treenode
import json
from collections import deque, defaultdict
from copy import deepcopy, copy
from agentic_pipeline.State import ExpSubgraphState, SubqueryBranchState
from langchain_core.prompts import ChatPromptTemplate
from ollama._client import Client
from ollama._types import Options
import editdistance
from openai import OpenAI
from pydantic import BaseModel
from typing import List, Optional
from agentic_pipeline.Agentic_RAG_Utils import get_base_feature

class AppliedOperator(BaseModel):
    operator: str
    applied_to: List[str]
    output: str
    agg_metric: Optional[str] = None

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

class ToTReasoner:
    def __init__(self, client, feature_taxonomy, feature_glossary, operator_transitions, operator_definitions):
        self.client = client
        self.feature_taxonomy = feature_taxonomy
        self.feature_glossary = feature_glossary
        self.operator_transitions = operator_transitions
        self.operator_definitions = operator_definitions
        self.tree_of_thoughts = []
        self.sufficient_terminal = None
        self.oai_client = OpenAI()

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

    def generate_pruning_prompt(self, query, feature_set):
        feature_records = []
        feature_desc_records = []
        sys_prompt = (
            """You are a binary feature selection expert for a data retrieval pipeline.

            <task>
            Score each feature as RELEVANT (1) or IRRELEVANT (0) based on whether it directly measures a concept in the query.
            </task>
            
            <rules>
            - Match on semantics not keywords: 'peak demand' matches electricity usage features, not capacity features
            - 'existing', 'actual', 'historical' → exclude pred_ prefixed features
            - 'forecasted', 'predicted', 'projected' → exclude non-pred_ features
            - 'per capita', 'per person' → include total_pop
            - 'ratio', 'relative to', 'as a percentage of' → include BOTH numerator and denominator features
            - date, month, hour_of_max → always 0 unless query explicitly asks about time patterns
            - total_pop → 0 unless query asks for per-capita values
            - document retrieval features → 1 only if query requires policy text, definitions, or qualitative context unavailable in structured data
            - When multiple features measure the same concept, select the one whose name most closely matches the query terminology
            - If genuinely ambiguous between two features, output 1 for both
            </rules>
            
            <output_format>
            Return a single JSON object only. Keys must exactly match the provided feature names. Values must be 0 or 1. No additional text, no markdown, no explanation.
            </output_format>"""
        )
        user_prompt = (
                f"<query>{query}</query>\n\n"
                "<features>\n"
                + "\n".join([f"  <feature name='{f}'>{self.feature_glossary[f]}</feature>" for f in feature_set])
                + "\n</features>"
        )

        # def generate_schema(feature_set):
        #     schema = {
        #         "type": "object",
        #         "properties": {
        #             feature: {"type": "integer", "enum": [0, 1]}
        #             for feature in feature_set
        #         },
        #         "required": list(feature_set),
        #         "additionalProperties": False
        #     }
        #     return schema

        # for ft in feature_set:
        #     feature_records.append(f"- {ft}")
        #     if ft in self.feature_glossary:
        #         feature_desc_records.append(f"- {ft}: {self.feature_glossary[ft]}")
        return (sys_prompt,user_prompt)

    def generate_scores_level_1(self, sys_prompt, user_prompt, schema):
        #model_id = "us.anthropic.claude-sonnet-4-6"
        response = self.oai_client.responses.parse(
            model="gpt-5.2",
            input=[
                {"role": "system", "content":sys_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            text_format=schema
        )
        return response.output_parsed.model_dump()
        # response = self.client.generate(
        #     model="qwen3:4b",
        #     prompt=prompt,
        #     options=Options(temperature=0.05, top_p=0.95, num_predict=2048),
        #     think=True,
        #     format=schema
        # )
        # return response.thinking.strip()

    def prune_tree_on_relevance(self, json_feature_relevance, root):
        relevant_feature_set = set()
        for feature, relevance in json_feature_relevance.items():
            if relevance == 1:
                relevant_feature_set.add(feature)

        pruned_children = []
        for child in root.children:
            if child.feature in relevant_feature_set:
                pruned_children.append(child)
        root.children = pruned_children
        print("Pruned level 1 children:")
        for child in root.children:
            print("-", child.hypothesis)

    def generate_feature_eval_prompt(self, root, node):
        feature_desc_records = []
        valid_agg_metrics = {"max", "min", "median","mean", "sum","count"}
        prompt =  ( "[INST]"
                    "You are evaluating whether a feature needs additional operators to answer a query.\n\n"
                    "Query: {query}\n"
                    "Current feature: {current_feature} — {current_feature_description}\n"
                    "Operators already applied: {applied_operators}\n"
                    "Visited feature groups: {visited_feature_groups}\n\n"
                    "Available operators:\n"
                    "- time_window_filter: restrict to contiguous date range\n"
                    "- extreme_event_subset: filter to extreme events (95th percentile)\n"
                    "- aggregation: summarize values:"
                    " The following are the ONLY valid aggregation metrics: {valid_agg_metrics}\n"
                    "- normalization: ratio between two features (demand/capacity, per capita)\n"
                    "- document_lookup: retrieve document chunks\n"
                    "- concept_retrieval: extract concept from retrieved chunks\n\n"
                    "Available feature groups: Load metrics, Weather features, Population and demographic, "
                    "Infrastructure features, Socioeconomic features\n\n"
                    "Rules:\n"
                    "- Only suggest missing_feature_groups if strictly required to answer the query.\n"
                    "- Do NOT suggest groups already in visited feature groups.\n"
                    "- List only operators not yet applied that are needed to answer the query.\n\n"
                    " NEVER suggest pred_ prefixed features unless the query specifies predicted/forecasted values."
                    "Return JSON only: {{\"sufficient\": bool, \"missing_feature_groups\": [], \"missing_operators\": []}}\n"
                    "[/INST]")
        prompt = ChatPromptTemplate.from_template(prompt)
        for ft in node.record["features"]:
            if ft in self.feature_glossary:
                feature_desc_records.append(f"- {ft}: {self.feature_glossary[ft]}")
            else:
                feature_desc_records.append(f"- {ft}: derived feature")
        filled_prompt = prompt.format(
            query=root.hypothesis,
            current_feature=node.feature,
            derived_features="\n".join(f"- {f}" for f in node.record["derived_features"]) or "none",
            current_feature_description=self.feature_glossary.get(node.feature, ""),
            features="\n".join(f"- {f}" for f in node.record["features"]),
            feature_description="\n".join(feature_desc_records),
            visited_feature_groups=", ".join(node.record["feature_groups"]) or "none",
            applied_operators=", ".join(
                f"{op['operator']}({', '.join(op['applied_to'])}) -> {op['output']}"
                for op in node.record.get("applied_operators", [])
            ) or "none",
            valid_agg_metrics=valid_agg_metrics
        )

        # def generate_schema():
        #     schema = {
        #         "type": "object",
        #         "properties": {
        #             "sufficient": {"type": "boolean"},
        #             "missing_feature_groups": {
        #                 "type": "array",
        #                 "items": {"type": "string"}
        #             },
        #             "missing_operators": {
        #                 "type": "array",
        #                 "items": {"type": "string"}
        #             }
        #         },
        #         "required": ["sufficient", "missing_feature_groups", "missing_operators"]
        #     }
        #     return schema
        return filled_prompt

    def generate_operator_eval_prompt(self, root, node):
        feature_desc_records = []
        valid_next_operators = self.operator_transitions.get(node.feature, set())

        system = (
            "[INST]Apply the operator to the most relevant feature(s).\n"
            "Rules:\n"
            "- Prefer derived features over raw features\n"
            " Unless query specifies forecasted/predicted daily load/electricity usage, use the daily load feature.\n"
            "- Copy feature names EXACTLY\n"
            "ALWAYS put the NEW derived feature name in 'output_features', not the input feature.\n"
            "   Name the output as <operator>_<primary_feature_name> where primary_feature_name "
            "   is ONLY the original base feature name, not the full derived feature chain.\n"
            "   Example: aggregation applied to time_window_filter_electricity_usage\n"
            "            -> output_features: ['aggregation_electricity_usage']\n"
            "   WRONG: output_features: ['time_window_filter_electricity_usage']  <- this is the input, not output\n"
            "- A single feature is NEVER sufficient on its own.\n"
            "- missing_feature_groups: ONLY for normalization/ratio queries, otherwise return []\n\n"

            "Metric selection — REQUIRED fields in applied_operators:\n"
            "agg_metric (aggregation only):\n"
            "- 'max' if query contains: peak, highest, worst-case, exceeded, maximum\n"
            "- 'sum' if query contains: total, cumulative, combined\n"
            "- 'count' if query contains: how many, number of, count\n"
            "- 'mean' if query contains: average, typical, mean\n"
            "- 'min' if query contains: lowest, minimum\n"
            "- You MUST set agg_metric when operator is aggregation. Never return null for aggregation.\n\n"
            
            "Sufficiency rules — read carefully:\n"
            "- time_window_filter: sufficient=false UNLESS query contains 'show', 'list', 'retrieve'\n"
            "- extreme_event_subset: sufficient=false UNLESS query contains 'show', 'list', 'which days'\n"
            "- normalization: sufficient=True if query contains 'relative to', 'as a percentage of', "
            "'ratio', 'per unit', 'divided by', or compares one metric against another as a denominator.\n"
            "- aggregation: sufficient=True ONLY if the query asks for a standalone numeric summary "
            " with no comparison to another metric.\n"
            "IMPORTANT: 'What was the peak', 'How many', 'What was the existing' queries "
            "require aggregation. time_window_filter alone is NEVER sufficient for these.\n"
            "Return JSON only: {{\"output_features\": [...], \"applied_operators\": [...], \"sufficient\": bool}}\n"
            "[/INST]"
        )

        context = (
            "Query: {query}\n"
            "Operator: {operator} — {operator_definition}\n"
            "Input features: {features}\n"
            "Derived features: {derived_features}\n"
            "Already applied: {applied_operators}\n"
            "[/INST]"
        )
        prompt = context + system
        prompt = ChatPromptTemplate.from_template(prompt)
        for ft in node.record["features"]:
            if ft in self.feature_glossary:
                feature_desc_records.append(f"- {ft}: {self.feature_glossary[ft]}")
            else:
                feature_desc_records.append(f"- {ft}: derived feature")
        filled_prompt = prompt.format(
            query=root.hypothesis,
            features="\n".join(f"- {f}" for f in node.record["features"]),
            feature_description="\n".join(feature_desc_records),
            derived_features="\n".join(f"- {f}" for f in node.record["derived_features"]) or "none",
            operator=node.feature,
            operator_definition=self.operator_definitions.get(node.feature, "No definition available"),
            applied_operators=", ".join(
                f"{op['operator']}({', '.join(op['applied_to'])}) -> {op['output']}"
                for op in node.record.get("applied_operators", [])
            ) or "none",
            valid_next_operators=", ".join(valid_next_operators) if valid_next_operators else "none"
        )
        # def generate_schema():
        #     schema = {
        #         "type": "object",
        #         "properties": {
        #             "output_features": {
        #               "type": "array",
        #               "items": {"type": "string"}
        #             },
        #             "sufficient": {"type": "boolean"},
        #             "applied_operators": {
        #               "type": "array",
        #               "items": {
        #                 "type": "object",
        #                 "properties": {
        #                   "operator": {"type": "string"},
        #                   "applied_to": {
        #                       "type": "array",
        #                       "items": {"type": "string"}
        #                   },
        #                   "output": {"type": "string"}
        #                 },
        #                 "required": ["operator", "applied_to", "output"]
        #               }
        #             }
        #           },
        #         "required": ["output_features", "sufficient", "applied_operators"]
        #     }
        #     return schema
        return filled_prompt

    def get_parent_operator(self,node):
        current = node.parent
        while current:
            if current.node_type == "operator":
                return current.feature
            current = current.parent
        return None

    def copy_record(self,record):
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

    def canonical_derived_name(self, operator: str, feature: str) -> str:
        base = get_base_feature(feature)
        return f"{operator}_{base}"

    def traverse_expand_tree(self):
        root = self.tree_of_thoughts[0]
        root.depth = 0
        max_depth = 5
        nodes_queue = deque([root])
        sufficient_terminals = []
        print(f"traverse start - root children: {[c.feature for c in root.children]}")
        print(f"traverse start - root hypothesis: {root.hypothesis}")
        while nodes_queue:

            node = nodes_queue.popleft()
            if node.terminal:
                continue

            if node.node_type == "feature":
                print(f"evaluating feature node: {node.feature}, record: {node.record}")
                node.record["features"].add(node.feature)
                node.record["feature_groups"].add(node.feature_grp)
                parent_op = self.get_parent_operator(node)
                feature_prompt = self.generate_feature_eval_prompt(root, node)
                assessed_evidence = self.generate_score(feature_prompt, FeatureEvalOutput)
                print(f"RAW feature eval {node.feature}: {assessed_evidence}")

                if assessed_evidence.get("sufficient"):
                    assessed_evidence["sufficient"] = False
                    if not assessed_evidence["missing_operators"]:
                        assessed_evidence["missing_operators"] = ["time_window_filter"]

                    print(f"Overriding sufficient=True for feature node: {node.feature}")

                node.evidence = assessed_evidence

                # Add missing feature groups and operators to node's children
                existing_children = {c.feature for c in node.children}

                if assessed_evidence["missing_feature_groups"]:
                    for missing_feature_group in assessed_evidence["missing_feature_groups"]:
                        if missing_feature_group not in self.feature_taxonomy:
                            continue
                        for features in self.feature_taxonomy[missing_feature_group].values():
                            for feature in features:
                                if feature in node.record["features"]:
                                    continue
                                if feature in existing_children:
                                    continue
                                node.add_child(Treenode(feature=feature, feature_grp=missing_feature_group,
                                                         node_type="feature", parent=node))
                                existing_children.add(feature)

                if assessed_evidence["missing_operators"]:
                    for missing_operator in assessed_evidence["missing_operators"]:
                        if missing_operator not in node.record["operators"]:
                            valid_operators = self.operator_transitions.get(parent_op, set())
                            #print(f"parent_op: {parent_op}, valid_operators: {valid_operators}, missing: {missing_operator}")
                            if missing_operator in valid_operators:
                                if missing_operator == "normalization":
                                    all_features = set()
                                    for visited_node in self.get_all_visited_nodes():
                                        all_features.update(visited_node.record["features"])
                                    node.record["features"].update(all_features)
                                    node.add_child(Treenode(feature="normalization", node_type="operator", parent=node))
                                else:
                                    node.add_child(
                                        Treenode(feature=missing_operator, node_type="operator", parent=node))
                            else:
                                pass
                                #print(f"Skipping {missing_operator} - not valid under parent_op={parent_op}")

            elif node.node_type == "operator":
                print(f"evaluating operator: {node.feature}, depth: {node.depth}, "
                      f"features in record: {node.record['features']}")
                node.record["operators"].add(node.feature)
                operator_prompt = self.generate_operator_eval_prompt(root, node)
                assessed_evidence = self.generate_score(operator_prompt,OperatorEvalOutput)
                #print(f"RAW {node.feature} response: {assessed_evidence}")

                node.evidence = assessed_evidence
                print(f"RAW operator eval {node.feature}: {assessed_evidence}")


                # normalize and track derived features
                valid_features = node.record["features"] | node.record["derived_features"]
                valid_ops = []
                for op in assessed_evidence["applied_operators"]:
                    op["output"] = op["output"].replace(":", "_").replace(" ", "_").strip()
                    op["applied_to"] = [
                        f.replace(":", "_").replace(" ", "_").strip()
                        for f in op["applied_to"]
                    ]
                    # fuzzy match back to valid features
                    op["applied_to"] = [
                        min(valid_features, key=lambda v: editdistance.eval(f, v))
                        if f not in valid_features else f
                        for f in op["applied_to"]
                    ]
                    # rebuild output canonically
                    if op["applied_to"]:
                        base = get_base_feature(op["applied_to"][0])
                        op["output"] = self.canonical_derived_name(op["operator"], base)
                        valid_ops.append(op)

                assessed_evidence["applied_operators"] = valid_ops

                for i, feat in enumerate(assessed_evidence["output_features"]):
                    assessed_evidence["output_features"][i] = feat.replace(":", "_").replace(" ", "_").strip()

                node.record["applied_operators"].extend(assessed_evidence["applied_operators"])
                #print(f"after extend: {node.record['applied_operators']}")

                for op in assessed_evidence["applied_operators"]:
                    node.record["derived_features"].add(op["output"])

                if node.evidence["sufficient"]:
                    node.terminal = True
                    print(f"marked terminal: {node.feature}")
                    sufficient_terminals.append(node)


                valid_next = self.operator_transitions.get(node.feature, set())
                for next_op in valid_next:
                    if next_op not in node.record["operators"]:
                        node.add_child(
                            Treenode(feature=next_op, node_type="operator", parent=node))

            for child in node.children:
                child.record = self.copy_record(node.record)
                child.depth = node.depth + 1

                if child.depth >= max_depth:
                    child.terminal = True
                    print(f"marked terminal (depth={child.depth}): {child.feature}")

                if not child.terminal:
                    nodes_queue.append(child)

        self.sufficient_terminal = self.select_best_terminal(sufficient_terminals, root.hypothesis)

    def select_best_terminal(self, terminals, hypothesis, max_retries=3):
        if not terminals:
            print(f"No sufficient terminals found for: {hypothesis}")
            return None

        if len(terminals) == 1:
            return terminals[0]

        def get_path_features(node: Treenode) -> list:
            return list(node.record["features"])

        prompt = (
                f"Query: {hypothesis}\n\n"
                "Select the most relevant execution plan. "
                "Prefer features without 'pred_' prefix for queries that don't explicitly ask for predicted/forecasted historical values.\n"
                "Prefer plans whose feature names most closely match the key concepts in the query."
                "If tied, prefer the plan with fewer operators.\n"
                + "\n".join([
                    f"{i}: features={get_path_features(t)}, "
                    f"operators={[op['operator'] for op in t.record['applied_operators']]}"
                    for i, t in enumerate(terminals)
                ])
                + f"\nChoose the index associated with the most relevant execution plan."
                  f" The index must be between from 0 to {len(terminals) - 1}."
                    "\nReturn JSON only: {\"best_index\": <int>}"
        )
        for attempt in range(max_retries):
            response = self.oai_client.responses.parse(
                model="gpt-5.2",
                input=[{"role": "user", "content": prompt}],
                temperature=0.1,
                text_format=BestPlanSelection
            )
            best_index = response.output_parsed.best_index
            if 0 <= best_index < len(terminals):
                return terminals[best_index]
            print(f"Invalid best_index {best_index} on attempt {attempt + 1}, retrying...")

            # all retries failed, fall back to first terminal
        print(f"select_best_terminal failed after {max_retries} retries, defaulting to index 0")
        return terminals[0]

    def generate_score(self, prompt,output_schema):
        response = self.oai_client.responses.parse(
            model="gpt-5.2",
            input=[
                {"role": "system", "content":
                    "Think step by step before answering, then return your conclusion as JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            text_format=output_schema
        )
        return response.output_parsed.model_dump()

