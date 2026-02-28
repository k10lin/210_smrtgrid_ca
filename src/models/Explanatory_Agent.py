import json
from collections import deque
from copy import deepcopy

from agentic_pipeline.State import SubgraphState
from langchain_core.prompts import ChatPromptTemplate
from ollama._client import Client
from ollama._types import Options
import re

class Treenode:
    def __init__(self, feature="",feature_grp="",hypothesis="", node_type="",parent=None):

        self.feature = feature
        self.feature_grp = feature_grp
        self.hypothesis = hypothesis
        self.parent = parent
        self.node_type = node_type
        self.children = []

        #reasoning metadata
        self.evidence = {}
        self.record = {
            "features": set(),
            "derived_features": set(),
            "feature_groups": set(),
            "operators": set(),
            "applied_operators": []
        }
        self.depth = 0
        self.terminal = False

    def add_child(self, child):
        self.children.append(child)

    def __repr__(self):
        return (
        f"Treenode(\n"
        f"  feature={self.feature!r}\n"
        f"  feature_grp={self.feature_grp!r}\n"
        f"  node_type={self.node_type!r}\n"
        f"  depth={self.depth}\n"
        f"  terminal={self.terminal}\n"
        f"  record={{\n"
        f"    features={self.record['features']}\n"
        f"    derived_features={self.record.get('derived_features', set())}\n"
        f"    feature_groups={self.record['feature_groups']}\n"
        f"    operators={self.record['operators']}\n"
        f"    applied_operators={self.record.get('applied_operators', [])}\n"
        f"  }}\n"
        f"  evidence={self.evidence}\n"
        f"  children={[c.feature for c in self.children]}\n"
        f"  parent={self.parent.feature if self.parent and self.parent.feature else None}\n"        
        f")"
    )


class Explanatory_Agent:
    def __init__(self):
        self.taxonomy = None
        self.feature_glossary = None
        self.operator_transitions = None
        self.operator_definitions = None
        self.tree_of_thoughts = []
        self.client = Client()

    def initialize(self) -> SubgraphState:
        def node(state: SubgraphState):
            print("In exp agent")
            self.build_feature_taxonomy()
            self.build_feature_glossary()
            self.build_operator_transitions()
            self.build_operator_glossary()
            return {
                'reasoning': {
                    **state['reasoning'],
                    'thoughts': ['Initialized explanatory agent']
                }
            } | {"control":{
                **state['control'],
                'next_action': 'tot_planning'
                }
            }

        return node

    def build_feature_taxonomy(self):
        self.taxonomy = {
            "Load metrics": {
                "daily_total_load": ["electricity_usage"],
                "peak_load": ["electricity_usage"],
                "load_profile": ["electricity_usage"]
            },
            "Population and demographic": {
                "per_capita_load": ["electricity_usage", "total_pop"]
            },
            "Weather features": {
                "heating_demand": ["hdd65"],
                "cooling_demand": ["cdd65"],
                "avg_temperature": ["tavg_k"],
                "min_temperature": ["tmin_k_pop"],
                "dew_point_effect": [
                    "dpt_morning_k_pop",
                    "dpt_afternoon_k_pop",
                    "dpt_afternoon_k_mean"
                ],
                "wind_effect": ["wind_peak_ms_mean"]
            },
            "Infrastructure features": {
                "utility_capacity": ["cuml_utility_cap"]
            },
            "Socioeconomic features": {
                "median_income": ["est_median_income"]
            },
            "Document retrieval":{
                "policy_documents":["caiso_planning_docs", "cec_policy_docs",
                                    "ev_climate_docs"]

            }
        }
    def build_feature_glossary(self):
        self.feature_glossary = {
            "electricity_usage": "Total electricity consumption for the county-day",
            "total_pop": "Total county population",
            "hdd65": "Unweighted daily Heating Degree Days - degrees below 65°F base",
            "cdd65": "Unweighted daily Cooling Degree Days - Base 65°F",
            "tavg_k": "Simple daily average temperature (unweighted) in Kelvin",
            "tmin_k_pop": "Daily minimum temperature, county population-weighted",
            "dpt_morning_k_pop": "Morning dewpoint temperature, population-weighted",
            "dpt_afternoon_k_pop": "Afternoon dewpoint temperature, population-weighted",
            "dpt_afternoon_k_mean": "Area Mean of afternoon dewpoint temperature",
            "wind_peak_ms_mean": "Daily minimum wind speed, simple spatial area mean",
            "cuml_utility_cap": "Running total utility-scale generation capacity online",
            "est_median_income": "Median household income in the county",

            "caiso_planning_docs": "CAISO planning assumption documents covering capacity shortfall risk and grid reliability",
            "cec_policy_docs": "CEC policy documents covering county growth classifications and utility capacity",
            "ev_climate_docs": "EV adoption and climate change impact documents covering heat events and demand projections"
        }
    def build_operator_transitions(self):
        self.operator_transitions = {
            None: {"time_window_filter", "extreme_event_subset", "normalization","document_lookup","concept_retrieval"},
            "time_window_filter": {"extreme_event_subset", "aggregation"},
            "extreme_event_subset": {"aggregation"},
            "normalization": {"aggregation"},
            "aggregation": set(),

            "document_lookup": {"concept_retrieval"},
            "concept_retrieval": {"aggregation"}
        }
    def build_operator_glossary(self):
        self.operator_definitions = {
            "time_window_filter": "Restrict data to a specific date range",
            "aggregation": "Summarize values (sum, mean) across counties or time. Use extreme_event_subset first if query "
                           "asks for peak, extreme, or worst-case values.",
            "extreme_event_subset": "Filter to extreme events (>= 95th or 99th percentile). Use before aggregation when "
                                    "query asks for peak, worst-case, or extreme conditions.",
            "normalization": "Scale a feature relative to population or capacity",
            "document_lookup": "Retrieve relevant document chunks from S3 Vector for a given query",
            "concept_retrieval": "Extract a specific concept, policy, or qualitative finding from retrieved chunks"
        }
    def plan(self) -> SubgraphState:
        def node(state: SubgraphState):
            print("Building tot tree")
            subquery = state["input"]["output"]["explanatory"][2][0]
            root,feature_set = self.construct_tree(subquery)
            prompt, schema = self.generate_pruning_prompt(subquery,feature_set)
            feature_relevance = self.generate_scores_level_1(prompt, schema)
            json_feature_relevance = json.loads(feature_relevance)
            self.prune_tree_on_relevance(json_feature_relevance, root)

            return state
        return node

    def construct_tree(self, query: str):
        self.tree_of_thoughts = []
        added_features = set()
        root = Treenode(hypothesis=query, parent=None)
        self.tree_of_thoughts.append(root)

        for riu, atomic_riu in self.taxonomy.items():
            for key,values in atomic_riu.items():
                for feature in values:
                    if feature not in added_features:
                        hypothesis = f"{feature} may provide evidence relevant to answering the sub-question"
                        parent = root
                        child = Treenode(feature=feature, feature_grp=riu, hypothesis=hypothesis, node_type="feature",parent=parent)
                        parent.add_child(child)
                        added_features.add(feature)

        print("Root:", root.hypothesis)
        print("Pre-pruning level 1 children:")
        for child in root.children:
            print("-", child.hypothesis)
        return root,added_features

    def generate_pruning_prompt(self, query,feature_set):
        feature_records =[]
        feature_desc_records = []
        prompt = (
                    "[INST]\n"
                    "Your task is feature pruning, not reasoning.\n\n"
                    "Determine which features are relevant for answering the query.\n"
                    "A feature is REQUIRED only if the question cannot be answered correctly without it.\n\n"
                    "Rules:\n"
                    "- Output 1 if the feature is relevant.\n"
                    "- Output 0 if the feature is irrelevant.\n"
                    "- Do NOT infer how features will be used.\n"
                    "- Use only the query text.\n\n"
                    "- Select document retrieval features ONLY if the answer requires policy text, "
                    "  planning assumptions, definitions, or qualitative judgments.\n\n"
                    "You must return a single valid JSON object.\n"
                    "Keys must be exactly the features names listed.\n"
                    "Values must be integers: 0 or 1.\n"
                    "Do not add or remove keys.\n"
                    "Do not output any text outside the JSON.\n\n"
                    "Features:\n{features}\n\n"
                    "Feature definitions:\n{feature_definitions}\n\n"
                    "Query:\n{query}\n"
                    "[/INST]"
                    )
        prompt = ChatPromptTemplate.from_template(prompt)
        def generate_schema(feature_set):
            schema = {
                "type": "object",
                "properties": {
                    feature: {"type": "integer", "enum": [0, 1]}
                    for feature in feature_set
                },
                "required": list(feature_set),
                "additionalProperties": False
            }
            return schema
        for ft in feature_set:
            feature_records.append(f"- {ft}")
            if ft in self.feature_glossary:
                feature_desc_records.append(f"- {ft}: {self.feature_glossary[ft]}")
        return prompt.format(query=query, features="\n".join(feature_records),
                             feature_definitions="\n".join(feature_desc_records)), generate_schema(feature_set)

    def generate_scores_level_1(self,prompt,schema):
        response = self.client.generate(
            model="qwen3:4b",
            prompt=prompt,
            options=Options(temperature=0.05, top_p=0.95, num_predict=512),
            think=True,
            format=schema
        )
        return response.thinking.strip()

    def prune_tree_on_relevance(self,json_feature_relevance, root):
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

    def score(self) -> SubgraphState:
        def node(state: SubgraphState):
            self.traverse_expand_tree()
            return state
        return node

    def generate_feature_eval_prompt(self, root, node):
        feature_desc_records = []
        prompt =  ( "[INST]"
                    "You are an expert in public utilities.\n"
                    "You have been provided with a query and a set of features and operators.\n"
                    "Question: {query}\n"
                    "Current feature being evaluated:\n"
                    "- {current_feature}: {current_feature_description}\n\n"
                    "Visited features:\n{features}\n\n"
                    "Derived features from operators:\n{derived_features}\n\n"
                    "Feature descriptions:\n{feature_description}\n\n"
                    "Already visited feature groups: {visited_feature_groups}\n"
                    "Do NOT suggest feature groups that are already in the visited feature groups list.\n"
                    "Operators already applied: {applied_operators}\n\n"
                    "Allowed feature groups: Load metrics, Weather features, Population and demographic, "
                    "Infrastructure features, Socioeconomic features\n"
                    "You can only use one of the following allowed operators at a time:\n"
                    "- time_window_filter: restrict data to a specific date range\n"
                    "- extreme_event_subset: filter rows to only extreme events (e.g.>= 95% percentile or 99% percentile)\n"
                    "- aggregation: summarize values (sum, mean, max) across counties or time\n"
                    "- normalization: scale a feature relative to population or capacity\n\n"
                    "- document_lookup: retrieve relevant document chunks from S3 Vector for a given query\n"
                    "- concept_retrieval: extract a specific concept, policy, or qualitative finding from retrieved chunks\n"
                    "Instructions:\n"
                    "1. Only consider the allowed feature groups and operators. Do NOT invent any new ones.\n"
                    "2. If the current feature is directly measuring what the question asks about, "
                    "   it is likely sufficient — focus on missing operators rather than missing features.\n"
                    "3. Only suggest missing feature groups if they are strictly necessary to answer "
                    "   the question, not just potentially relevant.\n"
                    "4. Respond strictly in JSON with keys: 'sufficient', 'missing_feature_groups', 'missing_operators'. Do not add extra text or explanation.\n"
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
        )

        def generate_schema():
            schema = {
                "type": "object",
                "properties": {
                    "sufficient": {"type": "boolean"},
                    "missing_feature_groups": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "missing_operators": {
                        "type": "array",
                        "items": {"type": "string"}
                    }
                },
                "required": ["sufficient", "missing_feature_groups", "missing_operators"]
            }
            return schema
        return filled_prompt, generate_schema()

    def generate_operator_eval_prompt(self, root, node):
        feature_desc_records = []
        valid_next_operators = self.operator_transitions.get(node.feature, set())
        prompt = ("[INST]"
            "Question: {query}\n\n"
            "Visited features:\n{features}\n\n"
            "Feature descriptions:\n{feature_description}\n\n"
            "Derived features from operators:\n{derived_features}\n\n"
            "Current operator: {operator}\n"
            "Operator definition: {operator_definition}\n\n"
            "Operators already applied: {applied_operators}\n"
            "Valid next operators after this one: {valid_next_operators}\n\n"
            "Instructions:\n"
            "1. Select the most relevant input feature(s) for this operator.\n"
            "   ALWAYS prefer derived features over raw features when available.\n"
            "   Current derived features: {derived_features}\n"
            "   Use derived features as input if they exist, otherwise use raw features.\n"
            "2. Apply the current operator to those feature(s).\n"
            "   You are simulating the application of this operator conceptually, not on real data."
            "   Always populate applied_operators and output_features based on the feature names alone."
            "3. ALWAYS put the NEW derived feature name in 'output_features', not the input feature.\n"
            "   Name the output as <operator>_<primary_feature_name> where primary_feature_name "
            "   is ONLY the original base feature name, not the full derived feature chain.\n"
            "   Example: aggregation applied to time_window_filter_electricity_usage\n"
            "            -> output_features: ['aggregation_electricity_usage']\n"
            "   WRONG: output_features: ['time_window_filter_electricity_usage']  <- this is the input, not output\n"
            "4. Record the application in 'applied_operators' with the operator name, "
            "   the feature(s) it was applied to, and the resulting output feature name.\n"
            "5. Set 'sufficient' to true ONLY if the output feature directly and completely answers "
            "   the question with no further transformation needed.\n"
            "   Consider: does the current output IS the answer, or is it an intermediate step?\n"
            "   - Filter operators (time_window_filter, extreme_event_subset) are always intermediate.\n"
            "   - normalization is always intermediate.\n"
            "   - An operator is sufficient only when its output is the final answer.\n"
            "6. Respond strictly in JSON with keys: "
            "'output_features', 'applied_operators', 'sufficient'.\n"
            "No explanation or text outside the JSON."
            "[/INST]"
        )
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
        def generate_schema():
            schema = {
                "type": "object",
                "properties": {
                    "output_features": {
                      "type": "array",
                      "items": {"type": "string"}
                    },
                    "sufficient": {"type": "boolean"},
                    "applied_operators": {
                      "type": "array",
                      "items": {
                        "type": "object",
                        "properties": {
                          "operator": {"type": "string"},
                          "applied_to": {
                              "type": "array",
                              "items": {"type": "string"}
                          },
                          "output": {"type": "string"}
                        },
                        "required": ["operator", "applied_to", "output"]
                      }
                    }
                  },
                "required": ["output_features", "sufficient", "applied_operators"]
            }
            return schema
        return filled_prompt, generate_schema()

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
            "applied_operators": record["applied_operators"].copy()
        }

    def traverse_expand_tree(self):
        root = self.tree_of_thoughts[0]
        root.depth = 0
        max_depth = 5
        nodes_queue = deque([root])

        while nodes_queue:

            node = nodes_queue.popleft()
            if node.terminal:
                continue
            print(node)
            for child in node.children:
                child.record = self.copy_record(node.record)
                child.depth = node.depth + 1
                parent_op = self.get_parent_operator(child)

                if child.node_type == "feature":
                    # Track as visited
                    child.record["features"].add(child.feature)
                    child.record["feature_groups"].add(child.feature_grp)
                    feature_prompt,output_schema = self.generate_feature_eval_prompt(root, child)
                    assessed_evidence = self.generate_score(feature_prompt,output_schema)

                    # Add missing feature groups and operators to node's children
                    existing_children = {c.feature for c in child.children}

                    if assessed_evidence["missing_feature_groups"]:
                        for missing_feature_group in assessed_evidence["missing_feature_groups"]:
                            if missing_feature_group not in self.taxonomy:
                                continue
                            for features in self.taxonomy[missing_feature_group].values():
                                for feature in features:
                                    if feature in child.record["features"]:
                                        continue
                                    if feature in existing_children:
                                        continue
                                    child.add_child(Treenode(feature=feature, feature_grp=missing_feature_group,
                                                             node_type="feature", parent=child))
                                    existing_children.add(feature)
                    if assessed_evidence["missing_operators"]:
                        for missing_operator in assessed_evidence["missing_operators"]:
                            if missing_operator not in child.record["operators"]:
                                valid_operators = self.operator_transitions.get(parent_op, set())
                                print(f"parent_op: {parent_op}, valid_operators: {valid_operators}, missing: {missing_operator}")

                                if missing_operator in valid_operators:
                                    child.add_child(
                                        Treenode(feature=missing_operator, node_type="operator", parent=child))
                                else:
                                    print(f"Skipping {missing_operator} - not valid under parent_op={parent_op}")
                else: # Child is an operator node

                    child.record["operators"].add(child.feature)
                    operator_prompt, output_schema = self.generate_operator_eval_prompt(root, child)
                    assessed_evidence = self.generate_score(operator_prompt, output_schema)

                    # normalize and track derived features
                    valid_features = child.record["features"] | child.record["derived_features"]
                    valid_ops = []
                    for op in assessed_evidence["applied_operators"]:
                        op["output"] = op["output"].replace(":", "_").replace(" ", "_").strip()
                        op["applied_to"] = [f for f in op["applied_to"] if f in valid_features]
                        if op["applied_to"]:
                            valid_ops.append(op)
                    assessed_evidence["applied_operators"] = valid_ops

                    for i, feat in enumerate(assessed_evidence["output_features"]):
                        assessed_evidence["output_features"][i] = feat.replace(":", "_").replace(" ", "_").strip()

                    child.record["applied_operators"].extend(assessed_evidence["applied_operators"])
                    for op in assessed_evidence["applied_operators"]:
                        child.record["derived_features"].add(op["output"])

                    if not assessed_evidence["sufficient"]:
                        valid_next = self.operator_transitions.get(child.feature, set())
                        for next_op in valid_next:
                            if next_op not in child.record["operators"]:
                                child.add_child(
                                    Treenode(feature=next_op, node_type="operator", parent=child))
                print(child.feature, assessed_evidence)
                child.evidence = assessed_evidence

                print(f"child: {child.feature}, sufficient: {child.evidence.get('sufficient')}, depth: {child.depth}")
                if child.evidence["sufficient"]:
                    child.terminal = True
                    print(f"marked terminal: {child.feature}")
                    nodes_queue.clear()  # stop BFS
                    break

                if child.depth >= max_depth:
                    child.terminal = True
                    print(f"marked terminal: {child.feature}")

                if not child.terminal:
                    nodes_queue.append(child)

    def generate_score(self,prompt, json_schema):

        response = self.client.generate(
                        model="qwen3:4b",
                        prompt=prompt,
                        options=Options(temperature=0.05, top_p=0.95, num_predict=512),
                        think=True,
                        format=json_schema
        )
        json_str = response.thinking.strip()
        parsed = json.loads(json_str)
        return parsed

    def select(self) -> str:
        def node(state: SubgraphState):
            # scores = state["reasoning"]["scores"]
            # best_idx = scores.index(max(scores))
            # selected = state["reasoning"]["candidate"][best_idx]
            # state["reasoning"]["selected"] = selected
            return state
        return node

    def route_after_selection(self) -> str:
        def router(state: SubgraphState):
            # selected = state["reasoning"]["selected"]
            # if selected["approach"] == "use dynamodb":
            #     return "DynamoDB_retrieval"
            return "S3_retrieval"

        return router

    def exp_internal_synthesize(self):
        def node(state: SubgraphState):
            return state
        return node
