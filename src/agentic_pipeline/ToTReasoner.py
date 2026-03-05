from agentic_pipeline.ToT_Treenode import Treenode
import json
from collections import deque, defaultdict
from copy import deepcopy, copy
from agentic_pipeline.State import ExpSubgraphState, SubqueryBranchState
from langchain_core.prompts import ChatPromptTemplate
from ollama._client import Client
from ollama._types import Options
import editdistance

class ToTReasoner:
    def __init__(self, client, feature_taxonomy, feature_glossary, operator_transitions, operator_definitions):
        self.client = client
        self.feature_taxonomy = feature_taxonomy
        self.feature_glossary = feature_glossary
        self.operator_transitions = operator_transitions
        self.operator_definitions = operator_definitions
        self.tree_of_thoughts = []
        self.sufficient_terminal = None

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
        prompt = (
            "[INST]\n"
            "Your task is feature pruning, not reasoning.\n\n"
            "Determine which features are relevant for answering the query.\n"
            "A feature is RELEVANT if its definition semantically matches any concept, "
            "entity, or measurement mentioned in the query, including synonyms and domain equivalents.\n\n"

            "Rules:\n"
            "- Output 1 if the feature is relevant.\n"
            "- Output 0 if the feature is irrelevant.\n"
            "- date, month, hour_of_max are NEVER relevant on their own. Only include them if "
            "  the query specifically asks about temporal patterns.\n"
            "- total_pop is only relevant for per-capita queries.\n"
            "- Only include features that directly measure what the query asks about.\n"
            "  'peak' matches features measuring maximums or extremes\n"
            "- If the query asks for actual, existing, or historical values, exclude predicted/forecasted features."
            "- If the query asks for forecasted, predicted, or projected values, exclude actual/historical features."
            "- Select document retrieval features ONLY if the answer requires policy text, "
            "  planning assumptions, definitions, or qualitative judgments.\n"
            "- When in doubt, include the feature (output 1).\n\n"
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

    def generate_scores_level_1(self, prompt, schema):
        response = self.client.generate(
            model="qwen3:4b",
            prompt=prompt,
            options=Options(temperature=0.05, top_p=0.95, num_predict=2048),
            think=True,
            format=schema
        )
        return response.thinking.strip()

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
        prompt =  ( "[INST]"
                    "You are evaluating whether a feature needs additional operators to answer a query.\n\n"
                    "Query: {query}\n"
                    "Current feature: {current_feature} — {current_feature_description}\n"
                    "Operators already applied: {applied_operators}\n"
                    "Visited feature groups: {visited_feature_groups}\n\n"
                    "Available operators:\n"
                    "- time_window_filter: restrict to date range\n"
                    "- extreme_event_subset: filter to extreme events (95th/99th percentile, max)\n"
                    "- aggregation: summarize values (sum, mean, count)\n"
                    "- normalization: ratio between two features (demand/capacity, per capita)\n"
                    "- document_lookup: retrieve document chunks\n"
                    "- concept_retrieval: extract concept from retrieved chunks\n\n"
                    "Available feature groups: Load metrics, Weather features, Population and demographic, "
                    "Infrastructure features, Socioeconomic features\n\n"
                    "Rules:\n"
                    "- Only suggest missing_feature_groups if strictly required to answer the query.\n"
                    "- Do NOT suggest groups already in visited feature groups.\n"
                    "- List only operators not yet applied that are needed to answer the query.\n\n"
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
        # prompt = ("[INST]"
        #     "Question: {query}\n\n"
        #     "Visited features:\n{features}\n\n"
        #     "Feature descriptions:\n{feature_description}\n\n"
        #     "Derived features from operators:\n{derived_features}\n\n"
        #     "Current operator: {operator}\n"
        #     "Operator definition: {operator_definition}\n\n"
        #     "Operators already applied: {applied_operators}\n"
        #     "Valid next operators after this one: {valid_next_operators}\n\n"
        #     "Instructions:\n"
        #     "1. Select the most relevant input feature(s) for this operator.\n"
        #     "   ALWAYS prefer derived features over raw features when available.\n"
        #     "   Current derived features: {derived_features}\n"
        #     "   Use derived features as input if they exist, otherwise use raw features.\n"
        #     "   Use the EXACT feature name as listed — do not modify or truncate it.\n"
        #     "2. Apply the current operator to those feature(s).\n"
        #     "   You are simulating the application of this operator conceptually, not on real data."
        #     "   Always populate applied_operators and output_features based on the feature names alone."
        #     "- Normalization REQUIRES exactly two input features from node.record['features']: "
        #     "- a numerator and a denominator.\n"
        #     "  Both must come from visited features or derived features.\n"
        #     "  applied_to should contain exactly two feature names: [numerator, denominator]\n"
        #     "  Select the most relevant numerator and denominator from visited features.\n"
        #     "  a numerator feature and a denominator feature.\n"
        #     "- If fewer than two features are available in visited features, "
        #     "  set sufficient=False and applied_operators=[].\n"
        #     "- Do NOT apply normalization to a single feature.\n"
        #     "  Output as <numerator>_per_<denominator_base> or <numerator>_relative_to_<denominator_base>.\n"
        #     "3. ALWAYS put the NEW derived feature name in 'output_features', not the input feature.\n"
        #     "   Name the output as <operator>_<primary_feature_name> where primary_feature_name "
        #     "   is ONLY the original base feature name, not the full derived feature chain.\n"
        #     "   Example: aggregation applied to time_window_filter_electricity_usage\n"
        #     "            -> output_features: ['aggregation_electricity_usage']\n"
        #     "   WRONG: output_features: ['time_window_filter_electricity_usage']  <- this is the input, not output\n"
        #     "4. Record the application in 'applied_operators' with the operator name, "
        #     "   the feature(s) it was applied to, and the resulting output feature name.\n"
        #     "   CRITICAL: Copy feature names EXACTLY as they appear in 'Visited features' or "
        #     "   'Derived features from operators'. Do NOT truncate, abbreviate, or modify feature names.\n"
        #     "   If the input feature is 'total_daily_electricity_usage', write exactly "
        #     "   'total_daily_electricity_usage' — never 'total_daily_electric:electricity_usage' "
        #     "   or any other variation.\n"
        #     "5. Set 'sufficient' to true ONLY if the output feature directly and completely answers "
        #     "   the question with no further transformation needed.\n"
        #     "   Sufficiency rules by operator:\n"
        #     "- time_window_filter: sufficient ONLY if the query uses explicit retrieval language: "
        #     "  'show me', 'list', 'retrieve', 'give me the records', 'what are the entries'.\n"
        #     "- extreme_event_subset is sufficient ONLY if the query asks to LIST or SHOW extreme events "
        #     "  using language like 'show me', 'list', 'which days'.\n"
        #     "- extreme_event_subset is NOT sufficient if the query asks 'how many', 'what was the number', "
        #     "  'count', 'total' — these require aggregation after filtering.\n"
        #     "- aggregation: sufficient if query asks for a numeric summary (count, sum, mean, max)\n"
        #     "- normalization: sufficient if query asks for a ratio or relative metric\n"
        #     "- concept_retrieval: sufficient if query asks for policy text or qualitative information\n"
        #     "- document_lookup: sufficient if query asks to retrieve a specific document\n"
        #     "Match the operator's output type to what the query is asking for.\n"
        #     "6. Respond strictly in JSON with keys: "
        #     "'output_features', 'applied_operators', 'sufficient'.\n"
        #     "No explanation or text outside the JSON."
        #     "[/INST]"
        # )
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
                    "- A single feature is NEVER sufficient on its own. "
                    "- missing_feature_groups: ONLY for normalization/ratio queries, otherwise return []\n"
                    "Sufficiency rules — read carefully:\n"
                    "- time_window_filter: sufficient=false UNLESS query contains 'show', 'list', 'retrieve'\n"
                    "- extreme_event_subset: sufficient=false UNLESS query contains 'show', 'list', 'which days'\n"
                    "- aggregation: sufficient=true if query asks for count/sum/mean/max\n"
                    "- normalization: sufficient=true if query asks for ratio or relative metric\n"
                    "IMPORTANT: 'What was the peak', 'How many', 'What was the existing' queries "
                    "require aggregation. time_window_filter alone is NEVER sufficient for these.\n"
                    "Return JSON only: {{\"output_features\": [...], \"applied_operators\": [...], \"sufficient\": bool}}\n"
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

    def get_base_feature(self, feature: str) -> str:
        base = feature
        op_prefixes = sorted(
            [op for op in self.operator_transitions if op],
            key=len,
            reverse=True
        )
        changed = True
        while changed:
            changed = False
            for op in op_prefixes:
                prefix = f"{op}_"
                if base.startswith(prefix):
                    base = base[len(prefix):]
                    changed = True
                    break
        return base

    def canonical_derived_name(self, operator: str, feature: str) -> str:
        base = self.get_base_feature(feature)
        return f"{operator}_{base}"

    def traverse_expand_tree(self):
        root = self.tree_of_thoughts[0]
        root.depth = 0
        max_depth = 5
        nodes_queue = deque([root])
        sufficient_terminal = None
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
                feature_prompt, output_schema = self.generate_feature_eval_prompt(root, node)
                assessed_evidence = self.generate_score(feature_prompt, output_schema)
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
                print(
                    f"evaluating operator: {node.feature}, depth: {node.depth}, record: {node.record['applied_operators']}")
                node.record["operators"].add(node.feature)
                operator_prompt, output_schema = self.generate_operator_eval_prompt(root, node)
                assessed_evidence = self.generate_score(operator_prompt, output_schema)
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
                        base = self.get_base_feature(op["applied_to"][0])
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
                    sufficient_terminal = node
                    print(f"marked terminal: {node.feature}")
                    nodes_queue.clear()  # stop BFS
                    break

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

        self.sufficient_terminal = sufficient_terminal
    def generate_score(self,prompt, json_schema):

        response = self.client.generate(
                        model="qwen3:4b",
                        prompt=prompt,
                        options=Options(temperature=0, top_p=0.95, num_predict=4096),
                        format=json_schema
        )
        json_str = response.thinking.strip()
        parsed = json.loads(json_str)
        return parsed