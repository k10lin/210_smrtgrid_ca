from agentic_pipeline.Agentic_RAG_Utils import get_base_feature
from agentic_pipeline.Bedrock_Utils import bedrock_converse
from typing import Optional, Literal
from pydantic import BaseModel, field_validator, Field
import boto3
from agentic_pipeline.State import ExpSubgraphState
from agentic_pipeline.Plotting_Tools import Plotting_Tool
import pandas as pd


class GraphParams(BaseModel):
    query: str
    variables: list[str]
    county: Optional[str] = None
    start_days: Optional[list[int]] = Field(default=None)
    end_days: Optional[list[int]] = Field(default=None)
    start_months: Optional[list[int]] = Field(default=None)
    end_months: Optional[list[int]] = Field(default=None)
    start_years: Optional[list[int]] = Field(default=None)
    end_years: Optional[list[int]] = Field(default=None)
    date_is_exact: bool = False
    date_is_relative: bool = False

    @field_validator('start_years', 'end_years', 'start_days',
                     'end_days', 'start_months', 'end_months', mode='before')
    def cast_to_int_list(cls, v):
        if v is None:
            return None
        return [int(i) for i in v] if isinstance(v, list) else [int(v)]


class VariableType(BaseModel):
    variable: str
    type: Literal["continuous", "categorical", "temporal", "binary"]


class GraphParamTypes(BaseModel):
    variable_types: list[VariableType]


class ChartType(BaseModel):
    chart_type: str = Field(description="e.g. line, bar, scatter, heatmap")
    x_axis: str = Field(description="Variable on x axis")
    y_axis: str = Field(description="Variable on y axis")
    groupby: Optional[str] = Field(
        default=None, description="Variable to group or color by")
    title: Optional[str] = Field(
        default=None, description="Suggested chart title")


class GraphBuilderAgent:
    def __init__(self):
        self.claude_rt_bdrck = boto3.client(
            "bedrock-runtime", region_name="us-east-1")
        self.featureset = [
            'total_daily_electricity_usage',
            'area', 'per_capita_personal_income_adjusted', 'total_pop',
            'hdd65', 'cdd65', 'tavg_k', 'tmin_k', 'dpt_morning_k_mean',
            'dpt_afternoon_k_mean', 'spfh_peak_kgkg_mean',
            'cloud_cover_pct_mean', 'wind_low_ms_mean', 'wind_peak_ms_mean',
            'cuml_utility_cap', 'bev', 'date', 'month', 'hour_of_max'
        ]

        self.model_id = "global.anthropic.claude-sonnet-4-6"
        self.plotter = Plotting_Tool()

    def init_graph_workflow(self):
        def node(state: ExpSubgraphState):
            structured_results = state.get("tools", {}).get(
                "tool_results", {}).get("structured_results", [])

            print("In graph builder")
            graph_outputs = []
            subquery_results = state.get("subquery_results", [])
            graph_subqueries = {
                r["subquery"]
                for r in subquery_results
                if r.get("needs_graph", False)
            }

            all_data = {}
            for r in structured_results:
                if r["answer"]:
                    df = pd.DataFrame(r["answer"]) if isinstance(
                        r["answer"], list) else pd.DataFrame([r["answer"]])
                    if not df.empty:
                        all_data[r["subquery"]] = df
            print(f"Subqueries needing graph: {graph_subqueries}")

            for result in structured_results:
                subquery = result["subquery"]
                if subquery not in graph_subqueries:
                    continue

                answer = result["answer"]
                if not answer:
                    continue

                if isinstance(answer, list):
                    df = pd.DataFrame(answer)
                elif isinstance(answer, dict):
                    df = pd.DataFrame([answer])
                else:
                    continue
                if df.empty:
                    continue
                subquery_meta = next(
                    (r for r in subquery_results if r["subquery"] == subquery), {})
                needed_features = list(
                    {
                        get_base_feature(f) for step in subquery_meta.get("subquery_plan", [])
                        for f in step.get("input_features", [])
                    }
                )
                print(f"DEBUG needed_features: {needed_features}")
                already_has = all(f in df.columns for f in needed_features)

                if not already_has:
                    for other_subquery, other_df in all_data.items():
                        if other_subquery == subquery:
                            continue
                        # Merge if the other result has columns we need and county is a join key
                        missing = [
                            f for f in needed_features if f not in df.columns]
                        other_has = [f for f in missing if f in other_df.columns and "county" in other_df.columns]
                        if other_has and "county" in df.columns and "county" in other_df.columns:
                            df = df.merge(
                                other_df[["county"] + other_has], on="county", how="inner")

#                print(f"DEBUG other_subquery: {other_subquery}")
#                print(f"DEBUG missing: {missing}")
#                print(f"DEBUG other_has: {other_has}")
#                print(f"DEBUG other_df columns: {list(other_df.columns)}")
                rename_map = {}
                for col in df.columns:
                    if col.endswith("_x") or col.endswith("_y"):
                        base = col[:-2]
                        if base not in df.columns and base not in rename_map.values():
                            rename_map[col] = base
                if rename_map:
                    df = df.rename(columns=rename_map)
                data_columns = [
                    c for c in df.columns if c not in {"county", "date"}]
                print(f"DEBUG data_columns: {data_columns}")

                if not data_columns:
                    continue

                variable_types = self.identify_variable_types(data_columns)
                print(f"DEBUG variable_types result: {variable_types}")

                chart_spec = self.determine_chart_types(
                    variable_types, subquery)

                if chart_spec is None:
                    continue

                chart_type = chart_spec["chart_type"]
                x = chart_spec.get("x_axis")
                y = chart_spec.get("y_axis")
                groupby = "county" if "county" in df.columns and df["county"].nunique(
                ) > 1 else None
                graph_b64 = ''
                try:
                    if chart_type == "scatter":
                        graph_b64 = self.plotter.plot_scatter(
                            df, x=x, y=y, group_by=groupby)
                    elif chart_type == "line":
                        features = [y] if y else data_columns
                        graph_b64 = self.plotter.plot_time_series(
                            df, features=features, group_by=groupby)
                    elif chart_type == "bar":
                        graph_b64 = self.plotter.plot_extreme_events(
                            df, features=data_columns, group_by=groupby)
                    elif chart_type == "heatmap":
                        graph_b64 = self.plotter.plot_correlation_matrix(
                            df, features=data_columns)
                    elif chart_type == "box":
                        graph_b64 = self.plotter.plot_box(
                            df, features=data_columns, group_by=groupby)

                    # evaluate the graph
                    evaluation = self.evaluate_graph(subquery, chart_spec)
                    graph_outputs.append({
                        "subquery": subquery,
                        "chart_spec": chart_spec,
                        "graph_eval": evaluation,
                        "graph_b64": graph_b64
                    })
                except Exception as e:
                    print(f"Graph generation failed for {subquery}: {e}")
                    continue

            return {
                "tools": {
                    "tool_results": {
                        **state["tools"]["tool_results"]
                    }
                },
                "graphs": {
                    "graph_output": graph_outputs
                }
            }
        return node

    def identify_variable_types(self, variables: list[str]) -> list[dict]:
        prompt = self.generate_variable_types_prompt(variables)
        schema = GraphParamTypes.model_json_schema()
        response = bedrock_converse(self.claude_rt_bdrck,
                                    modelId=self.model_id,
                                    system=[
                                        {"text": "You are a data scientist classifying variables."}],
                                    messages=[
                                        {"role": "user", "content": [{"text": prompt}]}],
                                    inferenceConfig={
                                        "maxTokens": 512, "temperature": 0.0},
                                    toolConfig={
                                        "tools": [{"toolSpec": {
                                            "name": "classify_variable_types",
                                            "description": "Classify variable types",
                                            "inputSchema": {"json": schema}
                                        }}],
                                        "toolChoice": {"tool": {"name": "classify_variable_types"}}
                                    }
                                    )
        result = response["output"]["message"]["content"][0]["toolUse"]["input"]
        return result["variable_types"]

    def generate_variable_types_prompt(self, variables: list[str]):
        variables = "\n".join(variables)
        chart_prompt = (
            f'''
            <system>
            You are a data scientist who is tasked with building a graph of a dataset.
            </system>

            <task>
            Given the following variables, classify each as one of:
            continuous, categorical, temporal, or binary.
            {variables}
            '''
        )
        return chart_prompt

    def generate_chart_prompt(self, type_descriptions, query):
        chart_prompt = (
            "You are a data scientist selecting the most appropriate chart type.\n"
            "Given the query and variable types, select the best visualization."
        )

        task_prompt = (
            f"<query>{query}</query>\n\n"
            f"<variables>\n{type_descriptions}\n</variables>\n\n"
            "<rules>\n"
            "- If the query contains 'correlation', 'relationship', or 'association' → ALWAYS use scatter plot\n"
            "- Two continuous variables with no temporal variable → scatter plot\n"
            "- One temporal + one continuous variable → line chart\n"
            "- One categorical + one continuous variable → box plot\n"
            "- Three or more continuous variables → heatmap\n"
            "- date is always x_axis for line charts\n"
            "- groupby is handled separately, do NOT set it\n"
            "- Generate the chart title appropriate for answering the query with being explicity mentioning the vairables and geopraphy."
            "</rules>\n\n"
            "Select exactly one chart type."

        )
        return chart_prompt, task_prompt

    def determine_chart_types(self, variable_types, query):
        print(f"In chart types, DEBUG variable_types: {variable_types}")
        type_descriptions = "\n".join([
            f"- {v['variable']}: {v['type']}"
            for v in variable_types
        ])
        chart_prompt, task_prompt = self.generate_chart_prompt(
            type_descriptions, query)
        schema = ChartType.model_json_schema()
        response = bedrock_converse(self.claude_rt_bdrck,
                                    modelId=self.model_id,
                                    system=[{"text": chart_prompt}],
                                    messages=[
                                        {"role": "user", "content": [
                                            {"text": task_prompt}]}
                                    ],
                                    inferenceConfig={
                                        "maxTokens": 256, "temperature": 0.0},
                                    toolConfig={
                                        "tools": [
                                            {"toolSpec": {
                                                "name": "plot_scatter_plot",
                                                "description": "Two continuous variables — shows relationship/correlation",
                                                "inputSchema": {"json": schema}
                                            }},
                                            {"toolSpec": {
                                                "name": "plot_line_chart",
                                                "description": "Temporal x-axis — shows trend over time",
                                                "inputSchema": {"json": schema}
                                            }},
                                            {"toolSpec": {
                                                "name": "plot_bar_chart",
                                                "description": "Categorical comparisons — shows differences between groups",
                                                "inputSchema": {"json": schema}
                                            }},
                                            {"toolSpec": {
                                                "name": "plot_heatmap",
                                                "description": "Multiple continuous variables — shows correlation matrix",
                                                "inputSchema": {"json": schema}
                                            }},
                                            {"toolSpec": {
                                                "name": "plot_box",
                                                "description": "Distribution of continuous variable across categories",
                                                "inputSchema": {"json": schema}
                                            }}
                                        ],
                                        "toolChoice": {"any": {}}
                                    })
        content = response["output"]["message"]["content"][0]
        if "toolUse" not in content:
            return None

        chart_type_map = {
            "plot_scatter_plot": "scatter",
            "plot_line_chart": "line",
            "plot_bar_chart": "bar",
            "plot_heatmap": "heatmap",
            "plot_box": "box"
        }

        tool_name = content["toolUse"]["name"]
        spec = content["toolUse"]["input"]
        spec["chart_type"] = chart_type_map.get(tool_name, tool_name)

        return spec

    def evaluate_graph(self, query, graph_spec: ChartType):

        evaluation_system_prompt = (
            '''
            <system>
            You are evaluating a data visualization graph built to answer a query.
            You will be given the original query, the variables selected, chart type chosen,
            and the axes/groupings used.
            </system>
            '''
        )
        evaluation_user_prompt = (
            f'''
            <task>
            Assess whether:
            1. The correct variables were selected to answer the query
            2. The chart type is appropriate for the data and question
            3. The axes and groupings make the answer interpretable
            
            If the chart type is appropriate, and the axes and groupings make the 
            answer interpretable, write a short paragraph 20-30 words describing the graph interpretation. Similarly if
            the chart is inappropriate write a short paragraph 20-30 words explaining why there's a limitation to put out the correct graph.
            </task>
            
            <input>
            Query: {query}

            Graph specification:
            - Chart type: {graph_spec["chart_type"]}
            - X axis: {graph_spec["x_axis"]}
            - Y axis: {graph_spec["y_axis"]}
            - Grouping/filters: {graph_spec.get('groupby')}
            </input>
            '''
        )

        response = bedrock_converse(self.claude_rt_bdrck,
                                    modelId=self.model_id,
                                    system=[
                                        {"text": evaluation_system_prompt}],
                                    messages=[
                                        {"role": "user", "content": [
                                            {"text": evaluation_user_prompt}]}
                                    ],
                                    inferenceConfig={
                                        "maxTokens": 512, "temperature": 0.1}
                                    )
        result = None
        for block in response["output"]["message"]["content"]:
            if "text" in block:
                result = block["text"]
                break
        return result
