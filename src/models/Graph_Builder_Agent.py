from agentic_pipeline.Bedrock_Utils import bedrock_converse, bedrock_invoke
from typing import Optional, Literal
from urllib import response
from pydantic import BaseModel, field_validator, Field
#from Explanatory_Agent import QueryParams
import boto3
from agentic_pipeline.DynamoDB_Tools import DynamoDB_Retrieval_Tool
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
    groupby: Optional[str] = Field(default=None, description="Variable to group or color by")
    title: Optional[str] = Field(default=None, description="Suggested chart title")

class GraphBuilderAgent:
    def __init__(self):
        self.claude_rt_bdrck = boto3.client("bedrock-runtime", region_name="us-east-1")
        self.featureset = [
            'total_daily_electricity_usage', 'pred_total_daily_electricity_usage',
            'per_capita_personal_income_adjusted', 'total_pop', 'area',
            'hdd65_pop','cdd65_pop','tavg_k','tmin_k_pop','dpt_morning_k_pop',
            'dpt_afternoon_k_pop', 'dpt_afternoon_k_mean', 'spfh_peak_kgkg_pop',
            'cloud_cover_pct_pop', 'wind_low_ms_pop', 'wind_peak_ms_mean',
            'cuml_utility_cap', 'BEV', 'date', 'month', 'hour_of_max'
        ]

        self.model_id = "global.anthropic.claude-sonnet-4-6"
        self.plotter = Plotting_Tool()
    def init_graph_workflow(self):
        def node(state:ExpSubgraphState):
            structured_results = state["tools"]["tool_results"].get("structured_results", [])
            subquery_results = state.get("subquery_results", [])
            print("In graph builder")
            graph_outputs = []
            graph_subqueries = {
                r["subquery"]
                for r in subquery_results
                if r.get("needs_graph", False)
            }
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

                data_columns = [c for c in df.columns if c not in {"county", "date"}]
                print(f"DEBUG data_columns: {data_columns}")

                if not data_columns:
                    continue
                variable_types = self.identify_variable_types(data_columns)
                print(f"DEBUG variable_types result: {variable_types}")

                chart_spec = self.determine_chart_types(variable_types, subquery)

                if chart_spec is None:
                    continue

                chart_type = chart_spec["chart_type"]
                x = chart_spec.get("x_axis")
                y = chart_spec.get("y_axis")
                groupby = "county" if df["county"].nunique() > 1 else None

                try:
                    if chart_type == "scatter":
                        self.plotter.plot_scatter(df, x=x, y=y, group_by=groupby)
                    elif chart_type == "line":
                        features = [y] if y else data_columns
                        self.plotter.plot_time_series(df, features=features, group_by=groupby)
                    elif chart_type == "bar":
                        self.plotter.plot_extreme_events(df, features=data_columns, group_by=groupby)
                    elif chart_type == "heatmap":
                        self.plotter.plot_correlation_matrix(df, features=data_columns)
                    elif chart_type == "box":
                        self.plotter.plot_box(df, features=data_columns, group_by=groupby)

                    # evaluate the graph
                    evaluation = self.evaluate_graph(subquery, chart_spec)
                    graph_outputs.append({
                        "subquery": subquery,
                        "chart_spec": chart_spec,
                        "evaluation": evaluation
                    })
                except Exception as e:
                    print(f"Graph generation failed for {subquery}: {e}")
                    continue

            return {
                "tools": {
                    "tool_results": {
                        **state["tools"]["tool_results"],
                            "graph_output": graph_outputs
                    }
                }
            }
        return node

    # def generate_variables_prompt(self, query: str):
    #     reference_date = "2024-01-01"
    #     variables = "\n".join(self.featureset)
    #     system_prompt = (
    #         f'''
    #         You are a data scientist who is tasked with building a graph of a dataset.
    #         '''
    #     )
    #     user_prompt = (
    #         f'''
    #         <task>
    #         Given a question:
    #         1. Extract the variables that are being modeled in the question.
    #         2. Extract the county name, all start and end dates.
    #             - Treat all year ranges as inclusive on both ends.
    #             - If no date mentioned set year fields to null.
    #             - If a year range is given (e.g. '2018 to 2023'), set start_year=2018, end_year=2023, date_is_exact=true
    #             - If only one year is given, set both start_year and end_year to that year
    #             - If relative ('last year', 'recent'), set date_is_relative=true, start_year and end_year null
    #             - Treat all ranges as inclusive on both ends
    #             - If no date is mentioned, set all date fields to null
    #             - Reference date for relative terms: {reference_date}
    #         3. You must return 'Unsupported' if the question asks for the relationship between two variables that are
    #             not present in {variables}.
    #         </task>
    #         <input>
    #         {query}
    #         </input>
    #         '''
    #     )
    #     return system_prompt, user_prompt

    # def identify_variables(self, query):
    #     system_prompt, user_prompt = self.generate_variables_prompt(query)
    #     response = bedrock_converse(self.claude_rt_bdrck,
    #         modelId=self.model_id,
    #         system=[{"text": system_prompt}],
    #         messages=[
    #             {"role": "user", "content": [{"text": user_prompt}]}
    #         ],
    #         inferenceConfig={"maxTokens": 2048, "temperature": 0.1},
    #         toolConfig = {
    #             "tools": [{
    #                 "toolSpec": {
    #                     "name": "extract_variables",
    #                     "description": "Extract the variables that are being modeled in the question",
    #                     "inputSchema": {"json": GraphParams.model_json_schema()},
    #                 }
    #             }],
    #             "toolChoice": {"type": "extract_variables"}
    #         }
    #     )
    #     return response
    def identify_variable_types(self, variables: list[str]) -> list[dict]:
        prompt = self.generate_variable_types_prompt(variables)
        schema = GraphParamTypes.model_json_schema()
        response = bedrock_converse(self.claude_rt_bdrck,
            modelId=self.model_id,
            system=[{"text": "You are a data scientist classifying variables."}],
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 512, "temperature": 0.0},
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

    def generate_chart_prompt(self,type_descriptions, query):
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
        chart_prompt, task_prompt  = self.generate_chart_prompt(type_descriptions, query)
        schema = ChartType.model_json_schema()
        response = bedrock_converse(self.claude_rt_bdrck,
            modelId=self.model_id,
            system=[{"text": chart_prompt}],
            messages=[
                {"role": "user", "content": [{"text": task_prompt}]}
            ],
            inferenceConfig={"maxTokens": 256, "temperature": 0.0},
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
                "toolChoice": {"any":{}}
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
            system=[{"text": evaluation_system_prompt}],
            messages=[
                {"role": "user", "content": [{"text": evaluation_user_prompt}]}
            ],
            inferenceConfig={"maxTokens": 512, "temperature": 0.1}
        )
        result = None
        for block in response["output"]["message"]["content"]:
            if "text" in block:
                result = block["text"]
                break
        return result

