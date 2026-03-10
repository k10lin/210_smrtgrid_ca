from agentic_pipeline.State import ExpSubgraphState
from agentic_pipeline.State import ParentState
from openai import OpenAI
import boto3
import uuid

class Output_Generation:
    def __init__(self):
        self.oai_client = OpenAI()
        self.claude_rt_bdrck = boto3.client("bedrock-runtime", region_name="us-east-1")
        self.dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
        self.table = self.dynamodb.Table('Final_state_logging')

    def parent_synthesis(self) -> ParentState:
        def node(state: ParentState):
            query = state["input"]["query"]
            print(state["explanatory"]["internal_output"])
            unstructured_context = state["explanatory"]["internal_output"]["subgraph_output"]["unstructured_context"]
            structured_context = state["explanatory"]["internal_output"]["subgraph_output"]["structured_context"]
            routed_subqueries = []
            for routing in state["explanatory"]["internal_routing"]:
                routed_subqueries.append((routing["subquery"], routing["route"]))

            ctextualized_routes= "\n".join([f"{subquery}: {route}" for subquery, route in routed_subqueries])
            final_response = self.generate_final_response(ctextualized_routes,query,unstructured_context, structured_context)
            print("FINAL RESPONSE:", final_response)
            return {
                "output": {
                    "answer": final_response,
                    "citations": state["explanatory"]["provenance"]["citations"]
                }
            }
        return node

    def generate_final_response(self,sub_queries, question,unstructured_context,structured_context):
        system = ("You are an expert in energy and public utilities. Answer based only on the provided context."
                  "Cite data values where available.")
        user = (
            f"Unstructured context:\n{unstructured_context or 'None'}\n\n"
            f"Structured context:\n{structured_context or 'None'}\n\n"
            "If any of the following sub-queries were routed to 'unsupported' you must answer with 'I cannot answer this question':\n"
            f"<subqueries>{sub_queries}</subqueries>"
            "The provided context represents all the information necessary to answer the decomposed sub-questions.\n"
            f"Now put everything together to answer the original question: {question}"
        )
        response = self.claude_rt_bdrck.converse(
            modelId="us.anthropic.claude-sonnet-4-6",
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": 4096, "temperature": 0.4}
        )

        # extract plain text
        answer = response["output"]["message"]["content"][0]["text"]

        return answer

    def log_outputs(self):
        def node(state: ParentState):
            self.table.load()
            self.table.put_item(Item={
                'key': str(uuid.uuid4()),
                'input': state["input"]["query"],
                'unstructured_context': state["explanatory"]["internal_output"]["subgraph_output"]["unstructured_context"],
                'structured_context': state["explanatory"]["internal_output"]["subgraph_output"]["structured_context"],
                'answer': state["output"]["answer"],
                'citations': state["output"]["citations"],
            })
            return {}
        return node