from agentic_pipeline.State import ExpSubgraphState
from agentic_pipeline.State import ParentState
from openai import OpenAI

class Output_Generation:
    def __init__(self):
        self.oai_client = OpenAI()

    def parent_synthesis(self) -> ParentState:
        def node(state: ParentState):
            #unstructured_context = self.collate_unstructured_information()
            #structured_context = self.collate_structured_information()
            unstructured_context = None
            structured_context = None
            final_prompt = self.generate_final_response_prompt(unstructured_context, structured_context)
            final_response = self.generate_final_response(final_prompt,unstructured_context, structured_context)
            return {
                "output": {"answer": final_response}
            }
        return node
    def generate_final_response_prompt(self,ustr_ctxt,strct_ctxt):
        return (
            "You are an expert in the field of energy and public utilities. "
            "Given the following unstructured context: {unstructured_context} and the following structured context: {structured_context}, "
            "generate a final response that is concise, accurate, and informative to answer the following question: {question}"
        )
    def generate_final_response(self,final_prompt,unstructured_context,structured_context):
        response = self.oai_client.responses.create(
            model="gpt-5.2",
            input=[
                {"role": "system", "content": final_prompt},
                {"role": "user", "content": (unstructured_context + structured_context)}
            ]
        )
        answer = response.output_text
        return answer
