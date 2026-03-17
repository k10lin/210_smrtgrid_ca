import boto3

class BedrockJudge:
    def __init__(
        self,
        model_id: str = "us.anthropic.claude-sonnet-4-6",
        region_name: str = "us-east-1",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ):
        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = boto3.client("bedrock-runtime", region_name=region_name)

    def ask(self, prompt: str) -> str:
        response = self.client.converse(
            modelId=self.model_id,
            messages=[
                {
                    "role": "user",
                    "content": [{"text": prompt}]
                }
            ],
            inferenceConfig={
                "maxTokens": self.max_tokens,
                "temperature": self.temperature
            }
        )

        return response["output"]["message"]["content"][0]["text"].strip()