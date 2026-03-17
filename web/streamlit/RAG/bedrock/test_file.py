from bedrock_judge import BedrockJudge

judge = BedrockJudge()

response = judge.ask("Say hello in one sentence.")
print(response)