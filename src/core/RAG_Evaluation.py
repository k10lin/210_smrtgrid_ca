import json
import os
import asyncio

from dotenv import load_dotenv
from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

load_dotenv()

INPUT_FILE = "rag_eval_dataset.json"


class RAG_Evaluation:
    def __init__(self):
        # OpenAI client for Ragas judge model
        self.openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        # Ragas LLM judge
        self.ragas_llm = llm_factory(
            "gpt-4o-mini",
            client=self.openai_client,
            provider="openai",
            temperature=0,
        )

        # Initialize metric once
        self.faithfulness_metric = Faithfulness(llm=self.ragas_llm)

    def load_data(self):
        with open(INPUT_FILE, "r") as f:
            return json.load(f)

    def flatten_context_list(self, row):
        if "retrieved_contexts" in row and row["retrieved_contexts"]:
            return [str(x) for x in row["retrieved_contexts"]]

        if "chunks" in row and row["chunks"]:
            if isinstance(row["chunks"][0], dict):
                return [chunk.get("text", "") for chunk in row["chunks"]]
            return [str(x) for x in row["chunks"]]

        return []

    async def compute_faithfulness(self, row):
        result = await self.faithfulness_metric.ascore(
            user_input=row["question"],
            response=row["model_answer"],
            retrieved_contexts=self.flatten_context_list(row),
        )

        return getattr(result, "value", result)

    def main(self):
        records = self.load_data()
        row = records[0]   # just first record for smoke test

        print("Question:", row["question"])
        print("Gold answer:", row["gold_answer"])
        print("Model answer:", row["model_answer"])
        print("Num contexts:", len(self.flatten_context_list(row)))

        score = asyncio.run(self.compute_faithfulness(row))

        print("\nFaithfulness score:")
        print(score)


if __name__ == "__main__":
    evaluator = RAG_Evaluation()
    evaluator.main()