import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY is missing from .env")

#Define the expected AI response
class FeedbackAnalysis(BaseModel):
    sentiment: Literal["positive", "neutral", "negative", "mixed"] = Field(
        description="Overall sentiment expressed in the feedback"
    )

    pain_point: str = Field(
        description="The main customer problem"
    )

    evidence: list[str] = Field(
        description="Short quotes or details directly supported by the feedback"
    )

    recommendations: list[str] = Field(
        description="Practical product improvements"
    )

    success_metric: str = Field(
        description="A measurable metric for evaluating improvement"
    )

llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.2
)

structured_llm=llm.with_structured_output(
    FeedbackAnalysis,
    method="json_schema"
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a product manager at ShopSphere.

        Analyze customer feedback and identify the main problem.

        Rules:
        - Use only the supplied feedback as evidence.
        - Do not invent customer statistics.
        - Label suggestions as recommendations, not established facts.
        - If the sentiment is unclear, choose neutral.
        - Keep recommendations practical and concise.
        """
    ),
    (
        "human",
        "Analyze this customer feedback:\n{feedback}"
    )
])

chain = prompt | structured_llm

feedback = input("Enter customer feedback: ").strip()
if not feedback:
    print("Please enter some feedback and run the program again.")

else:
    try:
        # 8. Run the workflow
        result = chain.invoke({"feedback": feedback})

        # 9. Display the structured result
        print("\n--- Structured Feedback Analysis ---")
        print("Sentiment:", result.sentiment)
        print("Pain point:", result.pain_point)

        print("\nEvidence:")
        for item in result.evidence:
            print("-", item)

        print("\nRecommendations:")
        for item in result.recommendations:
            print("-", item)

        print("\nSuccess metric:", result.success_metric)

        # 10. Display the data as JSON
        print("\n--- JSON Output ---")
        print(result.model_dump_json(indent=2))

    except Exception as error:
        print("\nAnalysis failed.")
        print("Check your API key, model access and quota.")
        print("Error details:", error)
