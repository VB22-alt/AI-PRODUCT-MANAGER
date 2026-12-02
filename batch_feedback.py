import os
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

#load API key
load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY is missing from .env")

#structure of each review analysis
class FeedbackAnalysis(BaseModel):
    sentiment: Literal["positive", "neutral", "negative", "mixed"]

    issue_category: Literal[
        "delivery_tracking",
        "checkout_payment",
        "product_discovery",
        "product_quality",
        "customer_support",
        "other"
    ]= Field(
        description = "The main product issue category"
    )

    pain_point: str
    evidence: list[str]
    recommendations: list[str]
    success_metric: str

#gemini model
llm=ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.2
)

structured_llm=llm.with_structured_output(
    FeedbackAnalysis,
    method="json_schema"
)

#Reusable Prompt
prompt=ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a product manager analyzing ShopSphere feedback.

        Classify the main issue into one of these categories:
        delivery_tracking, checkout_payment, product_discovery,
        product_quality, customer_support, other.

        Analyze the sentiment, pain point, evidence,
        recommendations and one measurable success metric.

        Rules:
        - Use only the supplied feedback as evidence.
        - Do not invent statistics.
        - Treat recommendations as suggestions.
        - Choose one main issue category per review.
        """
    ),
    ("human",
    "Analyze this customer feedback:\n{feedback}"
        )
])

chain =prompt | structured_llm

#load and validate CSV
input_path="data/sample_feedback.csv"
df=pd.read_csv(input_path)

required_columns={"feedback_id", "feedback"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        "CSV must contain feedback_id and feedback columns."
    )

df=df.dropna(subset=["feedback"]).copy()
df["feedback"]=df["feedback"].astype(str).str.strip()
df=df[df["feedback"] != ""]

if df.empty:
    raise ValueError("The CSV contains no usable feedback.")

print("Total reviews to analyze: ", len(df))

#Analyzing each review
results=[]

for _,row in df.iterrows():
    feedback_id = row["feedback_id"]
    feedback = row["feedback"]
    print(f"\nAnalyzing review {feedback_id}...")

    try:
        result = chain.invoke({"feedback": feedback})

        results.append({
            "feedback_id": feedback_id,
            "feedback": feedback,
            **result.model_dump()
        })

        print("Sentiment:", result.sentiment)
        print("Category:", result.issue_category)

    except Exception as error:
        print("Review failed:", feedback_id)
        print("Error:", os.error)

        results.append({
            "feedback_id": feedback_id,
            "feedback": feedback,
            "sentiment": "error",
            "issue_category": "other",
            "pain_point": "",
            "evidence": [],
            "recommendations": [],
            "success_metric": ""
        })

results_df=pd.DataFrame(results)
# Lists are converted to readable text for CSV export
for column in ["evidence", "recommendations"]:
    results_df[column] = results_df[column].apply(
        lambda items: " | ".join(items)
        if isinstance(items, list)
        else ""
    )

#Saving the detailed analysis
os.makedirs("outputs", exist_ok=True)

results_df.to_csv(
    "outputs/feedback_analysis.csv",
    index=False
)

print("\n--- Sentiment Summary ---")
print(results_df["sentiment"].value_counts())

#  Summarize issue categories
successful = results_df[
    results_df["sentiment"] != "error"
]

print("\n--- Issue Category Summary ---")
print(successful["issue_category"].value_counts())


#  Display the most common category
if not successful.empty:
    top_category = successful["issue_category"].value_counts()

    print("\nMost common issue category:")
    print(top_category.index[0])
    print("Reviews:", top_category.iloc[0])

print("\nSaved results to outputs/feedback_analysis.csv")