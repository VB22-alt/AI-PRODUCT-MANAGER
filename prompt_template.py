import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError(
        "GOOGLE_API_KEY is missing. Check your .env file."
    )

#Gemini model
llm=ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.2
)

#Reusable Chat prompt Template
prompt=ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an experienced product manager at {product_name}.

        Analyze customer feedback carefully.

        Provide these sections:
        1. Main customer problem
        2. Customer impact
        3. Likely root cause
        4. Three possible product improvements
        5. One measurable success metric

        Rules:
        - Separate facts from assumptions.
        - Do not invent customer statistics.
        - Keep the answer clear and practical.
        """
    ),
    (
        "human",
        """
        Analyze the following customer feedback:

        {feedback}
        """
    )
])

#Connecting Prompt Template to Gemini
chain = prompt | llm

#feedback from the user
feedback=input(
    "Enter Customer feedback for ShopSphere: "
)

#Values for template variables
inputs={
    "product_name": "ShopSphere",
    "feedback": feedback
}

try:
    response=chain.invoke(inputs)
    print("\n--- PM-AI Copilot: Feedback Analysis ---\n")
    print(response.content)

except Exception as error:
    print("\nThe request failed.")
    print("Check your API key, model access, quota and connection.")
    print("Error details:", error)
