import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError(
        "GOOGLE_API_KEY is missing. Check your .env file."
    )

#Creating the Gemini model object
llm=ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.2
)

#Product Management question
question="""
You are an AI product manager for ShopSphere,
an e-commerce platform.

Customers complain that delivery updates are inaccurate.
Suggest three practical product improvements.
Keep the answer concise.
"""

#Sending the question to gemini
response=llm.invoke(question)

print("\n--- PM-AI Copilot: First Response ---\n")
print(response.content)