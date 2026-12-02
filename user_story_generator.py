import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY is missing from .env")

class UserStoryOutput(BaseModel):
    user_story: str = Field(
        description="A user story in the As a, I want, so that format"
    )

    persona: str = Field(
        description="The type of user who needs the feature"
    )

    benefit: str = Field(
        description="The benefit the user expects"
    )

    acceptance_criteria: list[str] = Field(
        description="Specific, testable conditions for feature completion"
    )

    edge_cases: list[str] = Field(
        description="Unusual situations the feature should handle"
    )

    assumptions: list[str] = Field(
        description="Unconfirmed details assumed while drafting"
    )

    open_questions: list[str] = Field(
        description="Questions that a product manager should clarify"
    )

#Initilaize the gemini model
llm=ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.2
)

#configure structured output
structured_llm=llm.with_structured_output(
    UserStoryOutput,
    method="json_schema"
)

prompt=ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an experienced product manager at ShopSphere,
        an e-commerce platform.

        Convert the supplied customer problem into a clear user story.

        Follow this format:
        As a [user], I want [capability], so that [benefit].

        Requirements:
        - Acceptance criteria must be specific and testable.
        - Include relevant edge cases.
        - Do not invent existing product capabilities.
        - Separate confirmed information from assumptions.
        - Put unresolved product decisions in open_questions.
        - Keep the scope focused on the supplied problem.
        - Do not invent numerical business metrics.
        """
    ),
    (
        "human",
        """
        Product: {product_name}

        Customer problem:
        {problem}

        Additional context:
        {context}

        Generate a user story and its supporting requirements.
        """
    )
])

chain = prompt | structured_llm

#collect input from user
product_name=input("Enter product name [ShopSphere]: ").strip()
if not product_name:
    product_name="ShopSphere"

problem=input("Describe the customer problem: ").strip()
context=input("additional context (optional): ").strip()

if not problem:
    print("Please describe the customer problem and run the program again.")

else:
    try:
        result=chain.invoke({
            "product_name": product_name,
            "problem": problem,
            "context": context if context else "No additional context provided."
        })

        print("\n ---Generated User Story---")
        print(result.user_story)

        print("\n ---Acceptance Criteria---")
        for number,criterion in enumerate(
            result.acceptance_criteria, start=1
        ):
            print(f"{number}. {criterion}")

        print("\n ---Edge Cases---")
        for case in result.edge_cases:
            print("-", case)

        print("\n ---Assumptions---")
        for assumption in result.assumptions:
            print("-", assumption)

        print("\n ---Open Questions---")
        for question in result.open_questions:
            print("-", question)

        #Saving result as json
        os.makedirs("outputs", exist_ok=True)

        with open(
            "outputs/generated_user_story.json",
            "w",
            encoding="utf-8"
        ) as file:
            file.write(result.model_dump_json(indent=2))

        print("\nSaved to outputs/generated_user_story.json")

    except Exception as error:
        print("\nUser story generation failed.")
        print("Check your API key, model access and quota.")
        print("Error details:", error)