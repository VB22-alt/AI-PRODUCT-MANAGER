import os
import json
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY is missing from your .env file.")

#structure of PRD
class ProductRequirementsDocument(BaseModel):
    title: str = Field(
        description="A concise title for the product feature"
    )

    executive_summary: str = Field(
        description="A short overview of the proposed feature"
    )

    problem_statement: str = Field(
        description="The customer problem this feature addresses"
    )

    target_users: List[str] = Field(
        description="The users who would benefit from the feature"
    )

    goals: List[str] = Field(
        description="The main outcomes the feature should achieve"
    )

    non_goals: List[str] = Field(
        description="Things explicitly outside the feature's objectives"
    )

    scope_in: List[str] = Field(
        description = "Capabilities included in the first version"
    )

    scope_out: List[str] = Field(
        description = "Capabilities excluded from the first version"
    )

    functional_requirements: List[str] = Field(
        decsription="Specific things the system must do"
    )

    non_functional_requirements: List[str] = Field(
        description="Requirements for reliability, usability, security or performance"
    )

    success_metrics: List[str]= Field(
        description = "Measurable indicators of whether the feature succeeds"
    )

    risks: List[str] = Field(
        decsription="Potential problems or risks to consider"
    )

    dependencies: List[str] = Field(
        description="Systems, teams or information needed for implementation"
    )

    assumptions: List[str] = Field(
        description="Unverified assumptions made while drafting the PRD"
    )

    open_questions: List[str] = Field(
        description="Questions the product team must resolve"
    )

llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.2
)

structured_llm=llm.with_structured_output(
    ProductRequirementsDocument,
    method="json_schema"
)

#PRD prompt template
prompt=ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an experienced product manager at ShopSphere,
        an e-commerce platform.

        Create a clear and practical Product Requirements Document
        (PRD) using the product information supplied by the user.

        Requirements:
        - Clearly describe the customer problem.
        - Keep goals and non-goals distinct.
        - Separate included scope from excluded scope.
        - Write functional requirements as specific system behaviours.
        - Write non-functional requirements where relevant.
        - Suggest measurable success metrics.
        - Do not invent existing product capabilities or research findings.
        - Treat proposed requirements as proposals, not implemented features.
        - Label uncertain details as assumptions.
        - Put unresolved decisions in open_questions.
        - Keep the PRD concise and useful to developers and designers.
        - Return every field required by the output schema.
        """
    ),
    (
        "human",
        """
        Product name: {product_name}

        Problem statement:
        {problem_statement}

        Additional context:
        {context}

        Existing user story, if available:
        {user_story}

        Generate the PRD based on these details.
        """
    )
])

chain = prompt | structured_llm

#collect product info
print("=== ShopSphere PRD Generator ===")

product_name=input("Enter product name (Press enter for ShopSphere: )").strip()
if not product_name:
    product_name = "ShopSphere"

problem_statement = input("\nDescribe the product problem: ").strip()
if not problem_statement:
    raise ValueError(
        "The problem statement cannot be empty."
    )

context = input("\nEnter additional context (or press Enter to skip): ").strip()
if not context:
    context = "No additional context was provided"

#  Optionally reuse the Day 5 user story
user_story_path = Path(
    "outputs/generated_user_story.json"
)

user_story = "No existing user story was provided."

if user_story_path.exists():
    try:
        with user_story_path.open(
            "r",
            encoding="utf-8"
        ) as file:
            user_story_data = json.load(file)

        user_story = json.dumps(
            user_story_data,
            ensure_ascii=False,
            indent=2
        )
        print(
            "\nFound the Day 5 user story. "
            "It will be included as context."
        )
    except (json.JSONDecodeError, OSError) as error:
        print(
            "\nCould not read the existing user story:",
            error
        )
        print("Continuing without it.")

try:
    print("\nGenerating your PRD. Please Wait... ")
    result=chain.invoke({
        "product_name": product_name,
        "problem_statement": problem_statement,
        "context": context,
        "user_story": user_story
    })
    print("\nPRD generated successfully.")

except Exception as error:
    print("\nPRD generation failed.")
    print("Check your API key, model access, quota and connection.")
    print("Error details:", error)
    raise SystemExit(1)

#create folder and save JSON
output_dir=Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

json_path=output_dir/"generated_prd.json"
with json_path.open(
    "w",
    encoding="utf-8"
) as file:
    file.write(result.model_dump_json(indent=2))

print("\nSaved structured PRD to:", json_path)

#  Create a readable Markdown version
prd = result.model_dump()

sections = [
    ("Executive Summary", "executive_summary"),
    ("Problem Statement", "problem_statement"),
    ("Target Users", "target_users"),
    ("Goals", "goals"),
    ("Non-Goals", "non_goals"),
    ("Scope Included", "scope_in"),
    ("Scope Excluded", "scope_out"),
    ("Functional Requirements", "functional_requirements"),
    ("Non-Functional Requirements", "non_functional_requirements"),
    ("Success Metrics", "success_metrics"),
    ("Risks", "risks"),
    ("Dependencies", "dependencies"),
    ("Assumptions", "assumptions"),
    ("Open Questions", "open_questions")
]

markdown_lines = [
    f"# {prd['title']}",
    "",
    f"**Product:** {product_name}",
    "",
]

for heading, field_name in sections:
    markdown_lines.extend([
        f"## {heading}",
        ""
    ])

    value = prd[field_name]

    if isinstance(value, list):
        if value:
            markdown_lines.extend(
                [f"- {item}" for item in value]
            )
        else:
            markdown_lines.append(
                "- No items provided."
            )
    else:
        markdown_lines.append(str(value))

    markdown_lines.append("")

markdown_path = output_dir / "generated_prd.md"

with markdown_path.open(
    "w",
    encoding="utf-8"
) as file:
    file.write("\n".join(markdown_lines))

print("Saved readable PRD to:", markdown_path)


#  Display a short summary
print("\n=== PRD Summary ===")
print("Title:", result.title)
print("Problem:", result.problem_statement)
print("Functional requirements:",
      len(result.functional_requirements))
print("Success metrics:", len(result.success_metrics))
print("Risks identified:", len(result.risks))

