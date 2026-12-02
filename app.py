import os
import json
from pathlib import Path
from typing import Literal, List
import plotly.express as px
from src.rag import index_documents, answer_question

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

#configure page setup
st.set_page_config(
    page_title="PM-AI Copilot",
    page_icon="🚀",
    layout="wide"
)

OUTPUT_DIR=Path("outputs")
OUTPUT_DIR.mkdir(parents=True,exist_ok=True)

#Pydantic output schemas
class FeedbackAnalysis(BaseModel):
    sentiment: Literal["positive", "neutral", "negative", "mixed"]
    issue_category: Literal[
        "delivery_tracking",
        "checkout_payment",
        "product_discovery",
        "product_quality",
        "customer_support",
        "other"
    ]
    pain_point: str
    evidence: List[str]
    recommendations: List[str]
    success_metric: str

class UserStoryOutput(BaseModel):
    user_story: str
    persona: str
    benefit: str
    acceptance_criteria: str
    edge_cases: List[str]
    assumptions: List[str]
    open_questions: List[str]

class ProductRequirementsDocument(BaseModel):
    title: str
    executive_summary: str
    problem_statement: str
    target_users: List[str]
    goals: List[str]
    non_goals: List[str]
    scope_in: List[str]
    scope_out: List[str]
    functional_requirements: List[str]
    non_functional_requirements: List[str]
    success_metrics: List[str]
    risks: List[str]
    dependencies: List[str]
    assumptions: List[str]
    open_questions: List[str]

#Gemini Connections
@st.cache_resource
def get_llm():
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY is missing from your .env file.")

    return ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.2
    )

def get_structured_chain(schema, system_prompt, human_prompt):
    llm=get_llm()

    structured_llm=llm.with_structured_output(
        schema,
        method="json_schema"
    )

    prompt=ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", human_prompt)
    ]
    )

    return prompt | structured_llm

#Feedback Analysis
def analyze_feedback(feedback):
    system_prompt ="""
    You are a product manager analyzing ShopSphere customer feedback.

    Classify the main issue as one of:
    delivery_tracking, checkout_payment, product_discovery,
    product_quality, customer_support, other.

    Return sentiment, issue category, pain point, evidence,
    recommendations and one measurable success metric.

    Use only the supplied feedback as evidence.
    Do not invent statistics.
    Recommendations are proposals, not completed changes.
    """
    chain=get_structured_chain(
        FeedbackAnalysis,
        system_prompt,
        "Analyze this customer feedback:\n{feedback}"
    )

    return chain.invoke({"feedback": feedback})

#User Story Generation
def generate_user_story(problem, context):
    system_prompt = """
    You are an experienced product manager at ShopSphere.

    Generate one clear user story in this format:
    As a [user], I want [capability], so that [benefit].

    Provide specific, testable acceptance criteria.
    Include edge cases, assumptions and open questions.
    Do not invent existing product capabilities.
    """

    chain=get_structured_chain(
        UserStoryOutput,
        system_prompt,
        """
        Product problem:
        {problem}

        Additional context:
        {context}

        Generate the user story.
        """
    )

    return chain.invoke({
        "problem": problem,
        "context": context or "No additional conetxt provided"
    })

#RICE Prioritization
def calculate_rice():
    features = [
        {
            "feature": "Accurate delivery tracking",
            "reach": 500,
            "impact": 2.0,
            "confidence_percent": 80,
            "effort": 4.0
        },
        {
            "feature": "Simplified checkout",
            "reach": 800,
            "impact": 2.0,
            "confidence_percent": 90,
            "effort": 6.0
        },
        {
            "feature": "Wishlist functionality",
            "reach": 300,
            "impact": 1.0,
            "confidence_percent": 90,
            "effort": 2.0
        },
        {
            "feature": "Price-drop alerts",
            "reach": 400,
            "impact": 1.5,
            "confidence_percent": 70,
            "effort": 3.0
        }
    ]

    df=pd.DataFrame(features)
    df["confidence"]=df["confidence_percent"]/100

    df["rice_score"]=(
        df["reach"]*df["impact"]*df["confidence"]
        /df["effort"]
    )

    df=df.sort_values(
        "rice_score",
        ascending=False,
    ).reset_index(drop=True)

    df.insert(0,"rank", range(1,len(df)+1))

    return df

#PRD generation
def generate_prd(product_name, problem, context, user_story):
    system_prompt="""
    You are an experienced product manager.

    Create a practical Product Requirements Document (PRD).

    Separate goals from non-goals and included scope from excluded
    scope. Write specific functional requirements and measurable
    success metrics. Identify risks, dependencies, assumptions
    and open questions.

    Do not invent research findings or claim proposed features
    are already implemented. Treat uncertain details as assumptions.
    """

    chain=get_structured_chain(
        ProductRequirementsDocument,
        system_prompt,
        """
        Product name: {product_name}
        Problem statement: {problem}
        Additional context: {context}
        Related user story: {user_story}

        Generate the PRD.
        """
    )

    return chain.invoke({
        "product_name": product_name,
        "problem": problem,
        "context": context or "No additional context",
        "user_story": user_story or "No user story provided"
    })

def create_prd_markdown(prd, product_name):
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

    lines=[
        f"# {prd["title"]}",
        "",
        f"**Product:** {product_name}",
        ""
    ]

    for heading,key in sections:
        lines.extend([f"## {heading}", ""])
        value=prd[key]

        if isinstance(value,list):
            lines.extend(
                [f"- {item}" for item in value]
                if value else ["- No items provided."]
            )
        else:
            lines.append(str(value))
        lines.append("")
    return "\n".join(lines)

#Sidebar navigation
st.sidebar.title("🚀 PM-AI Copilot")
st.sidebar.caption("Your AI product management assistant")

page=st.sidebar.radio(
    "Choose a module",
    ["Dashboard",
     "Feedback Analysis",
     "User Story Generator",
     "RICE Prioritization",
     "PRD Generator",
     "Product Knowledge (RAG)"]
)

#Dashboard Home
if page == "Dashboard":
    st.title("🚀 PM-AI Copilot")
    st.write("An AI assistant for customer insights, product planning "
        "and requirements documentation.")

    col1,col2=st.columns(2)

    with col1:
        st.info(
            "**Feedback Analysis**\n\n"
            "Identify sentiment, pain points and possible improvements."
        )
        st.info(
            "**User Story Generator**\n\n"
            "Turn a problem into a user story and acceptance criteria."
        )

    with col2:
        st.info(
            "**RICE Prioritization**\n\n"
            "Rank features using a calculated RICE score."
        )
        st.success(
            "**PRD Generator**\n\n"
            "Generate a structured product requirements document."
        )

    st.caption(
         "AI-generated recommendations require human review. "
        "RICE rankings depend on the estimates supplied."
    )

#Feedback Analysis page
elif page == "Feedback Analysis":
    st.title("💬 Customer Feedback Analysis")

    tab1,tab2=st.tabs([
        "Analyze one review",
        "Analyze a CSV file"
    ])

    with tab1:
        feedback=st.text_area(
            "Customer Feedback",
            placeholder=(
                "Example: My order arrived late and the tracking "
                "page did not show the latest delivery status."
            ),
            height=130
        )
        if st.button("Analyze Feedback", type="primary"):
            if not feedback.strip():
                st.warning("Please enter customer feedback.")
            else:
                try:
                    with st.spinner("Analyzing feedback..."):
                        result=analyze_feedback(feedback.strip())

                    data=result.model_dump()

                    st.subheader("Analysis Results")
                    st.write("**Sentiment:**", data["sentiment"])
                    st.write(
                        "**Issue category:**",
                        data["issue_category"]
                    )
                    st.write("**Pain point:**", data["pain_point"])
                    st.write("**Evidence:**")
                    st.write(data["evidence"])
                    st.write("**Recommendations:**")
                    st.write(data["recommendations"])
                    st.write(
                        "**Success metric:**",
                        data["success_metric"]
                    )

                    st.download_button(
                        "Download analysis JSON",
                        data=json.dumps(
                            data,
                            indent=2,
                            ensure_ascii=False
                        ),
                        file_name="feedback_analysis.json",
                        mime="application/json"
                    )
                except Exception as error:
                    st.error("Feedback analysis failed.")
                    st.exception(error)

    with tab2:
        st.write(
            "Upload a CSV with columns named "
            "`feedback_id` and `feedback`."
            )
        uploaded_file=st.file_uploader(
            "Upload feedback CSV",
            type=["csv"],
            key="feedback_csv"
        )

        if uploaded_file is not None:
            try:
                input_df=pd.read_csv(uploaded_file)
                required={"feedback_id","feedback"}
                if not required.issubset(input_df.columns):
                    st.error(
                        "The CSV must contain feedback_id and feedback."
                    )
                else:
                    input_df = input_df.dropna(
                        subset=["feedback"]
                    ).copy()

                    input_df["feedback"] = (
                        input_df["feedback"].astype(str).str.strip()
                    )

                    input_df = input_df[
                        input_df["feedback"] != ""
                    ]

                    st.write(
                        f"Usable reviews: {len(input_df)}"
                    )

                    if st.button(
                        "Analyze all reviews",
                        type="primary"
                    ):
                        if input_df.empty:
                            st.warning("No usable feedback was found.")
                        else:
                            rows = []
                            progress = st.progress(0)

                            for index, (_, row) in enumerate(
                                input_df.iterrows()
                            ):
                                try:
                                    result = analyze_feedback(
                                        row["feedback"]
                                    )
                                    item = result.model_dump()

                                    item["feedback_id"] = str(
                                        row["feedback_id"]
                                    )
                                    item["feedback"] = row["feedback"]
                                    item["status"] = "success"

                                except Exception as error:
                                    item = {
                                        "feedback_id": str(
                                            row["feedback_id"]
                                        ),
                                        "feedback": row["feedback"],
                                        "status": "error",
                                        "error": str(error)
                                    }

                                rows.append(item)
                                progress.progress(
                                    (index + 1) / len(input_df)
                                )

                            results_df = pd.DataFrame(rows)

                            st.session_state[
                                "batch_feedback_results"
                            ] = results_df

                            results_df.to_csv(
                                OUTPUT_DIR / "feedback_analysis.csv",
                                index=False
                            )

                    if "batch_feedback_results" in st.session_state:
                        results_df = st.session_state[
                            "batch_feedback_results"
                        ]

                        st.subheader("Batch Analysis Results")
                        #Separate successfulanalyses from failed ones
                        successful_df=results_df[
                            results_df["status"] == "success"
                        ].copy()

                        failed_count=len(results_df)-len(successful_df)

                        #Summary metrics
                        total_reviews=len(results_df)
                        successful_count=len(successful_df)

                        col1,col2,col3=st.columns(3)
                        col1.metric("Reviews Processed",total_reviews)
                        col2.metric("Successful Analyses", successful_count)
                        col3.metric("Failed Analyses", failed_count)

                        #Filter for successful results
                        if not successful_df.empty:
                            sentiment_options=sorted(
                                successful_df["sentiment"].dropna().unique().tolist()
                            )

                            selected_sentiments=st.multiselect(
                                "Filter by sentiment",
                                options=sentiment_options,
                                default=sentiment_options
                            )
                            filtered_df=successful_df[
                                successful_df["sentiment"].isin(selected_sentiments)
                            ]
                            
                            st.dataframe(
                                filtered_df,
                                use_container_width=True,
                                hide_index=True
                            )

                            #Sentiment Chart
                            st.markdown("### Customer Sentiment")

                            sentiment_counts=(
                                successful_df["sentiment"]
                                .value_counts()
                                .rename_axis("Sentiment")
                                .reset_index(name="Reviews")
                            )

                            sentiment_fig=px.pie(
                                sentiment_counts,
                                names="Sentiment",
                                values="Reviews",
                                title="Distribution of Customer Sentiment",
                                hole=0.4
                            )
                            st.plotly_chart(sentiment_fig,use_container_width=True)


                            #Issue category chart
                            st.markdown("### Most Common Product Issues")
                            category_counts = (
                                successful_df["issue_category"]
                                .value_counts()
                                .rename_axis("Issue Category")
                                .reset_index(name="Reviews")
                            )
                            category_fig = px.bar(
                                category_counts,
                                x="Issue Category",
                                y="Reviews",
                                title="Reviews by Issue Category",
                                text_auto=True
                            )
                            st.plotly_chart(category_fig, use_container_width=True)
                        else:
                            st.warning(
                                "No reviews were analyzed successfully. "
                                "Check the error details before creating charts."
                        )

                        # Show failed rows separately when present
                        if failed_count > 0:
                            with st.expander("View failed analyses"):
                                st.dataframe(
                                    results_df[results_df["status"] != "success"],
                                    use_container_width=True
                                )


                        st.download_button(
                            "Download batch results CSV",
                            data=results_df.to_csv(index=False),
                            file_name="feedback_analysis.csv",
                            mime="text/csv"
                        )

            except Exception as error:
                st.error("Could not read the CSV file.")
                st.exception(error)

#User Story Generator Page
elif page == "User Story Generator":
    st.title("📖 User Story Generator")
    problem = st.text_area(
            "Describe the customer problem",
            placeholder=(
                "Customers want to know the current status of "
                "their online orders."
            ),
            height=120
        )
    context = st.text_area(
        "Additional context (optional)",
        placeholder="Describe known constraints or requirements."
    )
    if st.button("Generate User Story", type="primary"):
        if not problem.strip():
            st.warning("Please describe the problem.")
        else:
            try:
                with st.spinner("Generating user story..."):
                    result = generate_user_story(
                        problem.strip(),
                        context.strip()
                    )

                data = result.model_dump()

                st.subheader("Generated User Story")
                st.write(data["user_story"])
                st.write("**Persona:**", data["persona"])
                st.write("**Benefit:**", data["benefit"])

                for heading, key in [
                    ("Acceptance Criteria", "acceptance_criteria"),
                    ("Edge Cases", "edge_cases"),
                    ("Assumptions", "assumptions"),
                    ("Open Questions", "open_questions")
                ]:
                    st.markdown(f"### {heading}")
                    for item in data[key]:
                        st.markdown(f"- {item}")

                st.download_button(
                    "Download user story JSON",
                    data=json.dumps(
                        data,
                        indent=2,
                        ensure_ascii=False
                    ),
                    file_name="generated_user_story.json",
                    mime="application/json"
                )

                with open(
                    OUTPUT_DIR / "generated_user_story.json",
                    "w",
                    encoding="utf-8"
                ) as file:
                    json.dump(
                        data,
                        file,
                        indent=2,
                        ensure_ascii=False
                    )

            except Exception as error:
                st.error("User story generation failed.")
                st.exception(error)

#RICE Prioritization Page
elif page == "RICE Prioritization":
    st.title("📊 RICE Feature Prioritization")

    st.write(
        "These are illustrative sample features and estimates. "
        "The score is calculated by Python, not by the AI model."
    )

    if st.button("Calculate RICE Scores", type="primary"):
        df = calculate_rice()
        st.session_state["rice_results"] = df

        df.to_csv(
            OUTPUT_DIR / "rice_prioritization.csv",
            index=False
        )

    if "rice_results" in st.session_state:
        df = st.session_state["rice_results"]

        st.dataframe(
            df[
                [
                    "rank",
                    "feature",
                    "reach",
                    "impact",
                    "confidence_percent",
                    "effort",
                    "rice_score"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Feature Priority Comparison")

        rice_fig=px.bar(
            df.sort_values("rice_score",ascending=True),
            x="rice_score",
            y="feature",
            orientation="h",
            text_auto=".1f",
            title="RICE Score by Feature",
            labels={
                "rice_score": "RICE Score",
                "feature": "Feature"
            }
        )
        st.plotly_chart(
            rice_fig,
            use_container_width=True
        )
        #Highlighting the highest ranked feature
        top_feature=df.iloc[0]

        st.success(
            f"Highest-ranked Feature: {top_feature['feature']}"
            f"(RICE score: {top_feature['rice_score']:.2f})"
        )


        st.download_button(
            "Download RICE results CSV",
            data=df.to_csv(index=False),
            file_name="rice_prioritization.csv",
            mime="text/csv"
        )

        st.caption(
            "RICE = Reach × Impact × Confidence ÷ Effort. "
            "Confidence is converted from a percentage to a fraction."
        )

#PRD Generator Pageelif page == "PRD Generator":
elif page == "PRD Generator":
    st.title("📄 Product Requirements Document Generator")

    with st.form("prd_form"):
        product_name = st.text_input(
            "Product name",
            value="ShopSphere"
        )

        problem = st.text_area(
            "Problem statement",
            placeholder="Describe the problem to solve."
        )

        context = st.text_area(
            "Additional context",
            placeholder="Add relevant constraints or business context."
        )

        user_story = st.text_area(
            "Related user story (optional)",
            placeholder="Paste a user story if you already have one."
        )

        submitted = st.form_submit_button(
            "Generate PRD",
            type="primary"
        )

    if submitted:
        if not product_name.strip() or not problem.strip():
            st.warning("Enter both a product name and a problem.")
        else:
            try:
                with st.spinner("Generating PRD..."):
                    result = generate_prd(
                        product_name.strip(),
                        problem.strip(),
                        context.strip(),
                        user_story.strip()
                    )

                prd = result.model_dump()
                markdown = create_prd_markdown(
                    prd,
                    product_name.strip()
                )

                st.session_state["prd_result"] = prd
                st.session_state["prd_markdown"] = markdown

                with open(
                    OUTPUT_DIR / "generated_prd.json",
                    "w",
                    encoding="utf-8"
                ) as file:
                    json.dump(
                        prd,
                        file,
                        indent=2,
                        ensure_ascii=False
                    )

                with open(
                    OUTPUT_DIR / "generated_prd.md",
                    "w",
                    encoding="utf-8"
                ) as file:
                    file.write(markdown)

            except Exception as error:
                st.error("PRD generation failed.")
                st.exception(error)

    if "prd_result" in st.session_state:
        prd = st.session_state["prd_result"]
        markdown = st.session_state["prd_markdown"]

        st.success("PRD is ready.")
        st.subheader(prd["title"])

        st.markdown("### Executive Summary")
        st.write(prd["executive_summary"])

        st.markdown("### Problem Statement")
        st.write(prd["problem_statement"])

        for heading, key in [
            ("Goals", "goals"),
            ("Functional Requirements", "functional_requirements"),
            ("Success Metrics", "success_metrics"),
            ("Risks", "risks"),
            ("Open Questions", "open_questions")
        ]:
            st.markdown(f"### {heading}")
            for item in prd[key]:
                st.markdown(f"- {item}")

        with st.expander("View complete PRD data"):
            st.json(prd)

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                "Download PRD JSON",
                data=json.dumps(
                    prd,
                    indent=2,
                    ensure_ascii=False
                ),
                file_name="generated_prd.json",
                mime="application/json"
            )

        with col2:
            st.download_button(
                "Download PRD Markdown",
                data=markdown,
                file_name="generated_prd.md",
                mime="text/markdown"
            )

#PRODUCT KNOWLEDGE - RAG PAGE
elif page == "Product Knowledge (RAG)":
    st.title("📚 ShopSphere Product Knowledge")
    st.write(
        "Search your product documents and ask questions "
        "using Retrieval-Augmented Generation (RAG)."
    )

    st.info(
        "Place your approved product notes and policies in "
        "the docs/ folder. This demo uses sample documents."
    )

    if st.button("Index / Update Knowledge Base", type="primary"):
        try:
            with st.spinner("Reading documents and building the search index..."):
                stats=index_documents()

            st.success("Knowledge base indexed successfully.")
            st.metric("Documents found", stats["document_count"])
            st.metric("Chunks indexed", stats["chunk_count"])

            st.write("**Sources indexed:**")
            for source in stats["sources"]:
                st.markdown(f"- `{source}`")

        except Exception as error:
            st.error("Could not index the documents.")
            st.exception(error)

    st.divider()

    question=st.text_area(
        "Ask a question about ShopSphere",
        placeholder=(
            "Example: What should happen when an estimated "
            "delivery date is unavailable?"
        ),
        height=100,
        key="rag_question"
    )
    if st.button("Search and Answer", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")

        else:
            try:
                with st.spinner(
                    "Searching documents and generating an answer..."
                ):
                    result=answer_question(question.strip())
                st.subheader("Answer")
                st.write(result["Answer"])

                st.subheader("Retrieved Sources")
                if result["sources"]:
                    for source in result["sources"]:
                        st.markdown(f"- `{source}`")
                else:
                    st.write("No sources were retrieved.")

                st.download_button(
                    "Download answer as text",
                    data=(
                        "Question:\n"
                        + question.strip()
                        + "\n\nAnswer:\n"
                        + str(result["answer"])
                        + "\n\nSources:\n"
                        + "\n".join(result["sources"])
                    ),
                    file_name="rag_answer.txt",
                    mime="text/plain",
                )

            except Exception as error:
                st.error(
                    "Unable to answer the question. "
                    "Index your documents first and check "
                    "the API key, model access and quota."
                )
                st.exception(error)
