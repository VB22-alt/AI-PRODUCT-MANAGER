# 🤖 PM-AI Copilot – AI-Powered Product Management Assistant

An AI-powered Product Management Assistant designed to simplify and automate everyday product management tasks using Generative AI and Large Language Models (LLMs).

PM-AI Copilot helps product managers generate Product Requirement Documents (PRDs), prioritize product features using the RICE framework, and retrieve relevant information from product documentation through Retrieval-Augmented Generation (RAG).

## 🚀 Key Features

### 1. PRD Generator
- Automatically generates structured Product Requirement Documents.
- Converts product ideas and requirements into well-organized PRDs.
- Helps define objectives, features, user stories, and requirements.

### 2. RICE Feature Prioritization
- Uses the RICE framework to prioritize product features.
- Evaluates features based on:
  - Reach
  - Impact
  - Confidence
  - Effort
- Calculates RICE scores to help identify high-priority features.
- Supports data-driven product decision-making.

### 3. Product Knowledge Assistant (RAG)
- Allows users to interact with product documentation.
- Uses Retrieval-Augmented Generation (RAG) to retrieve relevant information.
- Creates embeddings and stores them in ChromaDB.
- Retrieves relevant document chunks to generate context-aware answers.
- Reduces reliance on generic LLM responses by grounding answers in product knowledge.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | LLM application development and orchestration |
| Google Gemini | Large Language Model |
| ChromaDB | Vector database for storing document embeddings |
| RAG | Context-aware document question answering |
| FastAPI | Backend API development |
| Pydantic | Data validation and structured schemas |
| Streamlit | Interactive user interface |

## 🏗️ Project Architecture

The application follows a modular architecture:

1. **User Interface:** Streamlit provides an interactive interface for accessing different product management tools.
2. **Backend:** FastAPI handles application logic and API requests.
3. **LLM Integration:** LangChain connects the application with Google Gemini.
4. **PRD Generation:** User inputs are processed to generate structured product requirement documents.
5. **Feature Prioritization:** The RICE framework calculates feature priority scores.
6. **Knowledge Retrieval:** Documents are processed, converted into embeddings, and stored in ChromaDB.
7. **Response Generation:** Relevant document chunks are retrieved and passed to Gemini to generate context-aware responses.

## 📁 Project Structure

```text
PM-AI-Copilot/
│
├── app/
│   ├── main.py
│   ├── schemas/
│   ├── services/
│   └── ...
│
├── frontend/
│   └── streamlit_app.py
│
├── data/
│   └── product_documents/
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

*Note: Update the folder structure above to match your actual repository.*

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd PM-AI-Copilot
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

Add any other environment variables required by your application.

### 5. Run the Application

Start the FastAPI backend:

```bash
uvicorn app.main:app --reload
```

Launch the Streamlit frontend:

```bash
streamlit run frontend/streamlit_app.py
```

*Adjust the commands according to your actual entry-point filenames.*

## 💡 Use Cases

- Generating PRDs from initial product ideas.
- Prioritizing product features based on business impact.
- Accessing product knowledge through natural-language queries.
- Reducing manual effort in product documentation.
- Supporting product managers in making structured, data-driven decisions.

## 🔮 Future Enhancements

- AI-powered user story and acceptance criteria generation.
- Product roadmap generation.
- Competitor analysis and market research.
- Multi-document knowledge retrieval.
- User authentication and conversation history.

## 👨‍💻 Author

**PM-AI Copilot**

Developed as an AI-powered product management project using Generative AI, LLMs, and Retrieval-Augmented Generation.

---

