# 🏛️ CivicAI – AI-Powered Public Grievance Management System

CivicAI is an AI-powered public grievance management system designed to simplify complaint submission, automate complaint analysis, retrieve relevant government guidelines, and support transparent complaint tracking through a human-in-the-loop workflow.

The system combines Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), and LangGraph to assist in analyzing public complaints and supporting officer decision-making.

> **Note:** CivicAI is a prototype for AI-assisted grievance management. AI-generated recommendations are not official government decisions. Human officer review is required before taking action.

---

## 🚀 Key Features

### 1. AI-Powered Complaint Analysis
- Automatically classifies public complaints into predefined categories.
- Extracts important information such as summary, location, duration, and affected people.
- Identifies complaint priority and sentiment.
- Detects potential immediate safety risks.
- Uses Pydantic validation and structured JSON output.
- Identifies cases requiring human review.

### 2. Retrieval-Augmented Generation (RAG)
- Processes government guidelines and public grievance documents.
- Extracts PDF content using PyMuPDF.
- Splits documents into smaller chunks using Recursive Character Text Splitter.
- Generates multilingual embeddings using Sentence Transformers.
- Stores embeddings in ChromaDB.
- Retrieves relevant information using hybrid search.

### 3. Advanced Information Retrieval
- BM25 keyword-based retrieval.
- Vector similarity search.
- Reciprocal Rank Fusion (RRF) for combining retrieval results.
- Cross-Encoder reranking to improve retrieval relevance.

### 4. LangGraph Human-in-the-Loop Workflow
- Orchestrates complaint processing using LangGraph.
- Retrieves relevant government guidelines.
- Generates AI-assisted recommendations.
- Pauses execution for officer review.
- Supports approval and rejection with officer feedback.
- Persists workflow checkpoints using SQLite.

### 5. Citizen Portal
- Submit public complaints.
- Receive AI-generated complaint analysis.
- View recommendations and retrieved guideline information.
- Track complaint progress using a complaint ID.

### 6. Officer Dashboard
- Review AI-analyzed complaints.
- View extracted complaint information and recommendations.
- Approve or reject AI-generated recommendations.
- Move approved complaints into progress.
- Record resolution details.
- Monitor complaint lifecycle statistics.

### 7. Complaint Lifecycle Management

The system supports the following complaint statuses:

`Submitted → Under Review → Approved → In Progress → Resolved`

Rejected complaints are tracked separately.

---

## 🛠️ Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| LLM Provider | Groq API |
| LLM Model | GPT-OSS-20B |
| LLM Framework | LangChain |
| Workflow Orchestration | LangGraph |
| Structured Output | Pydantic |
| Embedding Model | Sentence Transformers |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Retrieval Ranking | Cross-Encoder |
| PDF Processing | PyMuPDF |
| Database | SQLite |
| Frontend | Streamlit |
| Data Processing | Pandas |

---

## 🏗️ System Architecture

```text
                  CITIZEN
                     |
                     v
             Citizen Portal
                (Streamlit)
                     |
                     v
             Complaint Submission
                     |
                     v
           LangGraph Workflow
                     |
                     v
          AI Complaint Extraction
              (Groq LLM)
                     |
                     v
           Complaint Classification
                     |
                     v
              RAG Pipeline
                     |
          +----------+----------+
          |                     |
          v                     v
     BM25 Retrieval       Vector Search
          |                     |
          +----------+----------+
                     |
                     v
              RRF Fusion
                     |
                     v
             Cross-Encoder
                Reranking
                     |
                     v
          Relevant Guidelines
                     |
                     v
           AI Recommendation
                     |
                     v
           Human Officer Review
                     |
              +------+------+
              |             |
              v             v
           Approve        Reject
              |
              v
          In Progress
              |
              v
           Resolved
              |
              v
         SQLite Database
              |
              v
        Citizen Tracking
```

---

## 📂 Project Structure

```text
CivicAI/
│
├── ai_engine/
│   ├── agents/
│   │   ├── complaint_extractor.py
│   │   ├── workflow.py
│   │   ├── complaint_agent.py
│   │   ├── check_documents.py
│   │   └── test_complaints.py
│   │
│   ├── rag/
│   │   ├── ingest.py
│   │   ├── rag_chain.py
│   │   ├── retriever.py
│   │   ├── evaluate.py
│   │   ├── evaluate_retrieval.py
│   │   ├── pdf_quality_check.py
│   │   ├── test_bm25.py
│   │   ├── test_hybrid.py
│   │   ├── test_rag.py
│   │   ├── test_reranker.py
│   │   └── test_retrieval_metrics.py
│   │
│   └── storage/
│       ├── __init__.py
│       └── complaint_store.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── app.py
├── officer_dashboard.py
├── tracking.py
├── data.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

*The structure above describes the intended source repository. Include only files that exist and are actively used in your final version.*

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd CivicAI
```

### 2. Create a Virtual Environment

Windows:

```powershell
python -m venv venv
```

Activate:

```powershell
venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Obtain your API key from the Groq developer platform.

Never upload your actual `.env` file to GitHub.

### 5. Prepare the Knowledge Base

Place your permitted government guideline PDF documents in the configured knowledge-document directory.

Run the ingestion script:

```bash
python -m ai_engine.rag.ingest
```

This prepares the documents and stores their embeddings in the ChromaDB vector store.

### 6. Run the Citizen Portal

```bash
python -m streamlit run app.py
```

### 7. Run the Officer Dashboard

Open another terminal:

```bash
python -m streamlit run officer_dashboard.py --server.port 8502
```

### 8. Run Complaint Tracking

Open another terminal:

```bash
python -m streamlit run tracking.py --server.port 8503
```

---

## 📊 Dataset

The project uses the NYC 311 Service Requests dataset as a proxy dataset for public grievance classification and experimentation.

The dataset contains public service requests with information such as:
- Complaint category
- Description
- Agency
- Complaint status
- Borough
- Location information

The dataset is used for experimentation and model development. Department mappings are adapted for the CivicAI prototype and should not be interpreted as official Chennai government department assignments.

---

## 🔐 Responsible AI and Safety

CivicAI incorporates several safeguards:

- AI-generated recommendations are advisory, not official decisions.
- Human officer approval is required for the review workflow.
- Missing information is represented as null rather than invented.
- Unclear complaints can be flagged for manual review.
- Potential safety risks are flagged for human attention.
- RAG responses are grounded in the supplied documents.
- Unsupported government procedures and deadlines are not invented.

The system does not currently provide a verified integration with Greater Chennai Corporation systems.

---

## 🧪 Testing and Evaluation

The project includes scripts for evaluating:

- Complaint classification.
- Complaint extraction.
- RAG responses.
- BM25 retrieval.
- Hybrid retrieval.
- Cross-Encoder reranking.
- Retrieval metrics.

Evaluation results from manually created test cases are preliminary and should not be interpreted as production-level performance guarantees.

---

## 🔮 Future Enhancements

- Citizen and officer authentication.
- Role-based access control.
- FastAPI backend integration.
- PostgreSQL database support.
- Complaint analytics dashboard.
- Tamil and multilingual complaint support.
- Improved monitoring and automated testing.
- Secure cloud deployment.

---

## 👨‍💻 Author

**Ranjith Kumar**

Computer Science and Engineering Graduate

Interested in Artificial Intelligence, Machine Learning, Generative AI, and LLM-based applications.

---

## 📄 Disclaimer

CivicAI is an independent prototype developed for educational and portfolio purposes. It is not an official government application and is not affiliated with any government department.

Government documents used for retrieval should be checked for authenticity, relevance, and permitted redistribution before use.
