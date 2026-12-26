# Enterprise Document Intelligence using RAG

## Project Overview

Enterprise Document Intelligence is a Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents, ask questions about their content, and receive context-based answers with source references.

The application combines document processing, semantic search, vector storage, and local Large Language Models (LLMs).

## Technology Stack

- Python
- FastAPI
- PyMuPDF
- Sentence Transformers
- BAAI/bge-small-en-v1.5 Embedding Model
- Qdrant Vector Database
- Ollama
- Llama 3.2 (3B)
- Docker Compose
- Pydantic

## Architecture

The application follows this workflow:

1. PDF document upload.
2. Text and table extraction.
3. Document chunking.
4. Embedding generation.
5. Vector storage in Qdrant.
6. Semantic retrieval of relevant passages.
7. Context-based answer generation using Ollama.
8. Source references in generated answers.

## Project Structure

```text
enterprise-document-intelligence-rag/
│
├── app/
│   ├── api/
│   │   └── routes/
│   ├── core/
│   ├── evaluation/
│   ├── generation/
│   ├── ingestion/
│   └── retrieval/
│
├── scripts/
├── data/
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Prerequisites

- Python 3.10 or later
- Docker Desktop
- Ollama
- Git

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/RahulBundekar/enterprise-document-intelligence-rag.git
cd enterprise-document-intelligence-rag
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

```powershell
Copy-Item .env.example .env
```

Update `.env` according to your local configuration.

### 5. Start the Qdrant database

```powershell
docker compose up -d
```

Check the container:

```powershell
docker compose ps
```

Qdrant HTTP endpoint:

```text
http://localhost:6333
```

### 6. Configure Ollama

Ensure Ollama is installed and running.

Download the configured model if it is not already installed:

```powershell
ollama pull llama3.2:3b
```

### 7. Start the FastAPI application

```powershell
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Application health information |
| GET | `/health` | Health check |
| POST | `/documents/upload` | Upload and index a PDF |
| POST | `/ask` | Ask questions about indexed documents |

### Upload a Document

Use the `/documents/upload` endpoint with a PDF file as multipart form data.

The current implementation accepts PDF files up to 25 MB.

### Ask a Question

Example request:

```json
{
  "question": "What is the main topic of this document?",
  "limit": 5,
  "document_id": null
}
```

The application retrieves relevant passages and uses the configured LLM to generate an answer.

## Evaluation

The project includes evaluation components for:

- Retrieval performance.
- Answer faithfulness.
- Evidence-based answer assessment.

The evaluation pipeline is experimental. Automated faithfulness scores may contain false positives or false negatives and should not be treated as independently validated accuracy measurements.

## Limitations

- Answer quality depends on document quality, retrieval results and the language model.
- Financial tables and complex document layouts can be challenging to interpret.
- The local LLM requires sufficient system resources.
- The current implementation is a portfolio project and has not been validated for production deployment.

## Future Improvements

- Improve retrieval accuracy.
- Enhance table extraction.
- Improve faithfulness evaluation.
- Add a user interface.
- Implement authentication and access control.

## Author

**Rahul Bundekar**

[GitHub Profile](https://github.com/RahulBundekar)

Portfolio project: Enterprise Document Intelligence using Retrieval-Augmented Generation (RAG).