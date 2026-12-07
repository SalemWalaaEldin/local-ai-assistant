# Local Thinking AI Assistant

A specialized, 100% local AI assistant built with **Ollama**, **FastAPI**, and **Gradio**.

## Model Setup

This project uses the local thinking model `qwen3:4b` from the Ollama Library:

```bash
ollama pull qwen3:4b
```

Verify the model is available locally:

```bash
ollama list
```

## Installation

1. Create and activate a Python virtual environment (Python 3.11 recommended):

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Run the Application

Ensure the Ollama service is running locally (`http://localhost:11434`), then start the FastAPI + Gradio server:

```bash
uvicorn app.main:app --port 8000
```

Open your browser to `http://127.0.0.1:8000`.

## Project Structure

```text
local-ai-assistant/
├── app/
│   ├── __init__.py
│   └── main.py
├── requirements.txt
├── .gitignore
└── README.md
```
