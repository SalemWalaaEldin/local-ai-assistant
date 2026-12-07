import os
import re
from typing import Tuple

import gradio as gr
import requests
from fastapi import FastAPI

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
LOCAL_OLLAMA_ENDPOINT = f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate"
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "qwen3:4b")

SYSTEM_PROMPT = (
    "You are a helpful, accurate local AI assistant. "
    "Reason carefully and provide clear, concise, well-structured answers. "
    "When writing code or functions, include type hints, docstrings, and clean formatting."
)


def _split_thinking_and_response(data: dict) -> Tuple[str, str]:
    """Extract thinking trace and final response from an Ollama /api/generate payload."""
    thinking = (data.get("thinking") or "").strip()
    response_text = (data.get("response") or "").strip()

    if not thinking and "<think>" in response_text:
        match = re.search(r"<think>(.*?)</think>(.*)", response_text, flags=re.DOTALL)
        if match:
            thinking = match.group(1).strip()
            response_text = match.group(2).strip()

    return thinking, response_text


def generate_response(
    prompt: str,
    enable_thinking: bool = True,
    temperature: float = 0.2,
) -> Tuple[str, str]:
    """Send a prompt to the local Ollama thinking model and return (thinking, response)."""
    if not prompt or not prompt.strip():
        return "", "Please enter a prompt."

    payload = {
        "model": MODEL_NAME,
        "system": SYSTEM_PROMPT,
        "prompt": prompt.strip(),
        "stream": False,
        "think": enable_thinking,
        "options": {
            "num_ctx": 8192,
            "num_predict": 2048,
            "temperature": float(temperature),
        },
    }

    try:
        res = requests.post(LOCAL_OLLAMA_ENDPOINT, json=payload, timeout=300)
        res.raise_for_status()
        data = res.json()
        thinking, response_text = _split_thinking_and_response(data)
        if not thinking and not enable_thinking:
            thinking = "(Thinking mode disabled)"
        elif not thinking:
            thinking = "(No separate thinking trace returned)"
        return thinking, response_text or "No response returned by model."
    except requests.exceptions.ConnectionError:
        return (
            "",
            f"Connection error: could not reach Ollama at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is running locally (`ollama serve`).",
        )
    except requests.exceptions.HTTPError as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        return "", f"Ollama HTTP error: {detail}"
    except Exception as exc:
        return "", f"An unexpected error occurred: {exc}"


gui = gr.Interface(
    fn=generate_response,
    inputs=[
        gr.Textbox(
            lines=4,
            label="Your Prompt",
            placeholder="Ask a reasoning question or request a Python function...",
        ),
        gr.Checkbox(
            value=True,
            label="Enable Thinking Mode",
            info="Allows the model to reason step-by-step before producing the final answer.",
        ),
        gr.Slider(
            minimum=0.0,
            maximum=1.0,
            value=0.2,
            step=0.1,
            label="Temperature",
        ),
    ],
    outputs=[
        gr.Textbox(lines=8, label="Thinking Process"),
        gr.Textbox(lines=12, label="Assistant Response"),
    ],
    examples=[
        [
            "Write a Python function `binary_search(arr: list[int], target: int) -> int` with a docstring and edge-case handling.",
            True,
            0.2,
        ],
        [
            "Explain the trade-offs between Q4_K_M and Q8_0 GGUF quantization for local LLMs.",
            True,
            0.3,
        ],
    ],
    title=f"Local Thinking AI Assistant ({MODEL_NAME})",
    description=(
        f"100% local AI assistant powered by Ollama (`{MODEL_NAME}`), FastAPI, and Gradio. "
        "No external API keys or cloud calls required."
    ),
)

app = FastAPI(title="Local Thinking AI Assistant API")


@app.get("/health")
def health_check() -> dict:
    """Basic health check endpoint."""
    return {"status": "ok", "model": MODEL_NAME, "ollama_endpoint": LOCAL_OLLAMA_ENDPOINT}


app = gr.mount_gradio_app(app, gui, path="/")
