import json
import os
import re
from typing import Iterator, Tuple

import gradio as gr
import requests
from fastapi import FastAPI

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
LOCAL_OLLAMA_ENDPOINT = f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate"
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "qwen3:4b")

SYSTEM_PROMPT = (
    "You are a helpful, accurate local AI assistant. "
    "Reason concisely and provide clear, well-structured answers. "
    "When writing code or functions, include type hints, docstrings, and clean formatting."
)


def _split_inline_think_tags(thinking: str, response_text: str) -> Tuple[str, str]:
    """Extract <think>...</think> blocks if a model emits inline thinking tags."""
    if not thinking and "<think>" in response_text:
        match = re.search(r"<think>(.*?)</think>(.*)", response_text, flags=re.DOTALL)
        if match:
            return match.group(1).strip(), match.group(2).strip()
        if "</think>" not in response_text:
            return response_text.replace("<think>", "").strip(), ""
    return thinking.strip(), response_text.strip()


def generate_response(
    prompt: str,
    enable_thinking: bool = True,
    temperature: float = 0.2,
) -> Iterator[Tuple[str, str]]:
    """Stream thinking trace and final response from the local Ollama model."""
    if not prompt or not prompt.strip():
        yield "", "Please enter a prompt."
        return

    payload = {
        "model": MODEL_NAME,
        "system": SYSTEM_PROMPT,
        "prompt": prompt.strip(),
        "stream": True,
        "think": enable_thinking,
        "keep_alive": "10m",
        "options": {
            "num_ctx": 4096,
            "num_predict": 1536,
            "temperature": float(temperature),
        },
    }

    thinking_acc = ""
    response_acc = ""

    try:
        with requests.post(
            LOCAL_OLLAMA_ENDPOINT,
            json=payload,
            stream=True,
            timeout=(10, 300),
        ) as res:
            res.raise_for_status()
            for raw_line in res.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                chunk = json.loads(raw_line)
                if chunk.get("error"):
                    yield thinking_acc.strip(), f"Ollama error: {chunk['error']}"
                    return
                thinking_acc += chunk.get("thinking") or ""
                response_acc += chunk.get("response") or ""
                thinking_out, response_out = _split_inline_think_tags(
                    thinking_acc, response_acc
                )
                if not thinking_out and not enable_thinking:
                    thinking_out = "(Thinking mode disabled)"
                yield thinking_out, response_out
                if chunk.get("done"):
                    break

        thinking_final, response_final = _split_inline_think_tags(
            thinking_acc, response_acc
        )
        if not thinking_final:
            thinking_final = (
                "(Thinking mode disabled)"
                if not enable_thinking
                else "(No separate thinking trace returned)"
            )
        yield thinking_final, response_final or "No response returned by model."
    except requests.exceptions.ConnectionError:
        yield (
            "",
            f"Connection error: could not reach Ollama at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is running locally (`ollama serve`).",
        )
    except requests.exceptions.HTTPError as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        yield "", f"Ollama HTTP error: {detail}"
    except Exception as exc:
        yield thinking_acc.strip(), f"An unexpected error occurred: {exc}"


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
