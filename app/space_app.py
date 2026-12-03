"""Hugging Face Space entry point (Gradio SDK) for the Cost-Aware LLM Gateway.

Serves the FastAPI gateway (/health, /chat, /costs, /docs) on port 7860, with a
small Gradio page at / so the Space has a home screen. Named space_app.py so it
does not clash with the gateway's own `app` package.
"""
import os

# Hugging Face turns on Gradio's server-side rendering, which starts a Node server
# that grabs port 7860 before our API can. This app doesn't need SSR, so switch it off.
os.environ["GRADIO_SSR_MODE"] = "false"

import gradio as gr
import uvicorn

# ZeroGPU Spaces expect at least one @spaces.GPU function. The gateway runs on CPU
# (the models run on Groq and Gemini), so this one only exists to satisfy that check.
try:
    import spaces

    @spaces.GPU
    def _gpu_check():
        return "ok"
except ImportError:  # running locally without the `spaces` package
    pass

from app.main import app as api  # the gateway's FastAPI app

with gr.Blocks(title="Cost-Aware LLM Gateway") as ui:
    gr.Markdown(
        "## Cost-Aware LLM Gateway\n"
        "Routes each prompt to the cheapest model that can handle it, falls back across "
        "Groq and Gemini, caches repeats, and enforces a daily budget. Try it on "
        "[anjalik112.github.io](https://anjalik112.github.io/#lab-gateway).\n\n"
        "- `POST /chat` with `{\"prompt\": \"...\"}`\n"
        "- `GET /costs` for the cost log, `GET /health`\n"
        "- Interactive API docs: [/docs](/docs)"
    )

app = gr.mount_gradio_app(api, ui, path="/", ssr_mode=False)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 7860)))
