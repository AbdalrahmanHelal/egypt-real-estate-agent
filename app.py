"""
Gradio web UI for the hybrid agent.
Run: python app.py   ->  http://127.0.0.1:7862
"""
import os

import gradio as gr
import json
from agent import process_turn, SYSTEM_PROMPT
from pathlib import Path

# Ensure generated_charts directory exists
CHARTS_DIR = Path(__file__).parent / "generated_charts"
CHARTS_DIR.mkdir(exist_ok=True)

import re
import markdown as md_lib

def _md_to_html(text: str) -> str:
    """Convert markdown text to HTML, leaving existing HTML blocks untouched."""
    return md_lib.markdown(text, extensions=["tables", "fenced_code"])

async def chat_interaction(user_input, history, raw_messages):
    """
    Handles a single turn. 
    user_input: str
    history: list of (user_text, assistant_text) tuples for Gradio Chatbot (type='html')
    raw_messages: list of dicts (OpenAI strict message format including tool calls)
    """
    if not user_input.strip():
        yield history, raw_messages
        return

    # Initialize the system prompt if raw_messages is empty
    if not raw_messages:
        raw_messages.append({"role": "system", "content": SYSTEM_PROMPT})
    
    # Append user message and a placeholder for the assistant response
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": "💭 Thinking..."})
    yield history, raw_messages
    
    # Process the turn through the agent logic
    async for state in process_turn(user_input, raw_messages):
        # state is {"logs": list[str], "response": str, "done": bool, "charts": dict}
        
        logs = state["logs"]
        response_text = state['response']
        charts = state.get("charts", {})
        
        # Replace <chart id="chart_0" /> with actual HTML
        for match in re.finditer(r'<chart\s+id="([^"]+)"\s*/>', response_text):
            chart_id = match.group(1)
            if chart_id in charts:
                response_text = response_text.replace(match.group(0), charts[chart_id])
        
        # Convert any remaining markdown in the response to HTML
        # We split on HTML blocks so we don't double-convert them
        html_block_re = re.compile(r'(<(?:div|table|style|details|summary)[^>]*>.*?</(?:div|table|style|details|summary)>)', re.DOTALL)
        parts = html_block_re.split(response_text)
        converted_parts = []
        for i, part in enumerate(parts):
            if i % 2 == 0:  # Plain text / markdown part
                converted_parts.append(_md_to_html(part) if part.strip() else part)
            else:  # Already an HTML block — pass through unchanged
                converted_parts.append(part)
        response_html = "".join(converted_parts)
        
        # Build HTML log section
        if logs:
            log_lines = "".join(f"<p style='margin:4px 0; color:#374151;'>{line}</p>" for line in logs)
            log_html = f"""
<details open style="margin-bottom:16px; border:1px solid #e5e7eb; border-radius:8px; padding:10px;">
    <summary style="font-weight:600; cursor:pointer; color:#374151;">🛠️ System Activity Logs</summary>
    <div style="margin-top:8px; font-family:monospace; font-size:13px; background:#f9fafb; border-radius:6px; padding:10px;">
        {log_lines}
    </div>
</details>
<hr style="border:none; border-top:1px solid #e5e7eb; margin:12px 0;">
"""
            display_html = log_html + response_html
        else:
            display_html = response_html
        
        # Update the last message in history
        history[-1] = {"role": "assistant", "content": display_html}
        
        yield history, raw_messages


# --- UI Definition ---
# Using a customized theme to feel more premium and robust
custom_theme = gr.themes.Soft(
    primary_hue="indigo", 
    neutral_hue="slate"
)

with gr.Blocks(title="Real Estate AI") as demo:
    gr.Markdown(
        """
        <div style="text-align: center; max-width: 800px; margin: 0 auto; padding: 20px;">
            <h1>🏙️ Egyptian Real Estate Intelligence</h1>
            <p style="font-size: 16px; color: #666;">
                Hybrid AI Agent combining <b>GPT-4o-mini</b>, Semantic Search (<b>ChromaDB</b>), and Structured Market Data (<b>MCP Server</b>).
            </p>
        </div>
        """
    )
    
    # State tracking
    raw_messages_state = gr.State([])
    
    # Chat UI
    chatbot = gr.Chatbot(
        height=650,
        render_markdown=True,
        sanitize_html=False
    )
    
    with gr.Row():
        msg_input = gr.Textbox(
            label="Your Query",
            placeholder="e.g. 'Benchmark Rosetta Coast Group against its competitors in New Cairo'",
            scale=8,
            show_label=False,
            container=False
        )
        submit_btn = gr.Button("Send", variant="primary", scale=1)
        clear_btn = gr.Button("Clear Chat", scale=1)

    # Event Wiring
    submit_event_enter = msg_input.submit(
        fn=chat_interaction,
        inputs=[msg_input, chatbot, raw_messages_state],
        outputs=[chatbot, raw_messages_state]
    ).then(
        fn=lambda: "", 
        inputs=None, 
        outputs=[msg_input]
    )
    
    submit_event_click = submit_btn.click(
        fn=chat_interaction,
        inputs=[msg_input, chatbot, raw_messages_state],
        outputs=[chatbot, raw_messages_state]
    ).then(
        fn=lambda: "", 
        inputs=None, 
        outputs=[msg_input]
    )
    
    # Reset conversation
    clear_btn.click(
        lambda: ([], []), 
        inputs=None, 
        outputs=[chatbot, raw_messages_state], 
        queue=False
    )

if __name__ == "__main__":
    # Ensure Windows async compatibility
    import sys
    import asyncio
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    from fastapi.staticfiles import StaticFiles
    
    # Mount static files BEFORE launching
    if CHARTS_DIR.exists():
        demo.app.mount(
            "/generated_charts",
            StaticFiles(directory=str(CHARTS_DIR)),
            name="generated_charts"
        )
        print(f"✓ Static file serving configured: /generated_charts -> {CHARTS_DIR}")
    
    host = os.getenv("GRADIO_HOST", "127.0.0.1")   # set to 0.0.0.0 inside Docker
    port = int(os.getenv("GRADIO_PORT", "7862"))
    print(f"Launching AI Agent UI on http://{host}:{port} ...")
    demo.launch(
        theme=custom_theme,
        server_name=host,
        server_port=port,
        share=False,
        show_error=True,
    )
