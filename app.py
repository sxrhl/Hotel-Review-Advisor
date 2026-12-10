"""ReviewSense chat app: fine-tuned sentiment model + LLM issue detection and reply."""
from pathlib import Path

import gradio as gr
from transformers import pipeline

from src.llm_client import ask
from src.utils import extract_json

MODEL_ID = "sxrhl/reviewsense-distilbert-hotel-sentiment"
MAX_LEN = 256     # same limit as in training

classifier = pipeline("text-classification", model=MODEL_ID)
PROMPT = Path("prompts/C1.txt").read_text()


def respond(message: str, history: list) -> str:
    """Classify the guest message, then ask the LLM for the main issue and a polite reply."""
    result = classifier(message, truncation=True, max_length=MAX_LEN)[0]
    prompt = (PROMPT.replace("{message}", message)
                    .replace("{label}", result["label"])
                    .replace("{confidence}", f"{result['score']:.2f}"))
    answer = extract_json(ask(prompt))
    if not answer:                 # the LLM did not return valid JSON
        return "Sorry, I couldn't process that message. Please try again."
    return (f"{answer.get('reply', '')}\n\n"
            f"*(sentiment: {result['label']}, issue: {answer.get('issue', 'none')})*")


# Light-blue line under the title and light-blue guest messages (Gradio's accent colour, scoped to the chat)
CSS = """
#header { overflow: visible !important; }   /* let the line extend past the page margins */
#header h1 { text-align: center; padding-bottom: 8px; position: relative; }
#header h1::after {                     /* full-width line from the left edge of the screen to the right */
    content: ""; position: absolute; bottom: 0; left: 50%; width: 100vw;
    transform: translateX(-50%); border-bottom: 1px solid #A7D3F5;
}
body { overflow-x: hidden; }            /* the 100vw line must not cause a sideways scrollbar */
#msgbox textarea { min-height: 90px; }  /* taller message box; Enter still sends */
#chatbot { --color-accent-soft: #E3F2FD; --border-color-accent-subdued: #A7D3F5; }
"""

with gr.Blocks(title="ReviewSense", fill_height=True) as demo:
    gr.Markdown("# ReviewSense\nHotel guest feedback assistant · student AI demo, not affiliated with any hotel",
                elem_id="header")
    gr.ChatInterface(
        fn=respond,
        chatbot=gr.Chatbot(elem_id="chatbot", scale=1),
        textbox=gr.Textbox(elem_id="msgbox", placeholder="Give us feedback here!", submit_btn=True, scale=7, autofocus=True),
        examples=[
            "The bathroom was dirty when we arrived and nobody came to clean it",
            "The room smelled of smoke and the AC didn't work all night",
            "Great, a 'sea view' room that faces the parking lot. Amazing.",
            "Is breakfast included in the room rate?",
            "Lovely stay, quiet room and very friendly staff, thank you!",
        ],
    )

if __name__ == "__main__":
    demo.launch(css=CSS)
