import gradio as gr
from backend import backend_processor

def handle_upload(files):
    """Connects UI upload to backend processing."""
    if not files:
        return "Please select a file."
    return backend_processor.process_files(files)

import traceback  # Add this import at the top if missing

def handle_chat(message, history):
    """Connects UI chat to backend agent with error handling."""
    try:
        response = backend_processor.run_agent(message)
        return response
    except Exception as e:
        # This prints the full error to your terminal so you can copy it
        traceback.print_exc()
        # This shows the error in the chat window
        return f"⚠️ System Error: {str(e)}"
    response = backend_processor.run_agent(message)
    return response

# Custom CSS for a cleaner look
custom_css = """
#chatbot {min_height: 500px;}
"""

# We define the Blocks structure
with gr.Blocks(title="DocuAgent AI", theme=gr.themes.Soft(), css=custom_css) as demo:
    gr.Markdown("# 🤖 Intelligent Document Analysis Agent")
    gr.Markdown("### Powered by LangGraph, Groq, and RAG")
    
    with gr.Row():
        # Left Column: Configuration & Upload
        with gr.Column(scale=1, variant="panel"):
            gr.Markdown("### 1. Upload Documents")
            file_upload = gr.File(
                file_count="multiple",
                file_types=[".pdf", ".docx", ".csv"],
                label="Select Files"
            )
            upload_btn = gr.Button("📂 Process Documents", variant="primary")
            upload_status = gr.Textbox(label="System Status", interactive=False)
            
            gr.Markdown("---")
            gr.Markdown("**Supported Formats:** PDF, DOCX, CSV")

        # Right Column: Chat Interface
        with gr.Column(scale=2):
            gr.Markdown("### 2. Chat with your Data")
            
            # Create the Chatbot component explicitly
            chatbot = gr.Chatbot(elem_id="chatbot")
            
            # Standard ChatInterface configuration for Gradio 3.x/4.x
            chat_interface = gr.ChatInterface(
                fn=handle_chat,
                chatbot=chatbot,
                examples=[
                    "Summarize the key points of this document.",
                    "What financial data is mentioned?",
                    "List all dates found in the text."
                ]
            )

    # Event Listeners
    upload_btn.click(
        fn=handle_upload,
        inputs=file_upload,
        outputs=upload_status
    )

if __name__ == "__main__":
    print("Starting Gradio Server...")
    demo.launch()