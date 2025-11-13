import gradio as gr
from transformers import pipeline

# ---------------------------
# 1. Load the LLM pipeline on CPU
# ---------------------------
llm_pipeline = pipeline("text-generation", model="microsoft/phi-2", device=-1)

# ---------------------------
# 2. Define chat_api(messages)
# ---------------------------
def chat_api(messages):
    # Concatenate messages into a single prompt
    prompt = ""
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "system":
            prompt += f"System: {content}\n"
        elif role == "user":
            prompt += f"User: {content}\n"
        elif role == "assistant":
            prompt += f"Assistant: {content}\n"
    
    # Generate response using the pipeline
    output = llm_pipeline(prompt, max_new_tokens=256, do_sample=True, temperature=0.7)
    response_text = output[0]["generated_text"][len(prompt):].strip()  # Remove prompt from generated text

    # Return dictionary in OpenAI style
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response_text},
                "finish_reason": "stop"
            }
        ]
    }

# ---------------------------
# 3. Define Gradio chat function for multi-turn conversation
# ---------------------------
SYSTEM_PROMPT = (
    "You are a helpful and patient math tutor. "
    "Explain math problems step by step in simple language, "
    "and guide the user to understand concepts rather than just giving answers."
)

def gradio_chat(user_input, chat_history):
    """
    user_input: str, text typed by the user
    chat_history: list of tuples [(user, assistant), ...] for Gradio display
    """
    # Build message list for API
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for u, a in chat_history:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": a})
    
    # Append current user input
    messages.append({"role": "user", "content": user_input})
    
    # Get AI response
    result = chat_api(messages)
    reply = result["choices"][0]["message"]["content"]
    
    # Update chat history
    chat_history.append((user_input, reply))
    
    return chat_history, chat_history

# ---------------------------
# 4. Gradio UI
# ---------------------------
with gr.Blocks() as demo:
    gr.Markdown("## Math Tutor Chat with `microsoft/phi-2` (CPU)")

    chatbot = gr.Chatbot()
    msg = gr.Textbox(label="Your question", placeholder="Ask a math question...")
    clear = gr.Button("Clear Chat")

    # Event handling
    msg.submit(gradio_chat, inputs=[msg, chatbot], outputs=[chatbot, chatbot])
    clear.click(lambda: [], None, chatbot)

demo.launch()
