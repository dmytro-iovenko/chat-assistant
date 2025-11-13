import gradio as gr
from transformers import pipeline

# ---------------------------
# Step 1: Load a small public LLM
# ---------------------------
chat_model = pipeline(
    "text-generation",
    model="microsoft/phi-2-small",
    device=-1  # set to 0 if you have GPU, -1 for CPU
)

# ---------------------------
# Step 2: Define chat_api(messages)
# ---------------------------
def chat_api(messages):
    """
    messages: list of dicts like [{"role": "system/user/assistant", "content": "text"}]
    returns: dict in OpenAI chat completion style
    """
    # Combine messages into a single prompt
    prompt = ""
    for msg in messages:
        if msg["role"] == "system":
            prompt += f"System: {msg['content']}\n"
        elif msg["role"] == "user":
            prompt += f"User: {msg['content']}\n"
        elif msg["role"] == "assistant":
            prompt += f"Assistant: {msg['content']}\n"

    # Generate response
    output = chat_model(prompt, max_new_tokens=200, do_sample=True, temperature=0.7)
    text_response = output[0]["generated_text"][len(prompt):].strip()  # remove prompt

    return {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text_response},
                "finish_reason": "stop"
            }
        ]
    }

# ---------------------------
# Step 3: Define Gradio ChatInterface function
# ---------------------------
def gradio_chat(user_input, history=[]):
    """
    user_input: str from Gradio chat box
    history: list of message dicts
    Returns: assistant reply and updated history
    """
    # Add user message
    history.append({"role": "user", "content": user_input})

    # Call our chat_api function
    response = chat_api(history)
    reply = response["choices"][0]["message"]["content"]

    # Add assistant message to history
    history.append({"role": "assistant", "content": reply})

    return reply, history

# ---------------------------
# Step 4: Launch Gradio ChatInterface
# ---------------------------
demo = gr.ChatInterface(
    fn=gradio_chat,
    title="Phi-2 Small Chat",
    description="A small chat model using microsoft/phi-2-small via transformers pipeline."
)

if __name__ == "__main__":
    demo.launch()
