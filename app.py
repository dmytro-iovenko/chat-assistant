# app.py
import gradio as gr
from transformers import pipeline

# -----------------------------
# Step 1: Load the LLM
# -----------------------------
chat_model = pipeline(
    "text-generation",
    model="microsoft/phi-2",
    device=-1  # CPU (-1), change to 0 for GPU if available
)

# -----------------------------
# Step 2: Define the chat_api function
# -----------------------------
def chat_api(messages):
    """
    messages: List[Dict] with 'role' and 'content', e.g.,
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ]
    Returns:
        Dict with the model's response: {"response": "..."}
    """
    # Concatenate messages into a single prompt
    prompt = ""
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        prompt += f"{role}: {content}\n"
    prompt += "assistant:"

    # Generate response from model
    output = chat_model(prompt, max_length=512, do_sample=True, temperature=0.7)

    # Extract the generated text
    generated_text = output[0]["generated_text"]

    # Remove the prompt from the generated text
    response = generated_text[len(prompt):].strip()

    return {"response": response}

# -----------------------------
# Step 3: Define Gradio multi-turn chat function
# -----------------------------
def gradio_chat(user_message, history):
    """
    user_message: str input from user
    history: list of (user, bot) tuples representing previous turns
    """
    # Build messages list for chat_api
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    for user_turn, bot_turn in history:
        messages.append({"role": "user", "content": user_turn})
        messages.append({"role": "assistant", "content": bot_turn})
    messages.append({"role": "user", "content": user_message})

    # Get AI response
    result = chat_api(messages)
    bot_reply = result["response"]

    # Update history
    history.append((user_message, bot_reply))
    return history, history

# -----------------------------
# Step 4: Create Gradio interface
# -----------------------------
with gr.Blocks() as demo:
    gr.Markdown("## 💬 Chat with the small LLM (microsoft/phi-2)")
    chatbot = gr.Chatbot()
    msg = gr.Textbox(label="Your message")
    clear = gr.Button("Clear")

    msg.submit(gradio_chat, [msg, chatbot], [chatbot, chatbot])
    clear.click(lambda: [], None, chatbot)

# -----------------------------
# Step 5: Launch app
# -----------------------------
if __name__ == "__main__":
    demo.launch()
