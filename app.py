from transformers import pipeline
import gradio as gr

# --- Load a small instruction-tuned model ---
MODEL_NAME = "distilgpt2"  # small, public, CPU-friendly
generator = pipeline(
    "text-generation",
    model=MODEL_NAME,
    torch_dtype="auto",
    device_map="auto"
)

print("LLM loaded!")

# --- Chat API function ---
def chat_api(messages):
    """
    messages: list of dicts like [{"role": "user", "content": "Hello"}]
    returns: dict with OpenAI-style {"choices": [{"message": {"content": ...}}]}
    """
    prompt = ""
    for m in messages:
        prompt += f"{m['role']}: {m['content']}\n"
    prompt += "assistant:"

    outputs = generator(
        prompt,
        max_new_tokens=256,
        temperature=0.7,
        do_sample=True
    )
    reply = outputs[0]["generated_text"].split("assistant:")[-1].strip()

    return {
        "choices": [
            {"message": {"role": "assistant", "content": reply}}
        ]
    }

# --- Gradio ChatInterface wrapper ---
def respond(message, history):
    """
    Gradio passes:
      - message: the user's latest input
      - history: a list of [user, assistant] message pairs
    We'll rebuild an OpenAI-style message list and call chat_api().
    """
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    for user, bot in history:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": bot})
    messages.append({"role": "user", "content": message})

    response = chat_api(messages)
    reply = response["choices"][0]["message"]["content"]
    return reply

# --- Launch Gradio ChatInterface ---
chat_ui = gr.ChatInterface(
    fn=respond,
    title="Tiny Chatbot (DistilGPT2)",
    description="A minimal multi-turn chat demo powered by Hugging Face Transformers."
)

if __name__ == "__main__":
    chat_ui.launch()
