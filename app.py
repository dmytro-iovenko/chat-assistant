from transformers import pipeline
import gradio as gr

# Use TinyLlama chat model (decoder-only)
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
generator = pipeline("text-generation", model=MODEL_NAME)
print("LLM loaded!")

# --- Chat API ---
def chat_api(messages):
    """
    messages: list of dicts like [{"role": "user", "content": "Hello"}]
    returns: dict with OpenAI-style {"choices": [{"message": {"content": ...}}]}
    """

    # Build a conversational prompt for a causal LM
    prompt = ""
    for m in messages:
        prompt += f"{m['role']}: {m['content']}\n"
    prompt += "assistant:"

    outputs = generator(
        prompt,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
        do_sample=True,
        pad_token_id=generator.tokenizer.eos_token_id,
    )

    # Extract only the new assistant text after the last "assistant:"
    full_text = outputs[0]["generated_text"]
    reply = full_text.split("assistant:")[-1].strip()

    return {"choices": [{"message": {"role": "assistant", "content": reply}}]}


# --- Gradio chat wrapper ---
def respond(message, history):
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    for user, bot in history:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": bot})
    messages.append({"role": "user", "content": message})

    response = chat_api(messages)
    return response["choices"][0]["message"]["content"]


chat_ui = gr.ChatInterface(
    fn=respond,
    title="TinyLlama Chatbot",
    description="A small, instruction-tuned conversational model running on CPU.",
)

if __name__ == "__main__":
    chat_ui.launch()
