from transformers import pipeline
import gradio as gr

MODEL_NAME = "google/flan-t5-small"  # small, public, CPU-friendly

# Load model normally for CPU
generator = pipeline("text-generation", model=MODEL_NAME)

print("LLM loaded!")

def chat_api(messages):
    prompt = "".join(f"{m['role']}: {m['content']}\n" for m in messages) + "assistant:"
    outputs = generator(prompt, max_new_tokens=256, temperature=0.7, do_sample=True)
    reply = outputs[0]["generated_text"].split("assistant:")[-1].strip()
    return {"choices": [{"message": {"role": "assistant", "content": reply}}]}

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
    title="Tiny Chatbot (DistilGPT2)",
    description="A minimal multi-turn chat demo powered by Hugging Face Transformers."
)

if __name__ == "__main__":
    chat_ui.launch()
