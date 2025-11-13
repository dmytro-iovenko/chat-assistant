from transformers import pipeline
import gradio as gr

MODEL_NAME = "google/flan-t5-small"  # small, public, CPU-friendly

# Use text2text-generation for Flan models
generator = pipeline("text2text-generation", model=MODEL_NAME)

print("LLM loaded!")

def chat_api(messages):
    """
    Build a conversational-style prompt and get a response
    using a seq2seq (instruction) model like Flan-T5.
    """
    # Combine messages into a single instruction
    prompt = ""
    for m in messages:
        prompt += f"{m['role']}: {m['content']}\n"
    prompt += "assistant:"

    outputs = generator(prompt, max_new_tokens=128, temperature=0.7)
    reply = outputs[0]["generated_text"].strip()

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
    title="Flan-T5 Small Chat",
    description="Lightweight instruction-tuned model that can follow commands and answer questions."
)

if __name__ == "__main__":
    chat_ui.launch()
