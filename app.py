from transformers import pipeline
import gradio as gr

MODEL_NAME = "google/flan-t5-small"
generator = pipeline("text2text-generation", model=MODEL_NAME)

print("LLM loaded!")

def chat_api(messages):
    """
    Build an instruction-style prompt and return a model response.
    Works with Flan-T5 and other seq2seq instruct models.
    """
    # Use only the last user message as the instruction
    # plus a system reminder to stay helpful
    system_prompt = "You are a helpful, concise assistant."
    user_prompt = messages[-1]["content"]

    prompt = f"{system_prompt}\n\nQuestion: {user_prompt}\nAnswer:"

    outputs = generator(prompt, max_new_tokens=128, temperature=0.7)
    reply = outputs[0]["generated_text"].strip()

    return {"choices": [{"message": {"role": "assistant", "content": reply}}]}


def respond(message, history):
    # Convert chat history to OpenAI-style message list
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    for user, bot in history:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": bot})
    messages.append({"role": "user", "content": message})

    response = chat_api(messages)
    return response["choices"][0]["message"]["content"]


chat_ui = gr.ChatInterface(
    fn=respond,
    title="Flan-T5 Small Assistant",
    description="Lightweight instruction-tuned model that can answer questions and follow simple instructions.",
)

if __name__ == "__main__":
    chat_ui.launch()
