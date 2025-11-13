import gradio as gr
from transformers import pipeline

# ---------------------------
# 1. Load the LLM pipeline on CPU.
# ---------------------------
MODEL_NAME = "microsoft/phi-2"  # public, free, open
llm_pipeline = pipeline("text-generation", model=MODEL_NAME, device=-1)
print("LLM loaded!")

# ---------------------------
# 2. System prompt (math tutor)
# ---------------------------
SYSTEM_PROMPT = (
    "You are a helpful and patient math tutor. "
    "Explain math problems step by step in simple language, "
    "and guide the user to understand concepts rather than just giving answers."
)

# ---------------------------
# 3. chat_api(messages)
# ---------------------------
def chat_api(messages):
    """Simulate an OpenAI-style /v1/chat/completions call."""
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

    # Short, deterministic generation = faster on CPU
    output = llm_pipeline(
        prompt,
        max_new_tokens=80,
        do_sample=False,
        top_p=None,
        repetition_penalty=1.1,
        pad_token_id=llm_pipeline.tokenizer.eos_token_id,
    )

    response_text = output[0]["generated_text"][len(prompt):].strip()
    return {
        "choices": [
            {"message": {"role": "assistant", "content": response_text}}
        ]
    }

# ---------------------------
# 4. Adapter for ChatInterface (Gradio ≥4.x)
# ---------------------------
def chat_interface_fn(user_message, history):
    """
    user_message: str (latest user input)
    history: list of dicts [{"role": "user"/"assistant", "content": "..."}]
    returns: dict {"role": "assistant", "content": "..."}
    """
    if history is None:
        history = []

    # Compose message history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    # Generate assistant reply
    result = chat_api(messages)
    reply = result["choices"][0]["message"]["content"]

    # ✅ Return only the assistant message dict
    return {"role": "assistant", "content": reply}

# ---------------------------
# 5. Launch ChatInterface
# ---------------------------
demo = gr.ChatInterface(
    fn=chat_interface_fn,
    title="🧮 Math Tutor Chat",
    description="Chat with a patient math tutor powered by microsoft/phi-2 (CPU).",
    type="messages",  # new format, no tuples
)

if __name__ == "__main__":
    demo.launch()
