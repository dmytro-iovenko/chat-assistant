import gradio as gr
from transformers import pipeline

# ---------------------------
# 1. Load the LLM pipeline on CPU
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
# 3. chat_api(messages) function
# ---------------------------
def chat_api(messages):
    """Simulate an OpenAI-style /v1/chat/completions call."""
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

    # Generate model output (shorter + deterministic = faster on CPU)
    output = llm_pipeline(
        prompt,
        max_new_tokens=80,
        do_sample=False,  # greedy decoding for speed
        top_p=None,
        repetition_penalty=1.1,
        pad_token_id=llm_pipeline.tokenizer.eos_token_id,
    )

    response_text = output[0]["generated_text"][len(prompt):].strip()

    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response_text},
                "finish_reason": "stop",
            }
        ],
    }

# ---------------------------
# 4. Adapter function for ChatInterface (Gradio >= 4.x)
# ---------------------------
def chat_interface_fn(user_message, history):
    """
    user_message: str (latest user input)
    history: list of dicts [{"role": "user"/"assistant", "content": "..."}]
    returns: (assistant_message_dict, updated_history)
    """
    if history is None:
        history = []

    # Build messages list for chat_api
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    # Generate reply
    result = chat_api(messages)
    reply = result["choices"][0]["message"]["content"]

    # Update conversation history
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": reply})

    return {"role": "assistant", "content": reply}, history

# ---------------------------
# 5. Launch Gradio ChatInterface
# ---------------------------
demo = gr.ChatInterface(
    fn=chat_interface_fn,
    title="🧮 Math Tutor Chat",
    description=(
        "Chat with a patient math tutor powered by "
        "`microsoft/phi-2` running on free CPU."
    ),
    type="messages",  # ✅ use new message format (dicts, not tuples)
)

if __name__ == "__main__":
    demo.launch()
