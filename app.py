import gradio as gr
from transformers import pipeline

# ---------------------------
# 1. Load the LLM pipeline on CPU
# ---------------------------
llm_pipeline = pipeline("text-generation", model="microsoft/phi-2", device=-1)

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
    
    # output = llm_pipeline(prompt, max_new_tokens=256, temperature=0.7, top_p=0.9, repetition_penalty=1.1, do_sample=True, pad_token_id=llm_pipeline.tokenizer.eos_token_id)
    output = llm_pipeline(
        prompt,
        max_new_tokens=80,         # ⏩ shorter generations = faster
        do_sample=False,           # ⏩ greedy decoding = faster
        temperature=0.0,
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
                "finish_reason": "stop"
            }
        ]
    }

# ---------------------------
# 4. Adapter function for ChatInterface
# ---------------------------
# Gradio ChatInterface expects: fn(user_message, history) -> reply, history
def chat_interface_fn(user_message, history):
    """
    user_message: str, latest message from user
    history: list of tuples [(user, assistant), ...]
    """
    # Build messages list for chat_api
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for u, a in history:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": a})
    
    messages.append({"role": "user", "content": user_message})
    
    # Get AI response
    result = chat_api(messages)
    reply = result["choices"][0]["message"]["content"]
    
    # Update history
    history.append((user_message, reply))
    
    return reply, history

# ---------------------------
# 5. Launch Gradio ChatInterface
# ---------------------------
demo = gr.ChatInterface(
    fn=chat_interface_fn,
    title="Math Tutor Chat",
    description="Chat with a patient math tutor powered by microsoft/phi-2 (CPU)."
)

demo.launch()
