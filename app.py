import gradio as gr
from transformers import pipeline

# ---------------------------
# 1. Load the LLM pipeline on CPU
# ---------------------------
# "text-generation" is the task; device=-1 forces CPU usage
llm_pipeline = pipeline("text-generation", model="microsoft/phi-2", device=-1)

# ---------------------------
# 2. Define chat_api(messages)
# ---------------------------
# messages: list of dicts like [{"role": "system", "content": "..."},
#                               {"role": "user", "content": "..."}, ...]
def chat_api(messages):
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
    
    # Generate response using the pipeline
    output = llm_pipeline(prompt, max_new_tokens=256, do_sample=True, temperature=0.7)
    response_text = output[0]["generated_text"][len(prompt):].strip()  # Remove prompt from generated text

    # Return dictionary in OpenAI style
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
# 3. Gradio UI
# ---------------------------
def gradio_chat(user_input, chat_history=[]):
    messages = [{"role": "user", "content": user_input}]
    result = chat_api(messages)
    reply = result["choices"][0]["message"]["content"]
    chat_history.append((user_input, reply))
    return chat_history, chat_history

demo = gr
