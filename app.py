import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load the model and tokenizer
model_name = "microsoft/phi-2"  # public free LLM
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Function to mimic OpenAI-style chat API
def chat_api(messages):
    """
    messages: list of {"role": "system/user/assistant", "content": str}
    returns: dict with 'reply' key
    """
    # Concatenate all messages into a single string prompt
    prompt = ""
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            prompt += f"[SYSTEM]: {content}\n"
        elif role == "user":
            prompt += f"[USER]: {content}\n"
        elif role == "assistant":
            prompt += f"[ASSISTANT]: {content}\n"

    # Encode and generate output
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=200)
    reply = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract only the assistant's last reply
    if "[ASSISTANT]:" in reply:
        reply = reply.split("[ASSISTANT]:")[-1].strip()

    return {"reply": reply}

# Gradio interface
def gradio_chat(user_message, history=[]):
    history.append({"role": "user", "content": user_message})
    response = chat_api(history)
    history.append({"role": "assistant", "content": response["reply"]})
    return response["reply"], history

demo = gr.ChatInterface(gradio_chat)

if __name__ == "__main__":
    demo.launch()
