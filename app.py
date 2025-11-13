from transformers import pipeline

# Step 1: Load a small public LLM using the pipeline API
# We'll use text-generation as the pipeline for chat
chat_model = pipeline(
    "text-generation",
    model="microsoft/phi-2",
    device=-1  # CPU; change to 0 for GPU if available
)

# Step 2: Define the chat_api function
def chat_api(messages):
    """
    messages: List[Dict] with 'role' and 'content', e.g.,
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ]
    Returns:
        Dict with the model's response: {"response": "..."}
    """
    # Concatenate messages into a single prompt
    prompt = ""
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        prompt += f"{role}: {content}\n"
    prompt += "assistant:"

    # Generate response from model
    output = chat_model(prompt, max_length=512, do_sample=True, temperature=0.7)

    # Extract the generated text
    # pipeline returns a list of dicts: [{"generated_text": "..."}]
    generated_text = output[0]["generated_text"]

    # Optionally remove the prompt from the generated text
    response = generated_text[len(prompt):].strip()

    return {"response": response}


# Example usage
if __name__ == "__main__":
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello! How are you?"}
    ]
    result = chat_api(messages)
    print(result)
