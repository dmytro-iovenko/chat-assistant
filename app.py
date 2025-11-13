from transformers import pipeline

# --- Load a small instruction-tuned model ---
# You can replace with another instruct model if desired
MODEL_NAME = "mistralai/Mistral-7B-Instruct"  # example
# For CPU environments, you may use 'device_map="auto"' or comment it out if not supported
generator = pipeline(
    "text-generation",
    model=MODEL_NAME,
    torch_dtype="auto",
    device_map="auto"
)

print("LLM loaded!")

# --- Chat API function ---
def chat_api(messages):
    """
    messages: list of dicts like [{"role": "user", "content": "Hello"}]
    returns: dict with OpenAI-style {"choices": [{"message": {"content": ...}}]}
    """
    # Construct a simple chat-style prompt
    prompt = ""
    for m in messages:
        prompt += f"{m['role']}: {m['content']}\n"
    prompt += "assistant:"

    # Generate model output
    outputs = generator(
        prompt,
        max_new_tokens=256,
        temperature=0.7,
        do_sample=True
    )
    reply = outputs[0]["generated_text"].split("assistant:")[-1].strip()

    # Return OpenAI-style response
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": reply
                }
            }
        ]
    }


# --- Simple test call to verify the model works ---
if __name__ == "__main__":
    test_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello, who are you?"}
    ]

    print("Running test inference...")
    response = chat_api(test_messages)
    print("\n=== Model Output ===")
    print(response["choices"][0]["message"]["content"])

