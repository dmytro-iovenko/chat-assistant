from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import uvicorn
import time
import os

app = FastAPI(title="Mini OpenAI-Compatible Chat API")

# --- Load model ---
MODEL_NAME = os.getenv("MODEL_NAME", "distilgpt2")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# --- Request / Response Schemas ---
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: int | None = 100
    temperature: float | None = 0.7

@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    """Mimic OpenAI's /v1/chat/completions endpoint."""
    # Concatenate all messages
    prompt = ""
    for m in req.messages:
        prompt += f"{m['role']}: {m['content']}\n"
    prompt += "assistant:"

    # Generate
    inputs = tokenizer(prompt, return_tensors="pt")
    output_ids = model.generate(
        **inputs,
        max_new_tokens=req.max_tokens,
        temperature=req.temperature,
        pad_token_id=tokenizer.eos_token_id
    )
    response_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    # Extract only the assistant's reply
    reply = response_text.split("assistant:")[-1].strip()

    # --- Format like OpenAI ---
    now = int(time.time())
    return JSONResponse({
        "id": f"chatcmpl-{int(now)}",
        "object": "chat.completion",
        "created": now,
        "model": req.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": reply},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": len(inputs["input_ids"][0]),
            "completion_tokens": len(output_ids[0]) - len(inputs["input_ids"][0]),
            "total_tokens": len(output_ids[0])
        }
    })

@app.get("/")
async def root():
    return {"message": "Hello from your FastAPI Space!"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
