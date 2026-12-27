from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    pipeline
)

app = FastAPI(title="AI Maths Lab API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# DistilBERT sentiment classifier
classifier = pipeline(
    task="text-classification",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)


class TextInput(BaseModel):
    text: str


@app.post("/api/classify")
def classify(item: TextInput):
    result = classifier(item.text)[0]

    return {
        "input": item.text,
        "label": result["label"],
        "confidence": result["score"],
    }


# GPT-2 text generator
gpt_tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
gpt_model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
gpt_model.eval()


class GenerateInput(BaseModel):
    prompt: str
    max_new_tokens: int = 25
    temperature: float = 0.8
    top_p: float = 0.9


@app.post("/api/generate")
def generate_text(item: GenerateInput):
    if not item.prompt.strip():
        return {"error": "Prompt cannot be empty"}

    # Keep phone-friendly limits
    max_new_tokens = max(1, min(item.max_new_tokens, 50))

    inputs = gpt_tokenizer(item.prompt, return_tensors="pt")

    with torch.no_grad():
        output = gpt_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=item.temperature,
            top_p=item.top_p,
            pad_token_id=gpt_tokenizer.eos_token_id,
        )

    generated_text = gpt_tokenizer.decode(
        output[0],
        skip_special_tokens=True,
    )

    return {
        "prompt": item.prompt,
        "output": generated_text,
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}


# Serve the production Vite build.
# Build first: cd ../frontend && npm run build
app.mount(
    "/",
    StaticFiles(directory="../frontend/dist", html=True),
    name="frontend",
)
