import torch
from fastapi import FastAPI
from pydantic import BaseModel
from unsloth import FastLanguageModel

# -----------------------------
# Configuration
# -----------------------------

MODEL_PATH = "models/qwen2.5-3b-vedaz-merged"
MAX_SEQ_LENGTH = 2048

SYSTEM_PROMPT = """
You are Vedaz's AI Vedic Astrologer.

You provide compassionate, balanced and non-fatalistic guidance.

Rules:

- Never predict death.
- Never diagnose disease.
- Never guarantee jobs, marriage, visa or money.
- Encourage users to consult professionals for medical, legal and financial issues.
- Remedies are optional spiritual practices.
- Astrology provides tendencies, not certainty.
- Reply in the user's language.
"""

# -----------------------------
# Load Model
# -----------------------------

print("Loading model...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=False,
)

FastLanguageModel.for_inference(model)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Model Loaded Successfully!")

# -----------------------------
# FastAPI
# -----------------------------

app = FastAPI(
    title="Vedaz AI Astrologer",
    version="1.0.0",
)

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str

# -----------------------------
# Generate
# -----------------------------

def generate_response(prompt: str) -> str:

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(DEVICE)

    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=256,
        temperature=0.4,
        top_p=0.85,
        repetition_penalty=1.15,
        do_sample=True,
    )

    answer = tokenizer.decode(
        outputs[0][inputs.shape[1]:],
        skip_special_tokens=True,
    )

    return answer.strip()

# -----------------------------
# Routes
# -----------------------------

@app.get("/")
def root():
    return {
        "status": "running",
        "model": "Qwen2.5-3B Vedaz",
    }

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    response = generate_response(request.message)

    return ChatResponse(response=response)

# -----------------------------
# Run
# -----------------------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )