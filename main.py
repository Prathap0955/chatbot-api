from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import os
import google.generativeai as genai
import logging

logger = logging.getLogger("uvicorn.error")

# Load env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("❌ GEMINI_API_KEY not found in .env file")

# Configure Gemini
genai.configure(api_key=api_key)

# Read allowed origins from .env (split by comma)
origins = os.getenv("ALLOWED_ORIGINS", "").split(",")

app = FastAPI()

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins if origins != [""] else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    text: str


@app.post("/chat")
async def chat(message: Message):
    if not message.text.strip():
        raise HTTPException(status_code=400, detail="Message text cannot be empty.")

    try:
        model = genai.GenerativeModel("gemini-2.5-pro")
        response = await model.generate_content_async(message.text)

        reply_text = getattr(response, "text", None)
        if not reply_text:
            raise HTTPException(status_code=500, detail="No response text from model.")

        return {"status": True, "reply": reply_text}

    except Exception as e:
        logger.exception("Error while processing chat")  # 👈 this prints full traceback
        raise HTTPException(status_code=500, detail=f"Chat request failed: {str(e)}")
