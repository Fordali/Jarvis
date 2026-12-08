import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI

BASE = Path(__file__).parent
app = FastAPI(title="JARVIS Android")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

class ChatBody(BaseModel):
    message: str
    history: list[dict] = []

@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")

@app.get("/manifest.webmanifest")
def manifest():
    return FileResponse(BASE / "static" / "manifest.webmanifest", media_type="application/manifest+json")

@app.get("/health")
def health():
    return {"ok": True, "app": "JARVIS Android"}

@app.post("/api/chat")
def chat(body: ChatBody):
    if not API_KEY:
        raise HTTPException(503, "Sunucuda OPENAI_API_KEY ayarlanmamış.")
    if not body.message.strip():
        raise HTTPException(400, "Mesaj boş olamaz.")
    try:
        client = OpenAI(api_key=API_KEY)
        messages = [{
            "role": "system",
            "content": (
                "Sen JARVIS adında Türkçe konuşan, sakin, nazik ve zeki bir kişisel asistansın. "
                "Daima Türkçe cevap ver. Açık, güvenli ve yaşa uygun ol. Bilmediğin bilgiyi uydurma. "
                "Telefonun ayarlarını değiştirdiğini, uygulama açtığını veya cihaz üzerinde işlem yaptığını "
                "iddia etme; bu sürüm yalnızca sohbet eder. Kişisel bilgi, şifre veya API anahtarı isteme."
            )
        }]
        for item in body.history[-10:]:
            role = item.get("role")
            content = item.get("content", "")
            if role in ("user", "assistant") and isinstance(content, str):
                messages.append({"role": role, "content": content[:4000]})
        messages.append({"role": "user", "content": body.message[:4000]})
        result = client.chat.completions.create(model=MODEL, messages=messages)
        return {"reply": result.choices[0].message.content or "Şu anda yanıt oluşturamadım."}
    except Exception:
        raise HTTPException(502, "Yapay zekâ servisine ulaşılamadı. Sunucu ayarlarını kontrol et.")
