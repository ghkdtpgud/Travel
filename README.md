
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import errors
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env")

APP_TITLE = "Gemini 여행 플래너"
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
API_KEY = os.getenv("GEMINI_API_KEY")

SYSTEM_INSTRUCTION = """
너는 한국어로 답변하는 전문 여행 계획 어시스턴트다.
사용자의 여행 목적지, 기간, 인원, 예산, 선호도를 바탕으로
현실적인 여행 계획 초안을 작성한다.

실시간 검색이나 예약 API가 연결되어 있지 않으므로
가격, 영업시간, 예약 가능 여부를 사실처럼 단정하지 않는다.

날짜별 오전, 오후, 저녁 일정을 구성하고
이동 동선을 고려한다.
읽기 쉬운 한국어 Markdown으로 답변한다.
"""

app = FastAPI(title=APP_TITLE)

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)


class ChatMessage(BaseModel):
    role: Literal["user", "model"]
    text: str = Field(min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=6000)
    history: list[ChatMessage] = Field(default_factory=list)


@app.get("/")
async def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "api_key_configured": bool(API_KEY)
    }


@app.post("/api/chat")
async def chat(payload: ChatRequest):

    if not API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY가 설정되지 않았습니다. .env 파일을 확인하세요."
        )

    try:
        client = genai.Client(api_key=API_KEY)

        contents = [
            {
                "role": item.role,
                "parts": [{"text": item.text}]
            }
            for item in payload.history[-12:]
        ]

        contents.append({
            "role": "user",
            "parts": [{"text": payload.message}]
        })

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config={
                "system_instruction": SYSTEM_INSTRUCTION,
                "temperature": 0.7
            }
        )

        if not response.text:
            raise HTTPException(
                status_code=502,
                detail="Gemini에서 텍스트 응답을 받지 못했습니다."
            )

        return {
            "reply": response.text,
            "model": MODEL_NAME
        }

    except HTTPException:
        raise

    except errors.APIError as exc:
        code = getattr(exc, "code", "unknown")
        message = getattr(exc, "message", str(exc))

        raise HTTPException(
            status_code=502,
            detail=f"Gemini API 오류 (HTTP {code}): {message}"
        )

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini 연결 오류: {type(exc).__name__}. 인터넷 연결과 Python 패키지를 확인하세요."
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
