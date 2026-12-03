"""REST API для анализа ЭКГ по варианту 24."""

from pathlib import Path
from typing import Literal

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import DEFAULT_FS_HZ, HIGH_CUT_HZ, MAX_UPLOAD_BYTES
from signal_processor import process_biosignal

app = FastAPI(title="Анализ ЭКГ", version="1.0", description="Вариант 24")


class Features(BaseModel):
    mean_hr_bpm: float | None
    mean_r_amplitude: float | None


class Analysis(BaseModel):
    status: Literal["success"]
    fs: float
    raw_signal: list[float]
    filtered_signal: list[float]
    detected_events: list[int]
    calculated_features: Features


class Error(BaseModel):
    status: Literal["error"]
    detail: str


def error_response(code: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=code, content={"status": "error", "detail": detail})


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    messages = [f"{e['loc'][-1]} — {e['msg']}" for e in exc.errors()]
    return error_response(422, ". ".join(messages))


if __name__ == "__main__":
    print("Интерфейс загрузки ЭКГ: http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000)
