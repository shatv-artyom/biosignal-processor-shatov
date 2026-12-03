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

app = FastAPI(title="Анализ ЭКГ", version="1.0", description="Шатова Артема вариант 24")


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


def parse_column(contents: bytes, column: int) -> list[float]:
    """Читает числовую таблицу UTF-8 и выбирает одно отведение."""
    data = []
    width = None
    for number, line in enumerate(contents.decode("utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        separator = ";" if ";" in line else "," if "," in line else None
        fields = line.split(separator)
        if width is None:
            width = len(fields)
            if column >= width:
                raise ValueError(f"В файле {width} столбцов, нумерация начинается с нуля.")
        if len(fields) != width:
            raise ValueError(f"В строке {number} изменилось число столбцов.")
        try:
            values = [float(field) for field in fields]
        except ValueError as exc:
            raise ValueError(f"Строка {number} содержит пропуск или нечисловое значение.") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"В строке {number} встретилось неконечное число.")
        data.append(values[column])
    return data


@app.post("/analyze", summary="Обработать запись ЭКГ", response_model=Analysis,
          responses={code: {"model": Error} for code in (400, 413, 422)})
def analyze(
    file: UploadFile = File(..., description="Числовая таблица TXT или CSV без заголовка"),
    fs: float = Query(DEFAULT_FS_HZ, gt=2 * HIGH_CUT_HZ, description="Частота дискретизации, Гц"),
    column: int = Query(0, ge=0, description="Индекс столбца с ЭКГ, начиная с нуля"),
):
    if Path(file.filename or "").suffix.lower() not in {".txt", ".csv"}:
        return error_response(400, "Загрузите файл .txt или .csv.")
    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        return error_response(413, "Файл превышает 8 МиБ.")
    try:
        raw = parse_column(contents, column)
        result = process_biosignal(raw, fs)
    except UnicodeDecodeError:
        return error_response(400, "Сохраните файл в кодировке UTF-8.")
    except ValueError as exc:
        return error_response(400, str(exc))
    return {"status": "success", "fs": fs, **result}


if __name__ == "__main__":
    print("Интерфейс загрузки ЭКГ: http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000)

