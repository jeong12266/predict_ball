"""
다음 구종 예측 서버와 화면

실행: python server.py  →  브라우저에서 http://127.0.0.1:8000
기본값으로는 이 컴퓨터에서만 접속할 수 있다. 배포할 때만 --host 0.0.0.0을 쓴다(Dockerfile).
"""
from __future__ import annotations

import argparse
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from clean import PITCH_TYPES
from predictor import TEAM_NAMES, TYPE_NAMES, Predictor, Situation

PitchType = Literal["FF", "SI", "FC", "SL", "CU", "CH", "FO"]
PaResult = Literal["none", "field_out", "strikeout", "single", "double", "triple", "home_run", "walk", "hit_by_pitch",
                   "double_play", "fielders_choice", "field_error", "sac_bunt", "sac_fly"]


class Thrown(BaseModel):
    type: PitchType
    result: Literal["B", "T", "S", "F", "H"]  # 볼, 루킹 스트라이크, 헛스윙, 파울, 타격


class PredictRequest(BaseModel):
    pitcher: str
    batter: str
    stand: Literal["L", "R"]
    inning: int = Field(ge=1, le=15)
    half: Literal["top", "bot"]
    outs: int = Field(ge=0, le=2)
    balls: int = Field(ge=0, le=3)
    strikes: int = Field(ge=0, le=2)
    bases: tuple[bool, bool, bool]
    pitcher_score: int = Field(0, ge=0, le=50)
    batter_score: int = Field(0, ge=0, le=50)
    order_position: int = Field(1, ge=1, le=9)
    prev_pa_result: PaResult = "none"
    pitches_before: int = Field(0, ge=0, le=200)
    thrown: list[Thrown] = Field(default_factory=list, max_length=200)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor.load()
    meta = app.state.predictor.meta
    app.state.options = app.state.predictor.players() | {
        "types": {t: TYPE_NAMES[t] for t in PITCH_TYPES}, "teams": TEAM_NAMES,
        "season": app.state.predictor.season, "trained_to": meta["trained_to"]}
    yield


STATIC = Path(__file__).parent / "static"
app = FastAPI(title="KBO 다음 구종 예측", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/options")
def options(request: Request) -> dict:
    return request.app.state.options


@app.post("/api/predict")
def predict(body: PredictRequest, request: Request) -> dict:
    values = body.model_dump()
    values["thrown"] = [(p.type, p.result) for p in body.thrown]
    try:
        return request.app.state.predictor.predict(Situation(**values))
    except KeyError as e:
        raise HTTPException(404, f"기록이 없는 선수입니다: {e.args[0]}") from e


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))  # 배포 서비스는 PORT로 번호를 알려 준다
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
