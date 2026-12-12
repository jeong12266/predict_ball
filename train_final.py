"""
7단계: 예측 서버에서 쓸 최종 모델 학습

입력: data/processed/features.parquet
출력: models/pitch_model.txt   LightGBM 모델
      models/meta.json         문자 변수의 범주, 변수 순서, 학습 기간

pooled_model.py에서 고른 설정으로 2026년까지의 모든 기록을 학습한다.
평가에 쓸 기록을 남기지 않으므로 이 모델의 정확도는 따로 잴 수 없다.
예상 성능은 pooled_model.py의 2026년 평가 결과를 참고한다.

사용 예: python train_final.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pooled_model import TEXT, columns_for, log, make_inputs, train_lgbm

CONFIG = {"num_leaves": 63, "pitcher_id": False}  # 2025년 검증으로 고른 설정 (results/pooled_tuning.csv)
ROUNDS = 288


def main() -> None:
    df = pd.read_parquet(Path("data/processed/features.parquet"))
    x, y = make_inputs(df)
    log(f"학습 시작: {len(df):,}구")
    model = train_lgbm(x, y, np.ones(len(df), dtype=bool), CONFIG, ROUNDS)
    out = Path("models")
    out.mkdir(exist_ok=True)
    (out / "pitch_model.txt").write_text(model.model_to_string(), encoding="utf-8")
    meta = {"columns": columns_for(x, CONFIG),
            "categories": {c: list(x[c].cat.categories) for c in TEXT},
            "trained_from": f"{df['game_date'].min():%Y-%m-%d}", "trained_to": f"{df['game_date'].max():%Y-%m-%d}",
            "pitches": len(df)}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"저장: {out / 'pitch_model.txt'}")


if __name__ == "__main__":
    main()
