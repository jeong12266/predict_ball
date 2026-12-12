"""
예측 서버 검사

  1) 실제 경기를 화면에 입력한 것처럼 재현해, 학습에 쓴 변수와 같은 값이 나오는지 비교한다.
  2) 서버가 정상 응답을 주고, 잘못된 입력은 거절하는지 확인한다.

사용 예: python check_server.py   (train_final.py를 먼저 실행)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from clean import KEY, PITCH_TYPES
from predictor import Predictor, Situation
from server import app

# 화면에서 받지 않아 평소 값으로 채우는 변수
ESTIMATED = ["prev_speed", "prev_break_angle", "prev_break_length", "prev_break_height", "prev_zone", "game_at_bat"]
DAYS = ["2025-06-15", "2026-05-05", "2026-10-12"]
PER_DAY = 40


def check_replay() -> None:
    full = Predictor.load()
    p = full.pitches
    stored = pd.read_parquet("data/processed/features.parquet").set_index(KEY)
    cols = [c for c in full.meta["columns"] if c not in ESTIMATED]
    rng = np.random.default_rng(0)
    for day in pd.to_datetime(DAYS):
        past = Predictor(p[p["game_date"] < day].reset_index(drop=True), full.model, full.meta)
        past.today = day
        games = p[(p["game_date"] == day) & p["is_target"] & p["stand"].notna()
                  & p["pitcher"].isin(past.rows_by_pitcher) & p["batter"].isin(past.rows_by_batter)]
        for _, r in games.iloc[rng.choice(len(games), PER_DAY, replace=False)].iterrows():
            same = p[(p["game_pk"] == r["game_pk"]) & (p["pitcher"] == r["pitcher"])].sort_values(KEY)
            before = same[(same["at_bat_number"] < r["at_bat_number"])
                          | ((same["at_bat_number"] == r["at_bat_number"]) & (same["pitch_number"] < r["pitch_number"]))]
            top = r["inning_topbot"] == "top"
            s = Situation(r["pitcher"], r["batter"], r["stand"], r["inning"], r["inning_topbot"], r["outs_when_up"],
                          r["balls"], r["strikes"], tuple(pd.notna(r[b]) for b in ("on_1b", "on_2b", "on_3b")),
                          r["home_score"] if top else r["away_score"], r["away_score"] if top else r["home_score"],
                          r["order_position"], r["prev_pa_result"], 0,
                          list(zip(before["pitch_type"], before["pitch_result"])))
            mine, want = past.features(s).iloc[0], stored.loc[tuple(r[KEY])]
            for c in cols:
                same_value = mine[c] == want[c] if isinstance(want[c], str) else \
                    np.isclose(float(mine[c]), float(want[c]), equal_nan=True)
                assert same_value, f"{tuple(r[KEY])} {c}: 서버 {mine[c]}, 학습 {want[c]}"
        print(f"통과: {day:%Y-%m-%d} 실제 투구 {PER_DAY}개, 변수 {len(cols)}개 일치")


def check_api() -> None:
    with TestClient(app) as client:
        assert "다음 구종" in client.get("/").text
        options = client.get("/api/options").json()
        body = {"pitcher": options["pitchers"][0]["id"], "batter": options["batters"][0]["id"], "stand": "R",
                "inning": 1, "half": "top", "outs": 0, "balls": 0, "strikes": 0, "bases": [False, False, False]}
        first = client.post("/api/predict", json=body)
        assert first.status_code == 200, first.text
        assert abs(sum(first.json()["probabilities"].values()) - 1) < 0.001
        after = client.post("/api/predict", json=body | {"thrown": [{"type": "SL", "result": "S"}] * 3, "strikes": 2}).json()
        assert after["pitch_count"] == 4 and after["probabilities"] != first.json()["probabilities"]
        for wrong, status in (({"balls": 4}, 422), ({"pitcher": "없는선수"}, 404),
                              ({"thrown": [{"type": "XX", "result": "B"}]}, 422)):
            assert client.post("/api/predict", json=body | wrong).status_code == status, wrong
        # 모든 투수가 오류 없이 예측되는지
        for q in options["pitchers"]:
            prob = client.post("/api/predict", json=body | {"pitcher": q["id"]}).json()["probabilities"]
            assert set(prob) == set(PITCH_TYPES)
        print(f"통과: 서버 응답, 잘못된 입력 거절, 투수 {len(options['pitchers'])}명 예측")


if __name__ == "__main__":
    check_replay()
    check_api()
