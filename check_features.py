"""
3단계: 변수에 미래 정보가 섞이지 않았는지 검사

  1) 어떤 날짜 이후의 투구 내용을 뒤섞어도 그날까지의 변수는 바뀌지 않아야 한다.
  2) 현재 공의 내용을 바꿔도 그 공의 변수는 바뀌지 않아야 한다.
  3) 무작위로 고른 투구의 값을 단순한 방법으로 다시 계산해 비교한다.

사용 예: python check_features.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from clean import KEY, PITCH_TYPES
from features import build_features, feature_columns

# 공을 던진 뒤에야 알 수 있는 값
AFTER_PITCH = ["pitch_type", "pitch_result", "release_speed_kmh", "plate_x", "plate_z",
               "vx0", "vy0", "vz0", "ax", "ay", "az"]


def assert_same(a: pd.DataFrame, b: pd.DataFrame, name: str) -> None:
    cols = feature_columns(a)
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True),
                                  check_exact=False, atol=1e-9, obj=name)
    print(f"통과: {name} ({len(a):,}구)")


def check_future(p: pd.DataFrame, base: pd.DataFrame, rng) -> None:
    cutoff = pd.Timestamp("2025-06-30")
    future = np.flatnonzero(p["game_date"] > cutoff)
    changed = p.copy()
    changed.loc[future, AFTER_PITCH] = p.loc[rng.permutation(future), AFTER_PITCH].to_numpy()
    new = build_features(changed)
    assert_same(base[base["game_date"] <= cutoff], new[new["game_date"] <= cutoff], "이후 날짜를 뒤섞어도 불변")


def check_current(p: pd.DataFrame) -> None:
    # 하루를 골라 그날 투수별 마지막 공만 바꾼다. 그날까지의 변수는 모두 그대로여야 한다.
    for day in pd.to_datetime(["2023-08-15", "2025-05-05", "2026-10-12"]):
        until = p[p["game_date"] <= day].reset_index(drop=True)
        last = until[until["game_date"] == day].groupby("pitcher").tail(1).index
        assert len(last) > 0, f"경기가 없는 날입니다: {day:%Y-%m-%d}"
        changed = until.copy()
        changed.loc[last, "pitch_type"] = np.where(until.loc[last, "pitch_type"] == "FF", "CU", "FF")
        changed.loc[last, "pitch_result"] = np.where(until.loc[last, "pitch_result"] == "B", "S", "B")
        changed.loc[last, ["release_speed_kmh", "plate_x", "plate_z"]] = [100.0, 1.0, 1.0]
        assert_same(build_features(until), build_features(changed),
                    f"현재 공을 바꿔도 불변, {day:%Y-%m-%d} 투수 {len(last)}명")


def check_by_hand(p: pd.DataFrame, base: pd.DataFrame, rng, size: int = 200) -> None:
    for i in rng.choice(len(base), size, replace=False):
        row = base.iloc[i]
        mine = p[p["pitcher"] == row["pitcher"]].sort_values(["game_date"] + KEY)
        position = int(np.flatnonzero((mine[KEY] == row[KEY].to_numpy()).all(axis=1))[0])
        earlier = mine.iloc[:position]
        days_before = mine[mine["game_date"] < row["game_date"]]
        faced = days_before[days_before["batter"] == row["batter"]]
        seen = p[(p["batter"] == row["batter"]) & (p["game_date"] < row["game_date"])]
        expected = {"pitch_count": (earlier["game_pk"] == row["game_pk"]).sum() + 1,
                    "pitcher_n": days_before["pitch_type"].notna().sum(),
                    "matchup_n": faced["pitch_type"].notna().sum(),
                    "last20_strike": earlier.tail(20)["pitch_result"].ne("B").mean()}
        for t in PITCH_TYPES:
            for name, part in {"last5": earlier.tail(5), "last20": earlier.tail(20),
                               "pitcher": days_before, "matchup": faced}.items():
                expected[f"{name}_{t}"] = part["pitch_type"].dropna().eq(t).mean()
            expected[f"batter_ball_{t}"] = seen.loc[seen["pitch_type"] == t, "pitch_result"].eq("B").mean()
        for name, value in expected.items():
            assert np.isclose(float(row[name]), float(value), equal_nan=True), \
                f"{tuple(row[KEY])} {name}: 저장값 {row[name]}, 다시 계산한 값 {value}"
    print(f"통과: 단순 계산과 일치 ({size}구, 구당 {len(expected)}개 값)")


def main() -> None:
    rng = np.random.default_rng(0)
    p = pd.read_parquet(Path("data/processed/pitches.parquet"))
    base = build_features(p)
    check_future(p, base, rng)
    check_current(p)
    check_by_hand(p, base, rng)


if __name__ == "__main__":
    main()
