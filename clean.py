"""
1단계: 원본 투구 데이터 검증과 정제

입력: data/v0/kbo_pbp_*.parquet  (Hugging Face `slothman3878/kbo_playbyplay`)
출력: data/processed/pitches.parquet     투구 1개 = 1행
      data/processed/clean_report.json   점검 결과와 처리한 투구 수

처리 규칙
  - 투구가 없는 타석(자동 고의4구)은 행을 제외한다. 단, 타순 계산에는 사용한다.
  - 스위퍼(ST)는 슬라이더(SL)에 합친다. 원래 구종은 pitch_type_raw에 남긴다.
  - 잘못된 측정값은 그 값만 결측으로 바꾸고 투구는 남긴다.
  - 구종이 없거나 매우 드문 구종(너클볼, 슬러브)은 예측 대상에서만 뺀다(is_target=False).
    실제로 던진 공이므로 투구 수나 직전 투구 계산에는 포함한다.

사용 예: python clean.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEASONS = range(2023, 2027)
GAMES_PER_SEASON = 720
MERGE_TYPES = {"ST": "SL"}
PITCH_TYPES = ["FF", "SI", "FC", "SL", "CU", "CH", "FO"]  # 예측할 구종
KEY = ["game_pk", "at_bat_number", "pitch_number"]
TRAJECTORY = ["vx0", "vy0", "vz0", "ax", "ay", "az"]
MIN_SPEED_KMH = 90


def load_raw(path: Path) -> pd.DataFrame:
    frames = []
    for season in SEASONS:
        file = path / f"kbo_pbp_{season}.parquet"
        if not file.exists():
            raise FileNotFoundError(f"원본 파일이 없습니다: {file}")
        frames.append(pd.read_parquet(file).assign(season=season))
    df = pd.concat(frames, ignore_index=True)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df.sort_values(["game_date"] + KEY, ignore_index=True)


def validate(df: pd.DataFrame) -> dict:
    """값이 틀리면 이후 계산이 모두 틀어지는 항목은 즉시 중단한다."""
    games = df.groupby("season")["game_pk"].nunique()
    if not (games == GAMES_PER_SEASON).all():
        raise ValueError(f"시즌별 경기 수가 {GAMES_PER_SEASON}이 아닙니다: {games.to_dict()}")
    if df.duplicated(KEY).any():
        raise ValueError("중복된 투구가 있습니다.")
    if not (df["game_date"].dt.year == df["season"]).all():
        raise ValueError("경기 날짜와 시즌이 다른 행이 있습니다.")
    in_range = (df["balls"].between(0, 3) & df["strikes"].between(0, 2)
                & df["outs_when_up"].between(0, 2))
    if not in_range.all():
        raise ValueError("볼·스트라이크·아웃이 범위를 벗어난 행이 있습니다.")

    # 볼카운트 흐름: 이번 공의 결과로 계산한 카운트와 다음 공의 카운트를 비교
    p = df[df["pitch_number"] > 0]
    pa = p.groupby(["game_pk", "at_bat_number"])
    result = p["pitch_result"]
    balls = p["balls"] + result.eq("B")
    strikes = (p["strikes"] + result.isin(list("TSVWF"))).where(
        ~result.eq("F"), np.minimum(p["strikes"] + 1, 2))
    has_next = pa["pitch_number"].shift(-1).eq(p["pitch_number"] + 1)
    broken = has_next & (pa["balls"].shift(-1).ne(balls) | pa["strikes"].shift(-1).ne(strikes))
    return {
        "원본 행": len(df),
        "시즌별 경기 수": {int(k): int(v) for k, v in games.items()},
        "볼카운트 흐름이 어긋난 투구(그대로 둠)": int(broken.sum()),
    }


def add_plate_appearance_info(df: pd.DataFrame) -> pd.DataFrame:
    """타순(1~9)과 타자의 직전 타석 결과. 투구 없는 타석도 세어야 하므로 행을 빼기 전에 계산한다."""
    pa = df.drop_duplicates(["game_pk", "at_bat_number"])[
        ["game_pk", "at_bat_number", "inning_topbot", "batter", "events"]].copy()
    # 주루사로 이닝이 끝나 완료되지 않은 타석은 다음 이닝에 같은 타자가 다시 나온다.
    done = pa["events"].notna().astype(int)
    before = done.groupby([pa["game_pk"], pa["inning_topbot"]]).cumsum() - done
    pa["order_position"] = before % 9 + 1
    pa["prev_pa_result"] = (pa["events"].fillna("incomplete")
                            .groupby([pa["game_pk"], pa["batter"]]).shift().fillna("none"))
    return df.merge(pa[["game_pk", "at_bat_number", "order_position", "prev_pa_result"]],
                    on=["game_pk", "at_bat_number"], how="left", validate="many_to_one")


def fill_stand(df: pd.DataFrame) -> pd.Series:
    """결측인 타자 좌우는 한쪽으로만 친 타자일 때만 채운다(스위치 타자는 결측 유지)."""
    by_batter = df.groupby("batter")["stand"].agg(["nunique", "first"])
    one_side = by_batter.loc[by_batter["nunique"] == 1, "first"]
    return df["stand"].fillna(df["batter"].map(one_side))


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report = {}
    df = add_plate_appearance_info(df)

    no_pitch = df["pitch_number"] == 0
    report["제외: 투구 없는 타석"] = int(no_pitch.sum())
    df = df[~no_pitch].reset_index(drop=True)

    slow = df["release_speed_kmh"] < MIN_SPEED_KMH
    report[f"결측 처리: 구속 {MIN_SPEED_KMH}km/h 미만"] = int(slow.sum())
    df["release_speed_kmh"] = df["release_speed_kmh"].astype(float).mask(slow)

    # az > 0은 공이 위로 가속했다는 뜻이라 불가능하다. plate_z도 이 궤적에서 계산된 값이다.
    bad_path = df["az"] > 0
    report["결측 처리: 불가능한 궤적"] = int(bad_path.sum())
    df.loc[bad_path, TRAJECTORY + ["plate_z"]] = np.nan

    far = (df["plate_x"].abs() > 5) | (df["plate_z"] > 10) | (df["plate_z"] < -4)
    report["결측 처리: 크게 벗어난 위치"] = int(far.sum())
    df.loc[far, ["plate_x", "plate_z"]] = np.nan

    missing = df["stand"].isna()
    df["stand"] = fill_stand(df)
    report["타자 좌우: 원래 결측"] = int(missing.sum())
    report["타자 좌우: 채운 뒤 결측"] = int(df["stand"].isna().sum())

    df["pitch_type_raw"] = df["pitch_type"]
    df["pitch_type"] = df["pitch_type"].replace(MERGE_TYPES)
    report["슬라이더에 합친 스위퍼"] = int(df["pitch_type_raw"].eq("ST").sum())

    df["is_target"] = df["pitch_type"].isin(PITCH_TYPES)
    report["예측 대상 제외: 구종 없음"] = int(df["pitch_type"].isna().sum())
    report["예측 대상 제외: 너클볼·슬러브"] = int((df["pitch_type"].notna() & ~df["is_target"]).sum())
    report["최종 투구"] = len(df)
    report["예측 대상 투구"] = int(df["is_target"].sum())
    return df, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/v0"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    args = ap.parse_args()

    raw = load_raw(args.data)
    report = validate(raw)
    pitches, cleaned = clean(raw)
    report |= cleaned

    args.out.mkdir(parents=True, exist_ok=True)
    pitches.to_parquet(args.out / "pitches.parquet", index=False)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (args.out / "clean_report.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
