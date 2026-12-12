"""
2단계: 논문(Sidle & Tran)의 변수 생성

입력: data/processed/pitches.parquet
출력: data/processed/features.parquet   투구 1개 = 1행, 정답은 target 컬럼

원칙: 모든 변수는 그 공을 던지기 전에 알 수 있는 정보만 쓴다.
  - 직전 투구와 최근 N구: 같은 투수가 앞서 던진 공
  - 투수·타자 누적 성향: 경기 전날까지의 기록 (논문의 실전 예측 방식)

논문 Table 1의 29개 그룹 중 7번(경기 시간대)은 데이터에 없어 제외했다.
논문에 정의가 분명하지 않은 변수는 해석을 정해 썼고, README.md에 적었다.

사용 예: python features.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from clean import KEY, PITCH_TYPES

ID_COLUMNS = KEY + ["game_date", "season", "pitcher", "pitcher_name", "batter", "batter_name"]
WINDOWS = (5, 10, 20)
PLATE_HALF_WIDTH_FT = 17 / 12 / 2
PLATE_FRONT_FT = 17 / 12
OUTCOMES = ("strike", "inplay", "ball")


# ---------------------------------------------------------------- 직전 투구의 위치와 꺾임
def location_zone(p: pd.DataFrame) -> pd.Series:
    """존 안은 1~9(위→아래, 포수 시점 왼쪽→오른쪽), 존 밖은 11~14(좌상, 우상, 좌하, 우하)."""
    x, z, top, bot = p["plate_x"], p["plate_z"], p["sz_top"], p["sz_bot"]
    col = np.floor((x + PLATE_HALF_WIDTH_FT) / (2 * PLATE_HALF_WIDTH_FT) * 3)
    row = np.floor((top - z) / (top - bot) * 3)
    inside = col.between(0, 2) & row.between(0, 2)
    outside = 11 + (x >= 0).astype(int) + 2 * (z < (top + bot) / 2).astype(int)
    zone = (row * 3 + col + 1).where(inside, outside)
    known = x.notna() & z.notna() & (top > bot)
    return zone.where(known).astype("Int64").astype("string")


def break_metrics(p: pd.DataFrame) -> pd.DataFrame:
    """등가속도 궤적으로 PITCHf/x 꺾임 값을 근사한다.

    break_length: 시작점과 홈플레이트를 이은 직선에서 궤적이 가장 멀리 벗어난 거리(인치)
    break_angle : 포수 시점에서 꺾이는 방향이 수직 아래와 이루는 각도(도)
    break_height: 중력을 뺀 상하 움직임(인치). 양수면 중력만 받은 공보다 덜 떨어진다.
    """
    v = p[["vx0", "vy0", "vz0"]].to_numpy(float)
    a = p[["ax", "ay", "az"]].to_numpy(float)
    distance = p["release_pos_y"].to_numpy(float) - PLATE_FRONT_FT
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (-v[:, 1] - np.sqrt(v[:, 1] ** 2 - 2 * a[:, 1] * distance)) / a[:, 1]
        chord = v * t[:, None] + 0.5 * a * t[:, None] ** 2
        unit = chord / np.linalg.norm(chord, axis=1, keepdims=True)
        across = a - (a * unit).sum(axis=1, keepdims=True) * unit
        length = np.linalg.norm(across, axis=1) * t ** 2 / 8 * 12
    return pd.DataFrame({
        "break_length": length,
        "break_angle": np.degrees(np.arctan2(-a[:, 0], -a[:, 2])),
        "break_height": 0.5 * (a[:, 2] + 32.174) * t ** 2 * 12,
    }, index=p.index)


# ---------------------------------------------------------------- 앞선 기록 집계
def last_n_sums(values: np.ndarray, group: np.ndarray, n: int) -> np.ndarray:
    """같은 그룹의 직전 n행 합계(현재 행 제외). group은 같은 값끼리 붙어 있어야 한다."""
    total = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
    i = np.arange(len(values))
    start = np.r_[True, group[1:] != group[:-1]]
    first = np.maximum.accumulate(np.where(start, i, 0))
    return total[i] - total[np.maximum(i - n, first)]


def sums_before_today(p: pd.DataFrame, keys: list[str], values: pd.DataFrame) -> pd.DataFrame:
    """keys가 같은 투구의 경기 전날까지 누적 합계. 같은 날(더블헤더 포함) 기록은 넣지 않는다."""
    daily = values.groupby([p[k] for k in keys] + [p["game_date"]]).sum()
    before = daily.groupby(level=keys).cumsum() - daily
    index = pd.MultiIndex.from_frame(p[keys + ["game_date"]])
    return before.reindex(index).set_axis(p.index)


def share(part, whole) -> np.ndarray:
    """비율. 앞선 기록이 없으면 0이 아니라 결측이다."""
    part, whole = np.asarray(part, float), np.asarray(whole, float)
    if part.ndim == 2 and whole.ndim == 1:
        whole = whole[:, None]
    return np.divide(part, whole, out=np.full(part.shape, np.nan), where=whole > 0)


# ---------------------------------------------------------------- 변수 만들기
def build_features(pitches: pd.DataFrame) -> pd.DataFrame:
    # 투수별로 던진 순서대로 정렬
    p = pitches.sort_values(["pitcher", "game_date"] + KEY, ignore_index=True)
    out = p[ID_COLUMNS + ["is_target"]].copy()
    out["target"] = p["pitch_type"].where(p["is_target"])

    # 1~12, 17: 경기 상황
    top = p["inning_topbot"].eq("top")
    on = p[["on_1b", "on_2b", "on_3b"]].notna()
    out["inning"] = p["inning"]
    out["is_bottom"] = (~top).astype(int)
    out["outs"] = p["outs_when_up"]
    out["order_position"] = p["order_position"]
    out["game_at_bat"] = p["at_bat_number"]
    out["score_diff"] = (p["home_score"] - p["away_score"]).where(top, p["away_score"] - p["home_score"])
    out["stand"] = p["stand"]
    out["strikes"] = p["strikes"]
    out["balls"] = p["balls"]
    out["on_base"] = on.any(axis=1).astype(int)
    out["base_state"] = on["on_1b"] * 1 + on["on_2b"] * 2 + on["on_3b"] * 4
    out["prev_pa_result"] = p["prev_pa_result"]
    in_game = p.groupby(["pitcher", "game_pk"], sort=False)
    out["pitch_count"] = in_game.cumcount() + 1

    # 14~16, 18: 같은 경기에서 이 투수가 던진 직전 공
    previous = pd.DataFrame({"result": p["pitch_result"], "type": p["pitch_type"],
                             "zone": location_zone(p)}).fillna("unknown")
    previous = previous.groupby([p["pitcher"], p["game_pk"]], sort=False).shift().fillna("none")
    for c in previous:
        out[f"prev_{c}"] = previous[c].astype(str)
    stats = break_metrics(p).assign(speed=p["release_speed_kmh"])
    stats = stats.groupby([p["pitcher"], p["game_pk"]], sort=False).shift()
    for c in ["speed", "break_angle", "break_length", "break_height"]:
        out[f"prev_{c}"] = stats[c]

    # 19~24: 최근 5·10·20구 (이전 경기까지 이어서 계산)
    is_type = pd.DataFrame({t: p["pitch_type"].eq(t) for t in PITCH_TYPES}).astype(float)
    known = p["pitch_type"].notna().astype(float)
    is_strike = p["pitch_result"].ne("B").astype(float)  # 파울과 타격 포함
    recent = np.column_stack([is_type, known, is_strike, np.ones(len(p))])
    groups = {}
    for n in WINDOWS:
        s = last_n_sums(recent, p["pitcher"].to_numpy(), n)
        rate = share(s[:, :len(PITCH_TYPES)], s[:, -3])
        groups |= {f"last{n}_{t}": rate[:, j] for j, t in enumerate(PITCH_TYPES)}
        groups[f"last{n}_strike"] = share(s[:, -2], s[:, -1])

    # 25~26: 투수 누적 구종 비율 (전체, 이 타자 상대)
    counts = is_type.assign(n=known)
    for name, keys in {"pitcher": ["pitcher"], "matchup": ["pitcher", "batter"]}.items():
        s = sums_before_today(p, keys, counts)
        rate = share(s[PITCH_TYPES], s["n"])
        groups |= {f"{name}_{t}": rate[:, j] for j, t in enumerate(PITCH_TYPES)}
        groups[f"{name}_n"] = s["n"].to_numpy()  # 비율을 얼마나 믿을지 판단하는 표본 수

    # 27~29: 타자가 구종별로 스트라이크·인플레이·볼을 기록한 비율
    outcome = {"ball": p["pitch_result"].eq("B"), "inplay": p["pitch_result"].eq("H")}
    outcome["strike"] = ~(outcome["ball"] | outcome["inplay"])
    by_batter = is_type.copy()
    for o in OUTCOMES:
        for t in PITCH_TYPES:
            by_batter[f"{o}_{t}"] = is_type[t] * outcome[o]
    s = sums_before_today(p, ["batter"], by_batter)
    for o in OUTCOMES:
        for t in PITCH_TYPES:
            groups[f"batter_{o}_{t}"] = share(s[f"{o}_{t}"], s[t])

    out = pd.concat([out, pd.DataFrame(groups, index=p.index)], axis=1)
    return out.sort_values(["game_date"] + KEY, ignore_index=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """모델 입력으로 쓸 컬럼(식별자와 정답 제외)."""
    return [c for c in df.columns if c not in ID_COLUMNS + ["is_target", "target"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    args = ap.parse_args()

    features = build_features(pd.read_parquet(args.data / "pitches.parquet"))
    target = features[features["is_target"]].drop(columns="is_target")  # 집계가 끝난 뒤 예측 대상만 저장
    target.to_parquet(args.data / "features.parquet", index=False)
    print(f"저장: {args.data / 'features.parquet'}  {len(target):,}행, 변수 {len(feature_columns(target))}개")


if __name__ == "__main__":
    main()
