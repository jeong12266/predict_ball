"""
5단계: 시즌 중 매달 다시 학습하는 랜덤 포레스트

입력: data/processed/features.parquet, data/processed/predictions.parquet (compare_models.py 결과)
출력: results/monthly_comparison.csv   방법별 요약
      results/monthly_by_month.csv     월별 정확도
      results/monthly_by_pitcher.csv   투수별 정확도
      results/monthly_tuning.csv       2025년 모의 실험 결과
      data/processed/predictions_monthly.parquet

방법
  - 매달 초에 그 전날까지의 기록으로 투수별 모델을 다시 학습해 그달 투구를 예측한다.
    3월은 며칠뿐이라 4월과 합친다.
  - 최근 투구에 더 큰 비중을 주는 방식도 비교한다. 반감기가 90일이면 90일 전 투구의 비중은 절반이다.
  - 반감기는 2025년에 같은 방식을 모의로 돌려 고른다. 2026년 기록은 쓰지 않는다.

비교하는 예측
  naive_fixed, rf_fixed     : 2025년까지 한 번만 학습 (compare_models.py와 같음)
  naive_monthly, rf_monthly : 매달 다시 학습, 모든 투구의 비중이 같음
  naive_recent, rf_recent   : 매달 다시 학습, 최근 투구에 더 큰 비중

사용 예: python retrain_monthly.py   (compare_models.py를 먼저 실행)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from compare_models import SEED, TEST_SEASON, fit_predict, log, select_pitchers

RF_PARAMS = {"min_samples_leaf": 20, "max_features": 0.3}  # compare_models.py에서 2026년 전 데이터로 고른 설정
HALF_LIVES = [None, 365, 180, 90, 45]  # 일. None이면 비중이 모두 같다
MIN_HISTORY = 200  # 2025년 모의 실험에서 이보다 앞선 투구가 적은 투수-월은 뺀다
KEY = ["game_pk", "at_bat_number", "pitch_number"]


def month_blocks(d: pd.DataFrame, season: int) -> list[tuple[pd.Timestamp, pd.DataFrame]]:
    """(학습 기준일, 그 기간의 투구) 목록. 기준일 전날까지의 기록만 학습에 쓴다."""
    year = d[d["season"] == season]
    month = year["game_date"].dt.month.clip(lower=4)
    return [(pd.Timestamp(season, 1 if m == 4 else m, 1), g) for m, g in year.groupby(month)]


def recency_weight(train: pd.DataFrame, start: pd.Timestamp, half_life: int | None) -> pd.Series | None:
    if half_life is None:
        return None
    return 0.5 ** ((start - train["game_date"]).dt.days / half_life)


def favorite(train: pd.DataFrame, weight: pd.Series | None) -> str:
    if weight is None:
        return train["target"].value_counts().index[0]
    return weight.groupby(train["target"]).sum().idxmax()


def predict_block(d: pd.DataFrame, start: pd.Timestamp, block: pd.DataFrame, half_life: int | None) -> pd.DataFrame:
    train = d[d["game_date"] < start]
    weight = recency_weight(train, start, half_life)
    return pd.DataFrame({"rf": fit_predict("RF", RF_PARAMS, train, block, weight),
                         "naive": favorite(train, weight)}, index=block.index)


def choose_half_life(run: Parallel, data: dict[str, pd.DataFrame]) -> tuple[int | None, pd.DataFrame]:
    jobs = [(k, start, g) for k, d in data.items() for start, g in month_blocks(d, TEST_SEASON - 1)
            if (d["game_date"] < start).sum() >= MIN_HISTORY]
    rows = []
    for h in HALF_LIVES:
        pred = pd.concat(run(delayed(predict_block)(data[k], start, g, h) for k, start, g in jobs))
        actual = pd.concat([g[["pitcher", "target"]] for _, _, g in jobs])
        acc = {m: pred[m].eq(actual["target"]).groupby(actual["pitcher"]).mean().mean() * 100 for m in pred}
        rows.append({"반감기(일)": h or "없음", "RF 정확도(%)": acc["rf"], "주 구종 정확도(%)": acc["naive"],
                     "투수 수": actual["pitcher"].nunique(), "투구 수": len(actual)})
        log(f"2025년 모의, 반감기 {h or '없음'}: RF {acc['rf']:.2f}%, 주 구종 {acc['naive']:.2f}%")
    table = pd.DataFrame(rows).round(2)
    weighted = range(1, len(HALF_LIVES))
    return HALF_LIVES[max(weighted, key=lambda i: rows[i]["RF 정확도(%)"])], table


def summarize(pred: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    acc = pred[methods].eq(pred["target"], axis=0).groupby(pred["pitcher"]).mean() * 100
    resample = np.random.default_rng(SEED).integers(0, len(acc), (5000, len(acc)))
    rows = []
    for m in methods:
        row = {"방법": m, "투수 평균 정확도(%)": acc[m].mean(),
               "전체 투구 정확도(%)": pred[m].eq(pred["target"]).mean() * 100}
        for label, base in {"한 번만 학습한 RF 대비": "rf_fixed", "매달 갱신한 주 구종 대비": "naive_monthly"}.items():
            gain = (acc[m] - acc[base]).to_numpy()
            low, high = np.percentile(gain[resample].mean(axis=1), [2.5, 97.5])
            row |= {f"{label}(%p)": gain.mean(), f"{label} 95% 하한": low, f"{label} 95% 상한": high,
                    f"{label} 나은 투수": int((gain > 0).sum()), f"{label} 못한 투수": int((gain < 0).sum())}
        rows.append(row)
    return pd.DataFrame(rows).round(2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--jobs", type=int, default=-1, help="동시에 쓸 CPU 수 (-1이면 전부)")
    args = ap.parse_args()

    df = pd.read_parquet(args.data / "features.parquet")
    data = {k: g for k, g in df[df["pitcher"].isin(select_pitchers(df))].groupby("pitcher")}
    log(f"투수 {len(data)}명")

    run = Parallel(n_jobs=args.jobs)
    half_life, tuning = choose_half_life(run, data)
    log(f"선택한 반감기: {half_life}일")

    jobs = [(k, start, g) for k, d in data.items() for start, g in month_blocks(d, TEST_SEASON)]
    parts = {}
    for name, h in {"monthly": None, "recent": half_life}.items():
        parts[name] = pd.concat(run(delayed(predict_block)(data[k], start, g, h) for k, start, g in jobs))
        log(f"2026년 평가 완료: {name}")
    pred = pd.concat([g for _, _, g in jobs])[KEY + ["pitcher", "pitcher_name", "game_date", "balls", "strikes", "target"]]
    for name, part in parts.items():
        pred[f"naive_{name}"], pred[f"rf_{name}"] = part["naive"], part["rf"]
    fixed = pd.read_parquet(args.data / "predictions.parquet")[KEY + ["naive", "RF"]]
    pred = pred.merge(fixed.rename(columns={"naive": "naive_fixed", "RF": "rf_fixed"}), on=KEY, validate="one_to_one")
    pred["month"] = pred["game_date"].dt.month.clip(lower=4)

    # 첫 기간은 학습 데이터가 같으므로 한 번만 학습한 모델과 예측이 같아야 한다.
    first = pred[pred["month"] == 4]
    if not (first["rf_monthly"] == first["rf_fixed"]).all():
        raise AssertionError("첫 기간의 예측이 compare_models.py와 다릅니다. compare_models.py를 다시 실행하세요.")

    methods = ["naive_fixed", "naive_monthly", "naive_recent", "rf_fixed", "rf_monthly", "rf_recent"]
    summary = summarize(pred, methods)
    hit = pred[methods].eq(pred["target"], axis=0) * 100
    tables = {"monthly_comparison": summary, "monthly_tuning": tuning}
    for name, keys in {"monthly_by_month": ["month"], "monthly_by_pitcher": ["pitcher", "pitcher_name"]}.items():
        table = hit.groupby([pred[k] for k in keys]).mean().round(2)
        table.insert(0, "투구 수", pred.groupby(keys).size())
        tables[name] = table.reset_index()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False, encoding="utf-8-sig")
    pred.to_parquet(args.data / "predictions_monthly.parquet", index=False)
    print(summary.T.to_string(header=False))
    print(tables["monthly_by_month"].to_string(index=False))


if __name__ == "__main__":
    main()
