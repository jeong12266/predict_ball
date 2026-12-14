"""
흔한 구종 보정: LightGBM 확률을 구종 비율^α로 나눠 포심 쏠림을 줄인다.

입력: data/processed/predictions_pooled.parquet (pooled_model.py 결과)
      data/processed/features.parquet (리그 구종 비율 계산용)
출력: results/prior_adjust_league.csv 또는 results/prior_adjust_pitcher.csv

원칙
  - 보정 = p(구종) / 비율(구종)^α 를 다시 합이 1이 되게 나눈다. α=0이면 원래 모델, α=1이면 비율의 영향을 완전히 뺀다.
  - 비율은 평가 시즌(2026) 전의 기록으로만 계산한다. 평가 데이터의 정답을 쓰면 미리 답을 본 셈이다.
  - α는 2026년 4~5월로 고르고 6월 이후로 평가한다. 같은 데이터로 고르고 평가하면 결과가 부풀려진다.

앱(predictor.py)은 여기서 고른 리그 비율 α=0.2를 쓴다.

사용 예: python prior_adjust.py
         python prior_adjust.py --prior pitcher --max-drop 0.5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from clean import PITCH_TYPES
from predictor import adjust_for_prior

TEST_SEASON = 2026
SPLIT_MONTH = 6       # 이 달 전까지는 α 고르기, 이후는 평가
FLOOR = 0.001         # pooled_model.py와 같은 로그 손실 계산
ALPHAS = np.round(np.arange(0, 1.01, 0.1), 1)


def to_index(target: pd.Series) -> np.ndarray:
    """정답 구종을 PITCH_TYPES의 순서 번호로 바꾼다."""
    if pd.api.types.is_numeric_dtype(target):
        return target.to_numpy().astype(int)
    return target.map({t: i for i, t in enumerate(PITCH_TYPES)}).to_numpy().astype(int)


def league_prior(features: Path) -> np.ndarray:
    """평가 시즌 전의 리그 전체 구종 비율 (모든 투구에 같은 값)."""
    d = pd.read_parquet(features, columns=["season", "target"])
    y = to_index(d.loc[d["season"] < TEST_SEASON, "target"])
    return np.bincount(y, minlength=len(PITCH_TYPES)) / len(y)


def evaluate(prob: np.ndarray, y: np.ndarray, pitcher: np.ndarray) -> dict:
    top1 = prob.argmax(axis=1)
    top2 = np.argsort(-prob, axis=1)[:, :2]
    smooth = (prob + FLOOR) / (prob + FLOOR).sum(axis=1, keepdims=True)
    recall = [(top1[y == k] == k).mean() if (y == k).any() else np.nan for k in range(len(PITCH_TYPES))]
    per_pitcher = pd.DataFrame({"p": pitcher, "hit": top1 == y, "hit2": (top2 == y[:, None]).any(axis=1)})
    mean = per_pitcher.groupby("p")[["hit", "hit2"]].mean().mean()  # README의 51.6%와 같은 '투수 평균'
    row = {"정확도": mean["hit"] * 100, "상위 2개": mean["hit2"] * 100,
           "구종별 재현율 평균": np.nanmean(recall) * 100,
           "로그 손실": -np.log(smooth[np.arange(len(y)), y]).mean(),
           "포심 예측 비율": (top1 == PITCH_TYPES.index("FF")).mean() * 100}
    row.update({f"{t} 재현율": r * 100 for t, r in zip(PITCH_TYPES, recall)})
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--prior", choices=["league", "pitcher"], default="league",
                    help="league: 리그 전체 비율, pitcher: 그 투수의 경기 전날까지 비율(mix)")
    ap.add_argument("--max-drop", type=float, default=1.0,
                    help="α=0보다 정확도가 이만큼(%%p)까지 떨어지는 것은 허용")
    args = ap.parse_args()

    pred = pd.read_parquet(args.data / "predictions_pooled.parquet")
    prob = pred[[f"lgbm_{t}" for t in PITCH_TYPES]].to_numpy(dtype=float)
    y = to_index(pred["target"])
    pitcher = pred["pitcher"].to_numpy()
    if args.prior == "league":
        prior = league_prior(args.data / "features.parquet")
        print("리그 구종 비율:", dict(zip(PITCH_TYPES, (prior * 100).round(1).tolist())))
    else:
        prior = pred[[f"mix_{t}" for t in PITCH_TYPES]].to_numpy(dtype=float)

    tune = (pred["game_date"].dt.month < SPLIT_MONTH).to_numpy()
    rows = []
    for alpha in ALPHAS:
        p = adjust_for_prior(prob, prior, alpha)
        for name, mask in (("고르기(4~5월)", tune), ("평가(6월~)", ~tune)):
            rows.append({"α": alpha, "구간": name, **evaluate(p[mask], y[mask], pitcher[mask])})
    table = pd.DataFrame(rows).round(3)

    # α 고르기: 4~5월에서 정확도 손해가 max-drop 이내인 α 중 구종별 재현율 평균이 가장 높은 것
    picked = table[table["구간"] == "고르기(4~5월)"]
    base = picked.loc[picked["α"] == 0, "정확도"].iloc[0]
    ok = picked[picked["정확도"] >= base - args.max_drop]
    best = ok.loc[ok["구종별 재현율 평균"].idxmax(), "α"]

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / f"prior_adjust_{args.prior}.csv", index=False, encoding="utf-8-sig")
    show = ["α", "정확도", "상위 2개", "구종별 재현율 평균", "로그 손실", "포심 예측 비율", "CU 재현율"]
    print(table[table["구간"] == "평가(6월~)"][show].to_string(index=False))
    final = table[(table["구간"] == "평가(6월~)") & (table["α"].isin([0, best]))]
    print(f"\n4~5월로 고른 α = {best}  (정확도 손해 {args.max_drop}%p 이내)")
    print(final[show].to_string(index=False))


if __name__ == "__main__":
    main()
