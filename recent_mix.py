"""
실험: '이번 시즌 구종 비율' 변수를 더하면 정확도가 오르는가?

가설: 투수의 누적 구종 비율(pitcher_*)은 2023년부터 같은 비중으로 쌓여, 올해 구종 구성을 바꾼 투수를
      제대로 따라가지 못한다. 이번 시즌 비율을 함께 주면 그런 투수에서 정확도가 오를 것이다.

입력: data/processed/pitches.parquet, data/processed/features.parquet
출력: results/recent_mix_by_pitcher.csv  투수별 정확도(기존, 새 변수)
      화면: 전체 개선 폭과 95% 구간, 구종 구성 변화 3그룹별 개선 폭

비교 원칙
  - 두 모델은 변수만 다르고 나머지(설정, 나무 수, 매달 재학습 일정, 평가 투수 89명)는 같다.
  - 새 변수도 그 경기 전날까지의 기록만 쓴다(features.py의 sums_before_today). 같은 날 기록은 넣지 않는다.
  - 시즌 첫 등판 전에는 이번 시즌 기록이 없으므로 결측이다. 표본 수(pitcher_season_n)도 함께 줘서
    모델이 비율을 얼마나 믿을지 배우게 한다.

사용 예: python recent_mix.py   (features.py를 먼저 실행, 약 20~30분)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from clean import KEY, PITCH_TYPES
from compare_models import SEED, TEST_SEASON, log, select_pitchers
from features import share, sums_before_today
from pooled_model import columns_for, make_inputs, score, train_lgbm
from retrain_monthly import month_blocks
from train_final import CONFIG, ROUNDS

DATA = Path("data/processed")
NEW = [f"pitcher_season_{t}" for t in PITCH_TYPES] + ["pitcher_season_n"]


def season_mix(pitches: pd.DataFrame) -> pd.DataFrame:
    """투수의 이번 시즌 구종 비율과 표본 수. 경기 전날까지만 센다."""
    is_type = pd.DataFrame({t: pitches["pitch_type"].eq(t) for t in PITCH_TYPES}, index=pitches.index).astype(float)
    counts = is_type.assign(n=pitches["pitch_type"].notna().astype(float))
    s = sums_before_today(pitches, ["pitcher", "season"], counts)
    out = pd.DataFrame(share(s[PITCH_TYPES], s["n"]), columns=NEW[:-1], index=pitches.index)
    out["pitcher_season_n"] = s["n"]
    return pd.concat([pitches[KEY], out], axis=1)


def mix_change(df: pd.DataFrame) -> pd.Series:
    """투수별 구종 구성 변화: 2023~2025년과 2026년 구종 비율의 차이(0~1, 클수록 많이 바뀜)."""
    mix = lambda d: pd.crosstab(d["pitcher"], d["target"], normalize="index").reindex(columns=PITCH_TYPES, fill_value=0)
    before, now = mix(df[df["season"] < TEST_SEASON]), mix(df[df["season"] == TEST_SEASON])
    return (now - before.reindex(now.index, fill_value=0)).abs().sum(axis=1) / 2


def monthly_accuracy(df: pd.DataFrame, x: pd.DataFrame, y: np.ndarray, chosen: np.ndarray, columns: list[str]) -> pd.Series:
    """2026년 매달 초에 전날까지의 기록으로 학습하고 그달을 예측. 투구별 1순위 적중(0/100)."""
    x = x[columns + (["pitcher_id"] if CONFIG["pitcher_id"] else [])]
    hits = []
    for start, block in month_blocks(df[chosen], TEST_SEASON):
        model = train_lgbm(x, y, (df["game_date"] < start).to_numpy(), CONFIG, ROUNDS)
        prob = model.predict(x.loc[block.index, columns_for(x, CONFIG)])
        hits.append(pd.Series(score(prob, y[block.index])["정확도"].to_numpy(), index=block.index))
        log(f"  {start:%m월} 완료")
    return pd.concat(hits).sort_index()


def main() -> None:
    pitches = pd.read_parquet(DATA / "pitches.parquet", columns=KEY + ["game_date", "season", "pitcher", "pitch_type"])
    df = pd.read_parquet(DATA / "features.parquet").merge(season_mix(pitches), on=KEY, how="left", validate="one_to_one")
    x, y = make_inputs(df)
    chosen = df["pitcher"].isin(select_pitchers(df)).to_numpy()
    old_columns = [c for c in x if c not in NEW + ["pitcher_id"]]

    log("기존 변수로 평가")
    old = monthly_accuracy(df, x, y, chosen, old_columns)
    log("기존 변수 + 이번 시즌 비율로 평가")
    new = monthly_accuracy(df, x, y, chosen, old_columns + NEW)

    t = pd.DataFrame({"기존": old.groupby(df.loc[old.index, "pitcher"]).mean(),
                      "새 변수": new.groupby(df.loc[new.index, "pitcher"]).mean()})
    t["개선 폭"] = t["새 변수"] - t["기존"]
    t["구종 구성 변화"] = mix_change(df).reindex(t.index)
    t["변화 그룹"] = pd.qcut(t["구종 구성 변화"], 3, labels=["작음", "중간", "큼"])

    # 투수를 다시 뽑는 부트스트랩으로 개선 폭의 95% 구간 (README의 다른 비교와 같은 방식)
    gain = t["개선 폭"].to_numpy()
    boot = gain[np.random.default_rng(SEED).integers(0, len(gain), (5000, len(gain)))].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    print(f"\n투수 {len(t)}명 평균 정확도: 기존 {t['기존'].mean():.2f}% → 새 변수 {t['새 변수'].mean():.2f}%")
    print(f"개선 폭 {gain.mean():+.2f}%p (95% 구간 {low:+.2f} ~ {high:+.2f}), 나아진 투수 {(gain > 0).sum()}명")
    print("\n구종 구성 변화 그룹별 (가설대로라면 '큼'에서 가장 많이 올라야 한다)")
    print(t.groupby("변화 그룹", observed=True)[["기존", "새 변수", "개선 폭"]].mean().round(2).to_string())

    Path("results").mkdir(exist_ok=True)
    t.round(3).to_csv("results/recent_mix_by_pitcher.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
