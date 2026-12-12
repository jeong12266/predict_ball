"""
6단계: 모든 투수를 함께 학습하는 LightGBM

입력: data/processed/features.parquet, data/processed/predictions_monthly.parquet (retrain_monthly.py 결과)
출력: results/pooled_comparison.csv   방법별 요약
      results/pooled_by_*.csv         월별, 구종별, 볼카운트별, 투수별 결과
      results/pooled_calibration.csv  예측 확률과 실제 비율
      results/pooled_importance.csv   변수 중요도
      results/pooled_tuning.csv       설정별 검증 결과
      data/processed/predictions_pooled.parquet  투구별 구종 확률

방법
  - 투수별로 나누지 않고 모든 투수의 기록으로 모델 하나를 학습한다.
  - retrain_monthly.py와 같은 일정으로 매달 다시 학습하고, 같은 투수 89명의 2026년 투구로 평가한다.
  - 설정과 나무 수는 2023~2024년으로 학습해 2025년 로그 손실로 고른다. 2026년 기록은 쓰지 않는다.

비교하는 확률
  mix  : 경기 전날까지의 투수 누적 구종 비율 (기준선)
  rf   : 투수별 랜덤 포레스트, 매달 재학습
  lgbm : 전체 투수 LightGBM, 매달 재학습

평가 지표
  정확도   : 확률이 가장 높은 구종이 실제 구종인 비율
  상위 2개 : 확률이 높은 두 구종 안에 실제 구종이 있는 비율
  로그 손실: 실제 구종에 준 확률이 높을수록 작다. 낮을수록 좋다.

사용 예: python pooled_model.py   (retrain_monthly.py를 먼저 실행)
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from clean import PITCH_TYPES
from compare_models import SEED, TEST_SEASON, fit_model, log, prepare, select_pitchers
from features import feature_columns
from retrain_monthly import KEY, RF_PARAMS, month_blocks

TEXT = ["stand", "prev_pa_result", "prev_result", "prev_type", "prev_zone"]
BASE_PARAMS = {"objective": "multiclass", "num_class": len(PITCH_TYPES), "metric": "multi_logloss",
               "learning_rate": 0.05, "min_data_in_leaf": 200, "feature_fraction": 0.5,
               "bagging_fraction": 0.8, "bagging_freq": 1, "seed": SEED, "deterministic": True,
               "force_col_wise": True, "verbosity": -1}
GRID = [{"num_leaves": leaves, "pitcher_id": use} for use in (False, True) for leaves in (31, 63)]
MAX_ROUNDS = 1500
METHODS = ["mix", "rf", "lgbm"]
FLOOR = 0.001  # 확률 0인 구종이 실제로 나오면 로그 손실이 무한대가 되므로 모든 방법에 똑같이 더한다


# ---------------------------------------------------------------- 모델
def make_inputs(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    x = df[feature_columns(df)].copy()
    numbers = [c for c in x if c not in TEXT]
    x[numbers] = x[numbers].astype("float32")
    x["pitcher_id"] = df["pitcher"]
    for c in TEXT + ["pitcher_id"]:
        x[c] = x[c].astype("category")
    return x, pd.Categorical(df["target"], categories=PITCH_TYPES).codes


def columns_for(x: pd.DataFrame, config: dict) -> list[str]:
    return [c for c in x if c != "pitcher_id" or config["pitcher_id"]]


def train_lgbm(x, y, rows, config: dict, rounds: int, valid=None) -> lgb.Booster:
    cols = columns_for(x, config)
    data = lgb.Dataset(x.loc[rows, cols], y[rows])
    params = BASE_PARAMS | {"num_leaves": config["num_leaves"]}
    if valid is None:
        return lgb.train(params, data, rounds)
    return lgb.train(params, data, rounds, valid_sets=[lgb.Dataset(x.loc[valid, cols], y[valid], reference=data)],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def tune(x, y, df: pd.DataFrame, chosen: np.ndarray) -> tuple[dict, int, pd.DataFrame]:
    before = (df["season"] < TEST_SEASON - 1).to_numpy()
    valid = (df["season"] == TEST_SEASON - 1).to_numpy() & chosen
    rows = []
    for config in GRID:
        model = train_lgbm(x, y, before, config, MAX_ROUNDS, valid)
        prob = model.predict(x.loc[valid, columns_for(x, config)])
        rows.append(config | {"나무 수": model.best_iteration,
                              "로그 손실": model.best_score["valid_0"]["multi_logloss"],
                              "전체 투구 정확도(%)": (prob.argmax(axis=1) == y[valid]).mean() * 100})
        log(f"설정 {len(rows)}/{len(GRID)} {config}: 로그 손실 {rows[-1]['로그 손실']:.4f}, "
            f"정확도 {rows[-1]['전체 투구 정확도(%)']:.2f}%, 나무 {model.best_iteration}")
    best = int(np.argmin([r["로그 손실"] for r in rows]))
    return GRID[best], rows[best]["나무 수"], pd.DataFrame(rows).round(4)


def rf_probability(d: pd.DataFrame, start: pd.Timestamp, block: pd.DataFrame) -> pd.DataFrame:
    model, types = fit_model("RF", RF_PARAMS, d[d["game_date"] < start])
    if model is None:
        prob = pd.DataFrame(1.0, index=block.index, columns=types)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # 처음 보는 범주 안내
            prob = pd.DataFrame(model.predict_proba(prepare(block, types)), index=block.index, columns=model.classes_)
    return prob.reindex(columns=PITCH_TYPES, fill_value=0.0)


# ---------------------------------------------------------------- 평가
def score(prob: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    smooth = prob + FLOOR
    smooth = smooth / smooth.sum(axis=1, keepdims=True)
    actual = prob[np.arange(len(y)), y]
    top = np.sort(prob, axis=1)[:, ::-1]
    order = np.argsort(-prob, axis=1, kind="stable")
    return pd.DataFrame({"정확도": (order[:, 0] == y) * 100.0,
                         "상위 2개": (order[:, :2] == y[:, None]).any(axis=1) * 100.0,
                         "로그 손실": -np.log(smooth[np.arange(len(y)), y]),
                         "실제 구종에 준 확률": actual * 100, "가장 높은 확률": top[:, 0] * 100})


def summarize(scores: dict[str, pd.DataFrame], pitcher: pd.Series) -> pd.DataFrame:
    metrics = ["정확도", "상위 2개", "로그 손실"]
    mean = {m: s[metrics].groupby(pitcher.to_numpy()).mean() for m, s in scores.items()}
    n = len(mean["rf"])
    resample = np.random.default_rng(SEED).integers(0, n, (5000, n))
    rows = []
    for m in METHODS:
        for metric in metrics:
            gain = (mean[m][metric] - mean["rf"][metric]).to_numpy()
            low, high = np.percentile(gain[resample].mean(axis=1), [2.5, 97.5])
            better = gain < 0 if metric == "로그 손실" else gain > 0
            rows.append({"방법": m, "지표": metric, "투수 평균": mean[m][metric].mean(),
                         "전체 투구": scores[m][metric].mean(), "rf 대비": gain.mean(),
                         "95% 하한": low, "95% 상한": high, "rf보다 나은 투수": int(better.sum()), "투수 수": n})
    return pd.DataFrame(rows).round(4)


def breakdown(scores: dict[str, pd.DataFrame], pred: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    by = [pred[k].to_numpy() for k in keys]
    table = pd.concat({f"{m} {c}": s[c].groupby(by).mean() for m, s in scores.items()
                       for c in ("정확도", "상위 2개", "로그 손실")}, axis=1).round(3)
    table.insert(0, "투구 수", pred.groupby(keys).size().to_numpy())
    return table.rename_axis(keys).reset_index()


def calibration(probs: dict[str, np.ndarray], y: np.ndarray) -> pd.DataFrame:
    """모든 (투구, 구종) 쌍을 예측 확률 구간으로 묶어 실제 비율과 비교."""
    hit = (np.arange(len(PITCH_TYPES)) == y[:, None]).ravel()
    parts = []
    for m, p in probs.items():
        d = pd.DataFrame({"p": p.ravel() * 100, "hit": hit * 100.0})
        d["구간(%)"] = pd.cut(d["p"], range(0, 101, 10), include_lowest=True).astype(str)
        g = d.groupby("구간(%)").agg(**{"개수": ("p", "size"), "예측 확률(%)": ("p", "mean"), "실제 비율(%)": ("hit", "mean")})
        parts.append(g.sort_values("예측 확률(%)").reset_index().assign(방법=m))
    return pd.concat(parts, ignore_index=True).round(2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    df = pd.read_parquet(args.data / "features.parquet")
    pitchers = select_pitchers(df)
    chosen = df["pitcher"].isin(pitchers).to_numpy()
    x, y = make_inputs(df)
    log(f"전체 {len(df):,}구, 투수 {df['pitcher'].nunique()}명 / 평가 투수 {len(pitchers)}명")

    config, rounds, tuning = tune(x, y, df, chosen)
    log(f"선택: {config}, 나무 {rounds}")

    jobs = [(d, start, g) for _, d in df[chosen].groupby("pitcher") for start, g in month_blocks(d, TEST_SEASON)]
    rf = pd.concat(Parallel(n_jobs=-1)(delayed(rf_probability)(*job) for job in jobs)).sort_index()
    log("투수별 랜덤 포레스트 확률 완료")

    lgbm, gain = [], 0
    for start, block in month_blocks(df[chosen], TEST_SEASON):
        rows = (df["game_date"] < start).to_numpy()
        model = train_lgbm(x, y, rows, config, rounds)
        cols = columns_for(x, config)
        lgbm.append(pd.DataFrame(model.predict(x.loc[block.index, cols]), index=block.index, columns=PITCH_TYPES))
        gain = gain + model.feature_importance("gain")
        log(f"LightGBM {block['game_date'].min():%m월 %d일}~{block['game_date'].max():%m월 %d일} 평가 완료 (학습 {rows.sum():,}구)")
    lgbm = pd.concat(lgbm).sort_index()

    pred = df.loc[rf.index, KEY + ["pitcher", "pitcher_name", "game_date", "balls", "strikes", "target"]]
    pred["month"] = pred["game_date"].dt.month.clip(lower=4)
    # 첫 등판이면 누적 비율이 없으므로 그때는 모든 구종에 같은 확률을 준다
    mix = df.loc[rf.index, [f"pitcher_{t}" for t in PITCH_TYPES]].fillna(1 / len(PITCH_TYPES))
    probs = {"mix": mix.to_numpy(), "rf": rf.to_numpy(), "lgbm": lgbm.loc[rf.index].to_numpy()}

    # 같은 설정이므로 retrain_monthly.py의 예측과 같아야 한다
    saved = pred[KEY].merge(pd.read_parquet(args.data / "predictions_monthly.parquet")[KEY + ["rf_monthly"]], on=KEY)
    same = (saved["rf_monthly"].to_numpy() == np.array(PITCH_TYPES)[probs["rf"].argmax(axis=1)]).mean()
    log(f"retrain_monthly.py와 일치하는 랜덤 포레스트 예측: {same:.2%}")
    if same < 0.999:
        raise AssertionError("랜덤 포레스트 예측이 retrain_monthly.py와 다릅니다. retrain_monthly.py를 다시 실행하세요.")

    target = y[rf.index]
    scores = {m: score(p, target) for m, p in probs.items()}
    summary = summarize(scores, pred["pitcher"])
    tables = {"comparison": summary, "tuning": tuning, "calibration": calibration(probs, target),
              "by_month": breakdown(scores, pred, ["month"]), "by_type": breakdown(scores, pred, ["target"]),
              "by_count": breakdown(scores, pred, ["balls", "strikes"]),
              "by_pitcher": breakdown(scores, pred, ["pitcher", "pitcher_name"]),
              "importance": pd.DataFrame({"변수": cols, "중요도(%)": gain / gain.sum() * 100})
                  .sort_values("중요도(%)", ascending=False).round(2)}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / f"pooled_{name}.csv", index=False, encoding="utf-8-sig")
    for m, p in probs.items():
        pred[[f"{m}_{t}" for t in PITCH_TYPES]] = p.astype("float32")
    pred.to_parquet(args.data / "predictions_pooled.parquet", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
