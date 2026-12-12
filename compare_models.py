"""
4단계: 기준선과 논문의 세 모델(LDA, SVM, 랜덤 포레스트) 비교

입력: data/processed/features.parquet
출력: results/model_comparison.csv   모델별 요약 (논문 Table 3)
      results/by_pitcher.csv         투수별 정확도
      results/by_count.csv           볼카운트별 정확도 (논문 Table 4)
      results/by_type.csv            구종별 정확도
      results/tuning.csv             설정별 검증 정확도
      data/processed/predictions.parquet  투구별 예측

방법
  - 투수마다 모델을 따로 만든다. 2025·2026년에 각각 500구 이상 던진 투수가 대상이다.
  - 학습 2023~2025년, 평가 2026년.
  - 모델 설정은 학습 데이터의 시간순 앞 80%로 학습하고 뒤 20%로 검증해 고른다.
    투수별 표본이 적어 모든 투수에 같은 설정을 쓴다. 2026년 기록은 설정 선택에 쓰지 않는다.

기준선
  naive       : 학습 데이터에서 그 투수가 가장 많이 던진 구종만 예측 (논문과 같음)
  naive_count : 학습 데이터의 같은 볼카운트에서 가장 많이 던진 구종을 예측

사용 예: python compare_models.py
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from clean import PITCH_TYPES
from features import feature_columns

TEST_SEASON = 2026
MIN_PITCHES = 500
MIN_CLASS = 10      # 학습 데이터에서 이보다 적게 던진 구종은 학습에서 뺀다(평가에는 포함해 오답 처리)
VALID_SHARE = 0.2
SEED = 0

# 숫자로 적혀 있지만 크기보다 구분이 중요한 변수와 문자 변수
CATEGORICAL = ["outs", "strikes", "balls", "base_state", "stand", "prev_pa_result",
               "prev_result", "prev_type", "prev_zone"]

MODELS = {
    "LDA": (lambda **k: LinearDiscriminantAnalysis(solver="lsqr", **k),
            [{"shrinkage": s} for s in ("auto", 0.01, 0.05, 0.2, 0.5)]),
    "SVM": (lambda **k: SVC(kernel="rbf", cache_size=500, **k),
            [{"C": c, "gamma": g} for c in (0.3, 1, 3, 10) for g in (0.0003, 0.001, 0.003, 0.01)]),
    "RF": (lambda **k: RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1, **k),
           [{"min_samples_leaf": m, "max_features": f} for m in (1, 3, 10, 20) for f in ("sqrt", 0.3)]),
}


# ---------------------------------------------------------------- 데이터
def select_pitchers(df: pd.DataFrame) -> list[str]:
    n = df.groupby(["pitcher", "season"]).size().unstack(fill_value=0)
    return list(n.index[(n[TEST_SEASON - 1] >= MIN_PITCHES) & (n[TEST_SEASON] >= MIN_PITCHES)])


def prepare(d: pd.DataFrame, train_types: list[str]) -> pd.DataFrame:
    """한 투수의 입력 변수. 논문처럼 그 투수가 던지는 구종의 비율 변수만 쓴다."""
    x = d[feature_columns(d)].copy()
    for t in PITCH_TYPES:  # 처음 만난 타자면 투수의 전체 구종 비율로 대신한다(표본 수는 matchup_n에 남음)
        x[f"matchup_{t}"] = x[f"matchup_{t}"].fillna(x[f"pitcher_{t}"])
    unused = tuple(f"_{t}" for t in PITCH_TYPES if t not in train_types)
    x = x.drop(columns=[c for c in x if unused and c.endswith(unused)])
    x[CATEGORICAL] = x[CATEGORICAL].astype(object).where(x[CATEGORICAL].notna(), "unknown").astype(str)
    return x


def make_model(name: str, params: dict, x: pd.DataFrame):
    numeric = [c for c in x if c not in CATEGORICAL]
    encode = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return make_pipeline(encode, VarianceThreshold(), MODELS[name][0](**params))


def fit_model(name: str, params: dict, train: pd.DataFrame, weight: pd.Series | None = None):
    """한 투수의 모델과 학습한 구종. 구종이 하나뿐이면 모델은 None이다.

    weight는 학습 투구별 비중(train과 같은 인덱스). 없으면 모두 같은 비중이다.
    """
    n = train["target"].value_counts()
    types = list(n.index[n >= MIN_CLASS])
    if len(types) == 1:
        return None, types
    train = train[train["target"].isin(types)]
    x = prepare(train, types)
    model = make_model(name, params, x)
    extra = {} if weight is None else {f"{model.steps[-1][0]}__sample_weight": weight[train.index].to_numpy()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 전부 결측인 열 안내
        return model.fit(x, train["target"], **extra), types


def fit_predict(name: str, params: dict, train: pd.DataFrame, test: pd.DataFrame,
                weight: pd.Series | None = None) -> np.ndarray:
    model, types = fit_model(name, params, train, weight)
    if model is None:
        return np.full(len(test), types[0], dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 처음 보는 범주 안내
        return model.predict(prepare(test, types))


def naive_predictions(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    favorite = train["target"].value_counts().index[0]
    by_count = train.groupby(["balls", "strikes"])["target"].agg(lambda s: s.value_counts().index[0])
    index = pd.MultiIndex.from_frame(test[["balls", "strikes"]])
    return {"naive": np.full(len(test), favorite, dtype=object),
            "naive_count": by_count.reindex(index).fillna(favorite).to_numpy(object)}


# ---------------------------------------------------------------- 설정 선택과 평가
def validate_one(name: str, params: dict, train: pd.DataFrame) -> float:
    cut = int(len(train) * (1 - VALID_SHARE))
    early, late = train.iloc[:cut], train.iloc[cut:]
    return float((fit_predict(name, params, early, late) == late["target"]).mean())


def evaluate_one(name: str, params: dict, train: pd.DataFrame, test: pd.DataFrame):
    start = time.perf_counter()
    pred = fit_predict(name, params, train, test)
    return pred, time.perf_counter() - start


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def summarize(pitcher_acc: pd.DataFrame, pred: pd.DataFrame, seconds: dict) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    resample = rng.integers(0, len(pitcher_acc), (5000, len(pitcher_acc)))
    rows = []
    for m in [c for c in pitcher_acc if c in ("naive", "naive_count", *MODELS)]:
        gain = (pitcher_acc[m] - pitcher_acc["naive"]).to_numpy() * 100
        low, high = np.percentile(gain[resample].mean(axis=1), [2.5, 97.5])
        rows.append({
            "모델": m,
            "투수 평균 정확도(%)": pitcher_acc[m].mean() * 100,
            "전체 투구 정확도(%)": pred[m].eq(pred["target"]).mean() * 100,
            "naive 대비(%p)": gain.mean(), "95% 하한": low, "95% 상한": high,
            "naive보다 나은 투수": int((gain > 0).sum()), "투수 수": len(gain),
            "나은 투수 평균(%p)": gain[gain > 0].mean() if (gain > 0).any() else np.nan,
            "못한 투수 평균(%p)": gain[gain < 0].mean() if (gain < 0).any() else np.nan,
            "투수당 시간(초)": seconds.get(m, np.nan),
        })
    return pd.DataFrame(rows).round(2)


def accuracy_by(pred: pd.DataFrame, keys: list[str], models: list[str]) -> pd.DataFrame:
    hit = pred[models].eq(pred["target"], axis=0).mul(100)
    table = hit.groupby([pred[k] for k in keys]).mean().round(2)
    table.insert(0, "투구 수", pred.groupby(keys).size())
    return table.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--jobs", type=int, default=-1, help="동시에 쓸 CPU 수 (-1이면 전부)")
    args = ap.parse_args()

    df = pd.read_parquet(args.data / "features.parquet")  # 이미 시간순으로 정렬돼 있다
    pitchers = select_pitchers(df)
    df = df[df["pitcher"].isin(pitchers)]
    train = {k: g for k, g in df[df["season"] < TEST_SEASON].groupby("pitcher")}
    test = {k: g for k, g in df[df["season"] == TEST_SEASON].groupby("pitcher")}
    log(f"투수 {len(pitchers)}명, 학습 {sum(map(len, train.values())):,}구, 평가 {sum(map(len, test.values())):,}구")

    run = Parallel(n_jobs=args.jobs, return_as="generator")  # 끝나는 대로 받아 진행 상황을 출력
    best, tuning = {}, []
    for name, (_, grid) in MODELS.items():
        jobs = [(params, k) for params in grid for k in pitchers]
        acc = []
        for value in run(delayed(validate_one)(name, params, train[k]) for params, k in jobs):
            acc.append(value)
            if len(acc) % len(pitchers) == 0:
                done = len(acc) // len(pitchers)
                log(f"{name} 설정 {done}/{len(grid)} {grid[done - 1]}: {np.mean(acc[-len(pitchers):]) * 100:.2f}%")
        mean = np.reshape(acc, (len(grid), len(pitchers))).mean(axis=1) * 100
        best[name] = grid[int(mean.argmax())]
        tuning += [{"모델": name, "설정": str(g), "검증 정확도(%)": round(a, 2), "선택": g is best[name]}
                   for g, a in zip(grid, mean)]
        log(f"{name} 선택: {best[name]}  검증 정확도 {mean.max():.2f}%")

    pred = pd.concat([test[k].assign(**naive_predictions(train[k], test[k])) for k in pitchers])
    seconds = {}
    for name in MODELS:
        done = list(run(delayed(evaluate_one)(name, best[name], train[k], test[k]) for k in pitchers))
        pred[name] = np.concatenate([p for p, _ in done])
        seconds[name] = float(np.mean([s for _, s in done]))
        log(f"{name} 2026년 평가 완료")

    models = ["naive", "naive_count", *MODELS]
    by_pitcher = accuracy_by(pred, ["pitcher", "pitcher_name"], models)
    unrounded = pred[models].eq(pred["target"], axis=0).groupby(pred["pitcher"]).mean()
    summary = summarize(unrounded, pred, seconds)

    args.out.mkdir(parents=True, exist_ok=True)
    tables = {"model_comparison": summary, "by_pitcher": by_pitcher,
              "by_count": accuracy_by(pred, ["balls", "strikes"], models),
              "by_type": accuracy_by(pred, ["target"], models),
              "tuning": pd.DataFrame(tuning)}
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False, encoding="utf-8-sig")  # 엑셀에서 한글이 깨지지 않게
    keep = ["game_pk", "at_bat_number", "pitch_number", "pitcher", "balls", "strikes", "target"] + models
    pred[keep].to_parquet(args.data / "predictions.parquet", index=False)
    print(summary.T.to_string(header=False))


if __name__ == "__main__":
    main()
