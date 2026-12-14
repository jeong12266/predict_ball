"""
화면에서 입력한 상황으로 다음 구종의 확률을 계산한다.

학습 때와 계산이 달라지지 않도록, 입력한 상황을 투구 기록 뒤에 한 행으로 붙여
features.py의 build_features를 그대로 실행한다.

화면에서 받지 않는 값은 다음처럼 채운다. 이렇게 해도 정확도는 거의 떨어지지 않았다(README.md).
  - 직전 공의 구속과 궤적: 그 투수가 최근 던진 같은 구종의 중앙값
  - 직전 공의 위치: 모름
  - 경기 내 타석 번호: 같은 이닝·초/말의 중앙값

모델 확률은 학습 기록의 구종 비율^PRIOR_ALPHA로 나눠 흔한 구종(포심) 쏠림을 줄인다(README.md, prior_adjust.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from clean import KEY, PITCH_TYPES, TRAJECTORY
from features import build_features

TYPE_NAMES = {"FF": "포심", "SI": "투심·싱커", "FC": "커터", "SL": "슬라이더", "CU": "커브", "CH": "체인지업", "FO": "포크"}
TEAM_NAMES = {"HH": "한화", "HT": "KIA", "KT": "KT", "LG": "LG", "LT": "롯데", "NC": "NC",
              "OB": "두산", "SK": "SSG", "SS": "삼성", "WO": "키움"}
MEASURED = ["release_speed_kmh", "release_pos_y"] + TRAJECTORY
# 예측과 선수 목록에 쓰는 열만 읽어 메모리를 아낀다
COLUMNS = KEY + ["game_date", "season", "home_team", "away_team", "pitcher", "pitcher_name", "batter", "batter_name",
                 "inning", "inning_topbot", "outs_when_up", "balls", "strikes", "on_1b", "on_2b", "on_3b", "home_score",
                 "away_score", "stand", "order_position", "prev_pa_result", "pitch_type", "pitch_result", "is_target",
                 "plate_x", "plate_z", "sz_top", "sz_bot", "release_pos_x"] + MEASURED
RECENT = 200  # 구속과 궤적의 평소 값을 구할 최근 투구 수
# 흔한 구종 보정의 세기. 0이면 모델 그대로. prior_adjust.py로 2026년 4~5월에서 골랐다.
# 6월 이후 평가: 정확도 −0.6%p, 구종별 재현율 평균 +6.0%p, 포심 예측 비율 58% → 43%
PRIOR_ALPHA = 0.2


@dataclass
class Situation:
    pitcher: str
    batter: str
    stand: str                  # L 또는 R
    inning: int
    half: str                   # top 또는 bot
    outs: int
    balls: int
    strikes: int
    bases: tuple[bool, bool, bool]
    pitcher_score: int = 0      # 투수 팀 점수
    batter_score: int = 0       # 타자 팀 점수
    order_position: int = 1
    prev_pa_result: str = "none"
    pitches_before: int = 0     # thrown에 넣지 않은 오늘 투구 수
    thrown: list[tuple[str, str]] = field(default_factory=list)  # 이 투수가 오늘 던진 공: (구종, 결과)


def adjust_for_prior(prob: np.ndarray, prior: np.ndarray, alpha: float) -> np.ndarray:
    """흔한 구종일수록 확률을 많이 깎고 합이 1이 되게 다시 나눈다. prob은 (구종 수,) 또는 (투구 수, 구종 수)."""
    out = prob / np.clip(prior, 1e-3, None) ** alpha  # 비율이 0인 구종에서 나눗셈이 터지지 않게 막는다
    return out / out.sum(axis=-1, keepdims=True)


def throwing_hand(pitches: pd.DataFrame) -> pd.Series:
    """투수별 던지는 손(R, L). 원본에 없어 추정하고, 알 수 없으면 빈 글자다.

    포수 시점에서 공을 놓는 위치가 왼쪽(음수)이면 우투수다. 가운데에 가까우면 공이 휘는 방향으로 정한다.
    포심, 투심, 체인지업, 포크는 던지는 손 쪽으로 휜다. 휘는 정도가 작으면(좌우 가속도 3ft/s² 미만) 정하지 않는다.
    """
    side = pitches.groupby("pitcher")["release_pos_x"].median()
    arm_side = pitches[pitches["pitch_type"].isin(["FF", "SI", "CH", "FO"])]
    curve = arm_side.groupby("pitcher")["ax"].median().reindex(side.index)
    return pd.Series(np.select([side <= -0.5, side >= 0.5, curve <= -3, curve >= 3], ["R", "L", "R", "L"], ""),
                     index=side.index)


class Predictor:
    def __init__(self, pitches: pd.DataFrame, model: lgb.Booster, meta: dict):
        self.pitches, self.model, self.meta = pitches, model, meta
        self.season = int(pitches["season"].max())
        self.today = pitches["game_date"].max() + pd.Timedelta(days=1)
        self.rows_by_pitcher = pitches.groupby("pitcher").indices
        self.rows_by_batter = pitches.groupby("batter").indices
        pa = pitches.drop_duplicates(["game_pk", "at_bat_number"])
        self.at_bat = pa.groupby([pa["inning"].clip(upper=10), "inning_topbot"])["at_bat_number"].median()
        self.hand = throwing_hand(pitches)
        # 최종 모델이 학습한 기록과 같은 예측 대상 투구로 리그 구종 비율을 구한다
        share = pitches.loc[pitches["is_target"], "pitch_type"].value_counts(normalize=True)
        self.prior = share.reindex(PITCH_TYPES, fill_value=0).to_numpy()

    @classmethod
    def load(cls, data: Path = Path("data/processed"), models: Path = Path("models")) -> "Predictor":
        for file, script in {data / "pitches.parquet": "clean.py", models / "pitch_model.txt": "train_final.py",
                             models / "meta.json": "train_final.py"}.items():
            if not file.exists():
                raise FileNotFoundError(f"{file}이 없습니다. {script}를 먼저 실행하세요.")
        # 경로에 한글이 있어도 읽히도록 파일 내용을 직접 넘긴다
        model = lgb.Booster(model_str=(models / "pitch_model.txt").read_text(encoding="utf-8"))
        meta = json.loads((models / "meta.json").read_text(encoding="utf-8"))
        return cls(pd.read_parquet(data / "pitches.parquet", columns=COLUMNS), model, meta)

    # ------------------------------------------------------------ 선수 목록
    def players(self) -> dict:
        """마지막 시즌에 나온 선수. 팀은 마지막 경기 기준이다."""
        p = self.pitches[self.pitches["season"] == self.season]
        top = p["inning_topbot"].eq("top")
        p = p.assign(pitcher_team=p["home_team"].where(top, p["away_team"]),
                     batter_team=p["away_team"].where(top, p["home_team"]),
                     pitcher_hand=p["pitcher"].map(self.hand))
        mix = pd.crosstab(p["pitcher"], p["pitch_type"], normalize="index").reindex(columns=PITCH_TYPES, fill_value=0)
        pitchers = []
        for k, g in p.groupby("pitcher"):
            last = g.iloc[-1]
            pitchers.append({"id": k, "name": last["pitcher_name"], "team": last["pitcher_team"],
                             "hand": self.hand[k], "pitches": len(g),
                             "mix": {t: round(float(mix.loc[k, t]), 4) for t in PITCH_TYPES}})
        batters = []
        for k, g in p.groupby("batter"):
            last = g.iloc[-1]
            order = g.drop_duplicates(["game_pk", "at_bat_number"])["order_position"].tail(50).mode()
            stand = g.groupby("pitcher_hand")["stand"].agg(lambda s: s.mode().iloc[0] if s.notna().any() else None)
            usual = g["stand"].mode()
            usual = usual.iloc[0] if len(usual) else "R"
            batters.append({"id": k, "name": last["batter_name"], "team": last["batter_team"], "pitches": len(g),
                            "order": int(order.iloc[0]), "stand": usual,
                            "stand_vs": {h: stand.get(h) or usual for h in "LR"}})
        by_name = lambda d: (d["team"], d["name"], d["id"])
        return {"pitchers": sorted(pitchers, key=by_name), "batters": sorted(batters, key=by_name)}

    # ------------------------------------------------------------ 예측
    def features(self, s: Situation) -> pd.DataFrame:
        for rows, player in ((self.rows_by_pitcher, s.pitcher), (self.rows_by_batter, s.batter)):
            if player not in rows:
                raise KeyError(player)
        mine = self.pitches.iloc[self.rows_by_pitcher[s.pitcher]]
        both = np.union1d(self.rows_by_pitcher[s.pitcher], self.rows_by_batter[s.batter])
        history = self.pitches.iloc[both]

        pitcher_is_home = s.half == "top"
        now = {"game_pk": "LIVE", "at_bat_number": 1, "game_date": self.today, "season": self.today.year,
               "pitcher": s.pitcher, "pitcher_name": mine["pitcher_name"].iloc[-1], "batter": s.batter,
               "inning": s.inning, "inning_topbot": s.half, "outs_when_up": s.outs, "balls": s.balls,
               "strikes": s.strikes, "stand": s.stand, "order_position": s.order_position,
               "prev_pa_result": s.prev_pa_result, "is_target": False,
               "home_score": s.pitcher_score if pitcher_is_home else s.batter_score,
               "away_score": s.batter_score if pitcher_is_home else s.pitcher_score,
               **{b: "runner" if on else None for b, on in zip(("on_1b", "on_2b", "on_3b"), s.bases)}}
        usual = {t: g.tail(RECENT)[MEASURED].median() for t, g in mine.groupby("pitch_type")}
        rows = [now | {"pitch_number": i, "pitch_type": t, "pitch_result": r} | dict(usual.get(t, {}))
                for i, (t, r) in enumerate(s.thrown, 1)]
        rows.append(now | {"pitch_number": len(rows) + 1})
        live = pd.DataFrame(rows).reindex(columns=history.columns)
        for c in history.columns:  # 전부 빈 열도 원래 자료형을 유지. 비어 있는 정수 열은 변수 계산에 쓰지 않는다.
            if not (live[c].isna().any() and history[c].dtype.kind in "iub"):
                live[c] = live[c].astype(history[c].dtype)

        out = build_features(pd.concat([history, live], ignore_index=True))
        row = out[(out["game_pk"] == "LIVE") & (out["pitch_number"] == len(rows))].copy()
        row["pitch_count"] = s.pitches_before + len(s.thrown) + 1
        row["game_at_bat"] = self.at_bat[min(s.inning, 10), s.half]
        return row

    def predict(self, s: Situation) -> dict:
        row = self.features(s)
        x = row[self.meta["columns"]].copy()
        for c in x:
            x[c] = pd.Categorical(x[c].astype(object), categories=self.meta["categories"][c]) \
                if c in self.meta["categories"] else x[c].astype("float32")
        prob = adjust_for_prior(self.model.predict(x)[0], self.prior, PRIOR_ALPHA)
        return {"probabilities": {t: round(float(p), 4) for t, p in zip(PITCH_TYPES, prob)},
                "pitch_count": int(row["pitch_count"].iloc[0]), "matchup_pitches": int(row["matchup_n"].fillna(0).iloc[0])}
