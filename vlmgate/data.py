"""캐시된 인코더 토큰 + 프레임 표 → k 프레임 윈도우 데이터셋.

윈도우 = 5 Hz 로 샘플한 연속 k 프레임 (원본 10 Hz 기준 stride = sample_interval).
각 프레임에 대해 GT 웨이포인트(5×2), 목표점, 속도, 지시문 텍스트(윈도우 마지막 프레임 기준)를 낸다.
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .common import load_chunks, frames_path, feat_path

from .instr import INSTRUCTION_DICT, MISLEAD, TURN_IDS, instruction_text, nav_class


class WindowDataset(Dataset):
    WP_COLS = [f"wp_{k}{a}" for k in range(5) for a in "xy"]

    def __init__(self, cfg, splits=("train",), train=True, stride=None, misleading=False, chunks=None):
        self.risk_text = bool(cfg.get("risk", {}).get("risk_text", False))
        self.cfg, self.train, self.misleading = cfg, train, misleading
        self.k = cfg["data"]["window_k"]
        self.si = cfg["data"]["sample_interval"]
        self.stride = stride or (cfg["data"].get("train_stride", 1) if train else self.k)   # 평가: 겹치지 않는 윈도우
        self.chunks, self.feats, self.tables, self.index = [], [], [], []
        for c in (chunks if chunks is not None else load_chunks(cfg)):
            if c["split"] not in splits:
                continue
            fp, tp = feat_path(cfg, c["route"]), frames_path(cfg, c["route"])
            if not (os.path.exists(fp) and os.path.exists(tp)):
                continue
            df = pd.read_parquet(tp)
            feats = np.load(fp, mmap_mode="r")
            assert len(df) == feats.shape[0], (c["route"], len(df), feats.shape)
            ci = len(self.chunks)
            self.chunks.append(c); self.feats.append(feats); self.tables.append(df)
            n = len(df)
            span = (self.k - 1) * self.si
            nav = df["nav_id"].values
            rep = cfg["data"].get("turn_oversample", 1) if train else 1
            rep_pre = cfg["data"].get("preturn_oversample", 1) if train else 1
            # 회전 직전 프레임: 2.5 s 뒤 횡편차 > 1 m 인데 0.5 s 뒤는 아직 직진(< 0.2 m) → 지시문 없이는 맞출 수 없는 프레임 (GT 기반, 학습 샘플링에만 사용)
            preturn = (np.abs(df["wp_4x"].values) > 1.0) & (np.abs(df["wp_1x"].values) < 0.2) & (df["speed"].values > 1.0)
            for end in range(span, n, self.stride * self.si):
                self.index.append((ci, end))
                r = 1
                if rep > 1 and int(nav[end]) in TURN_IDS:      # 회전/차선변경 지시문 윈도우는 rep 배 반복
                    r = max(r, rep)
                if rep_pre > 1 and preturn[end]:
                    r = max(r, rep_pre)
                if r > 1:
                    self.index.extend([(ci, end)] * (r - 1))
        self.wp = [t[self.WP_COLS].values.astype(np.float32).reshape(-1, 5, 2) for t in self.tables]
        self.brake = [t["should_brake"].fillna(False).astype(np.float32).values if "should_brake" in t else np.zeros(len(t), np.float32) for t in self.tables]
        self.risk = []
        rc = cfg.get("risk", {})
        ttc_thr, ev_pre, ev_post = rc.get("ttc_thr", 3.0), rc.get("ev_pre", 10), rc.get("ev_post", 15)
        for t in self.tables:
            ttc = np.nanmin(np.stack([t[c].values.astype(float) if c in t else np.full(len(t), np.nan)
                                      for c in ("ttc_walker", "ttc_vehicle")]), 0)
            r_ttc = np.nan_to_num(ttc, nan=1e9) <= ttc_thr
            evt = t["ev_t"].values.astype(float) if "ev_t" in t else np.full(len(t), np.nan)
            r_ev = (~np.isnan(evt)) & (evt >= -ev_pre) & (evt <= ev_post)
            if rc.get("red_only"):   # 빨간불 + 정지해야 프레임만 위험으로
                red = t["red_present"].fillna(False).astype(bool).values if "red_present" in t else np.zeros(len(t), bool)
                br = t["should_brake"].fillna(False).astype(bool).values if "should_brake" in t else np.zeros(len(t), bool)
                self.risk.append((red & br).astype(np.int64)); continue
            if rc.get("inpath_file"):   # in-path 라벨 (전방 0~20 m, |lat|<2 m, TTC<=3 s) 로 대체
                if not hasattr(self, "_inpath"):
                    L = pd.read_parquet(rc["inpath_file"]); L = L[L.inpath == 1]
                    self._inpath = set(zip(L.chunk.astype(str), L.frame.astype(int)))
                ch = str(t["chunk"].iloc[0]); fr = t["frame"].values.astype(int)
                self.risk.append(np.array([(ch, int(f)) in self._inpath for f in fr], dtype=np.int64)); continue
            self.risk.append((r_ttc | r_ev).astype(np.int64))      # 1 = 위험 프레임 (TTC<=thr OR 사건창), 0 = 아님
        n_turn = sum(1 for ci, end in self.index if int(self.tables[ci]["nav_id"].values[end]) in TURN_IDS)
        self.turn_frac = n_turn / max(len(self.index), 1)
        pre = [(np.abs(t["wp_4x"].values) > 1.0) & (np.abs(t["wp_1x"].values) < 0.2) & (t["speed"].values > 1.0) for t in self.tables]
        self.preturn_frac = sum(1 for ci, end in self.index if pre[ci][end]) / max(len(self.index), 1)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ci, end = self.index[i]
        df, feats = self.tables[ci], self.feats[ci]
        frames = np.arange(end - (self.k - 1) * self.si, end + 1, self.si)
        f = torch.from_numpy(np.asarray(feats[frames], dtype=np.float32))          # (k,106,256)
        wp = torch.from_numpy(self.wp[ci][frames])                                    # (k,5,2)
        tp = torch.from_numpy(df[["tp_x", "tp_y"]].values[frames].astype(np.float32))  # (k,2)
        sp = torch.from_numpy(df["speed"].values[frames].astype(np.float32))          # (k,)
        last = df.iloc[end]
        nid = int(last["nav_id"])
        text = instruction_text(nid, last.get("nav_arg0"), template=None if self.train else 0, misleading=self.misleading)
        if self.risk_text and self.risk[ci][end] == 1: text = text + ' Caution: a pedestrian or vehicle may cut in ahead. Slow down and be ready to stop.'
        nid_eff = MISLEAD.get(nid, nid) if (self.misleading and nid >= 0) else nid
        return dict(feats=f, wp=wp, tp=tp, speed=sp, text=text, chunk_idx=ci, frames=torch.from_numpy(frames),
                    nav_cls=torch.tensor(nav_class(nid_eff)), risk_cls=torch.from_numpy(self.risk[ci][frames]),
                    nav=torch.tensor(int(nav_class(nid_eff) in (1, 2, 4, 5) or nid_eff in (48, 49))),
                    brake=torch.from_numpy(self.brake[ci][frames]))


def collate(batch):
    out = {k: torch.stack([b[k] for b in batch]) for k in ("feats", "wp", "tp", "speed", "frames", "nav_cls", "risk_cls", "brake", "nav")}
    out["text"] = [b["text"] for b in batch]
    out["chunk_idx"] = torch.tensor([b["chunk_idx"] for b in batch])
    return out
