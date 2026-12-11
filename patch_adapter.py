import re
def sub(path, old, new, count=1):
    s = open(path).read(); assert s.count(old) >= 1, f"anchor not found in {path}: {old[:60]}"
    open(path, "w").write(s.replace(old, new, count)); print("patched", path)

# 1) SlowPath: 두 번째 LoRA ("risk") 추가 + 전환 메서드
sub("vlmgate/model.py",
    "dtype=torch.bfloat16, tiny_test=False, risk_channel=False):",
    "dtype=torch.bfloat16, tiny_test=False, risk_channel=False, risk_adapter=False):")
sub("vlmgate/model.py",
    """                                                           bias="none", task_type="CAUSAL_LM"))
""",
    """                                                           bias="none", task_type="CAUSAL_LM"))
            if risk_adapter:   # 위험 전용 두 번째 adapter (주행 adapter 'default' 와 분리)
                self.llm.add_adapter("risk", LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                                        bias="none", task_type="CAUSAL_LM"))
                self.llm.set_adapter("default")
        self.risk_adapter = bool(lora and risk_adapter)
""")
sub("vlmgate/model.py",
    "    def embed_text(self, texts, device):",
    """    def use_adapter(self, name):
        if self.risk_adapter: self.llm.set_adapter(name)

    def embed_text(self, texts, device):""")

# 2) AdaDriveV2: cfg model.risk_adapter 전달 + 선택기 + step 에서 adapter 선택
sub("vlmgate/model_v2.py",
    'm["lora_alpha"], m["lora_dropout"], llm_dtype, tiny_test=tiny_test)',
    'm["lora_alpha"], m["lora_dropout"], llm_dtype, tiny_test=tiny_test, risk_adapter=m.get("risk_adapter", False))\n'
    '        self.sel_w, self.sel_b, self.sel_thr = None, 0.0, 0.5   # adapter 선택기 (f\' 평균 → p_risk), 서버에서 로드')
sub("vlmgate/model_v2.py",
    """        if call.any():
            fpp = self.slow(state["buf"].stack(), texts)[:, -1]""",
    """        p_sel = None
        if self.sel_w is not None and self.slow.risk_adapter:          # 호출된 프레임에서만 adapter 선택
            p_sel = torch.sigmoid(fp.float().mean(1) @ self.sel_w + self.sel_b)
            self.slow.use_adapter("risk" if float(p_sel[0]) > self.sel_thr else "default")
        if call.any():
            fpp = self.slow(state["buf"].stack(), texts)[:, -1]""")
sub("vlmgate/model_v2.py",
    '        out = dict(wp=W, theta=theta, pi=pi, call=call)',
    '        out = dict(wp=W, theta=theta, pi=pi, call=call)\n        if p_sel is not None: out["p_sel"] = p_sel')

# 3) data.py: risk.inpath_file 이 있으면 in-path 라벨을 r 로 사용
sub("vlmgate/data.py",
    "            self.risk.append((r_ttc | r_ev).astype(np.int64))      # 1 = 위험 프레임 (TTC<=thr OR 사건창), 0 = 아님",
    """            if rc.get("inpath_file"):   # in-path 라벨 (전방 0~20 m, |lat|<2 m, TTC<=3 s) 로 대체
                if not hasattr(self, "_inpath"):
                    L = pd.read_parquet(rc["inpath_file"]); L = L[L.inpath == 1]
                    self._inpath = set(zip(L.chunk.astype(str), L.frame.astype(int)))
                ch = str(t["chunk"].iloc[0]); fr = t["frame"].values.astype(int)
                self.risk.append(np.array([(ch, int(f)) in self._inpath for f in fr], dtype=np.int64)); continue
            self.risk.append((r_ttc | r_ev).astype(np.int64))      # 1 = 위험 프레임 (TTC<=thr OR 사건창), 0 = 아님""")
s = open("vlmgate/data.py").read()
if "import pandas as pd" not in s: open("vlmgate/data.py", "w").write("import pandas as pd\n" + s)

# 4) train_v2.py: --train-only risk_lora → 위험 adapter 만 학습
sub("vlmgate/train_v2.py",
    '    ap.add_argument("--risk-only", action="store_true"',
    '    ap.add_argument("--train-only", default=None, choices=[None, "risk_lora"], help="risk_lora: 위험 adapter(lora_*.risk.*) 만 학습, 나머지 전부 동결")\n'
    '    ap.add_argument("--risk-only", action="store_true"')
sub("vlmgate/train_v2.py",
    "    n_pl = sum(p.numel() for p in model.planner.parameters())",
    """    if args.train_only == "risk_lora":
        model.slow.use_adapter("risk")
        for n, p in model.named_parameters():
            p.requires_grad_(("lora_" in n) and (".risk." in n))
        log(f"train-only risk_lora: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f} M params")
    n_pl = sum(p.numel() for p in model.planner.parameters())""")
print("ALL OK")
