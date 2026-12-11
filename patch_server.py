def sub(path, old, new):
    s = open(path).read(); assert old in s, f"anchor not found: {old[:60]}"
    open(path, "w").write(s.replace(old, new, 1)); print("patched", path)
P = "cl/model_server_v2.py"
sub(P, '        miss, unexp = self.model.load_state_dict(ck["model"], strict=False)',
       '''        miss, unexp = self.model.load_state_dict(ck["model"], strict=False)
        if a.adapter_sel:   # adapter 선택기 (npz: w (D,), b) → 호출 시 p_risk>thr 면 위험 adapter
            z = np.load(a.adapter_sel); self.model.sel_w = torch.tensor(z["w"], dtype=torch.float32, device="cuda")
            self.model.sel_b, self.model.sel_thr = float(z["b"]), a.sel_thr
            print(f"[server] adapter selector {a.adapter_sel} thr={a.sel_thr}", flush=True)
        if a.adapter:       # 고정 adapter (오라클/상한 실험용)
            self.model.slow.use_adapter(a.adapter); print(f"[server] fixed adapter {a.adapter}", flush=True)''')
sub(P, '"brake_p": float(o["brake_p"][0]) if "brake_p" in o else 0.0}',
       '"brake_p": float(o["brake_p"][0]) if "brake_p" in o else 0.0,\n                     "p_sel": float(o["p_sel"][0]) if "p_sel" in o else -1.0}')
sub(P, '    ap.add_argument("--port", type=int, required=True)',
       '''    ap.add_argument("--adapter-sel", default=None, help="선택기 npz (w,b). 호출 프레임에서 p_risk>thr 면 risk adapter")
    ap.add_argument("--sel-thr", type=float, default=0.5)
    ap.add_argument("--adapter", default=None, choices=[None, "default", "risk"], help="adapter 고정")
    ap.add_argument("--port", type=int, required=True)''')
# agent 로그에 p_sel 기록
A = "cl/gate_agent.py"
sub(A, 'brake_p=round(float(r.get("brake_p", 0.0)), 3),',
       'brake_p=round(float(r.get("brake_p", 0.0)), 3), p_sel=round(float(r.get("p_sel", -1.0)), 3),')
print("ALL OK")
