import torch, inspect, os
from vlmgate.model_v2 import AdaDriveV2
ck = torch.load("runs/L2/ep1.pt", map_location="cpu"); cfg = ck["cfg"]
model = AdaDriveV2(cfg).eval(); model.load_state_dict(ck["model"], strict=False)
init = [getattr(model, n) for n in dir(model) if callable(getattr(model, n, None)) and n not in ("forward", "step")
        and not n.startswith("_") and "PMFBuffer(self.k" in (inspect.getsource(getattr(model, n)) if inspect.ismethod(getattr(model, n)) else "")][0]
st = init(1, "cpu"); text = ["Turn right at the next intersection."]
feat = lambda: torch.randn(1, 106, 256); sp = torch.tensor([3.0])
tok = {}
h = model.slow.llm.register_forward_pre_hook(lambda m, a, k: tok.update(T=(k.get("inputs_embeds") if k.get("inputs_embeds") is not None else a[0]).shape[1]), with_kwargs=True)
with torch.no_grad():
    for _ in range(12): model.step(st, feat(), sp, text, mode="fast")
    try:
        from torch.utils.flop_counter import FlopCounterMode
        res = {}
        for mode in ["fast", "llm"]:
            fc = FlopCounterMode(display=False)
            with fc: model.step(st, feat(), sp, text, mode=mode)
            res[mode] = fc.get_total_flops() / 1e9
        print("FLOP 카운터: 빠른 경로 1프레임 %.2f GFLOPs | LLM 호출 프레임 %.2f GFLOPs | 호출 1회 추가분 %.2f GFLOPs" % (res["fast"], res["llm"], res["llm"] - res["fast"]))
    except Exception as e:
        print("FLOP 카운터 사용 불가:", type(e).__name__, e); model.step(st, feat(), sp, text, mode="llm")
h.remove()
n = sum(p.numel() for nme, p in model.slow.llm.named_parameters() if "embed_tokens" not in nme and "lm_head" not in nme)
print("근사: LLM 비임베딩 파라미터 %.2fB × 입력 토큰 %d × 2 = %.1f GFLOPs/호출" % (n / 1e9, tok.get("T", -1), 2 * n * tok.get("T", 0) / 1e9))
print("torch", torch.__version__)
