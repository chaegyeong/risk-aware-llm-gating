import os, re, json, yaml

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand(v):
    if isinstance(v, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1), m.group(0)), v)
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return v


def load_config(path="configs/default.yaml"):
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if not os.path.isabs(path):
        path = os.path.join(here, path)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = _expand(cfg)
    # 환경변수가 없으면 패키지 상대 경로로 폴백 (로컬 테스트용)
    for k, default in [("data_root", os.path.join(here, "data")), ("runs_root", os.path.join(here, "runs"))]:
        if "${" in cfg["paths"][k]:
            cfg["paths"][k] = default
    return cfg


def load_chunks(cfg):
    p = os.path.join(cfg["paths"]["data_root"], os.environ.get("VG_CHUNKS", "chunks.json"))
    return json.load(open(p))


def chunk_name(route):
    return os.path.basename(route.rstrip("/"))


def raw_dir(cfg, route):
    return os.path.join(cfg["paths"]["data_root"], "raw", route.strip("/"))


def frames_path(cfg, route):
    return os.path.join(cfg["paths"]["data_root"], "frames", chunk_name(route) + ".parquet")


def feat_path(cfg, route):
    return os.path.join(cfg["paths"]["data_root"], "features", chunk_name(route) + ".npy")
