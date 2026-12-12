from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

def load_config():
    with open(ROOT / "configs" / "config.yaml") as f:
        return yaml.safe_load(f)

CFG = load_config()

def path(name: str) -> Path:
    """Return an absolute path for a key in config.yaml, e.g. path('raw')."""
    p = ROOT / CFG["paths"][name]
    p.mkdir(parents=True, exist_ok=True)
    return p