import os
from pathlib import Path

ROOT = Path(os.environ.get("MHRAG_ROOT") or Path(__file__).resolve().parents[2])
DATA_DIR = ROOT / "data" / "raw"
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "results"
SPLIT_FILE = ROOT / "splits" / "split.json"

KS = (4, 10)
BUDGETS = (250, 500, 1000, 2000, 4000)
DEPTH = 50
CHUNK_SIZE = 256
CHUNK_OVERLAP = 48
LLM_VARIABLES = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")


def parse_env(text: str) -> dict[str, str]:
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.removeprefix("export ").split("=", 1)
        values[name.strip()] = value.strip().strip("\"'")
    return values


def load_env(start: Path = ROOT) -> dict[str, str]:
    start = Path(start).resolve()
    file = next((p / ".env" for p in (start, *start.parents) if (p / ".env").is_file()), None)
    values = parse_env(file.read_text(encoding="utf-8")) if file else {}
    return {name: os.environ.get(name) or values.get(name, "") for name in LLM_VARIABLES}
