import json
import re
import subprocess
from functools import cache
from pathlib import Path

from mhrag.config import RESULTS_DIR, ROOT

REPORT_DIR = ROOT / "report"
TEMPLATE = REPORT_DIR / "template.html"
PLACEHOLDER = re.compile(r"\{\{([^}]+)\}\}")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SECTIONS = ("metrics", "tokens")
MINUS = "−"


class Values:
    def __init__(self, folder: Path = RESULTS_DIR):
        self.folder = folder
        self.load = cache(self.read)

    def read(self, run: str) -> dict:
        return json.loads((self.folder / f"{run}.json").read_text(encoding="utf-8"))

    def find(self, run: str, key: str) -> float:
        if "+" in key:
            return sum(self.find(run, part) for part in key.split("+"))
        summary = self.load(run)
        if "/" in key:
            for name in key.split("/"):
                summary = summary[name]
            return summary
        kind, _, name = key.rpartition(":")
        for section in SECTIONS if "metrics" in summary else (None,):
            part = summary[section] if section else summary
            group = part.get("by_type", {}).get(f"{kind}_query", {}) if kind else part.get("overall", {})
            if name in group:
                return group[name]
        raise KeyError(f"в {run} нет {key}")

    def pair(self, run: str, metric: str, baseline: str, baseline_metric: str) -> dict:
        wanted = (run, metric, baseline, baseline_metric)
        for row in self.load("fusion-bootstrap")["pairs"]:
            if (row["run"], row["metric"], row["baseline"], row["baseline_metric"]) == wanted:
                return row
        raise KeyError(f"нет интервала {wanted}")


def signed(value: float, digits: int = 3) -> str:
    return f"{value:+.{digits}f}".replace("-", MINUS)


def replace(match: re.Match, values: Values) -> str:
    head, *rest = match.group(1).split("|")
    if head == "pair":
        row, digits = values.pair(*rest[:4]), int(rest[4]) if len(rest) > 4 else 3
        shown, low, high = (signed(row[name], digits) for name in ("difference", "low", "high"))
        return f"{shown} (от {low} до {high})"
    key, digits = rest[0], int(rest[1]) if len(rest) > 1 else 3
    return f"{values.find(head, key):.{digits}f}"


def render(template: str, values: Values) -> str:
    return PLACEHOLDER.sub(lambda match: replace(match, values), template)


def main() -> None:
    page = REPORT_DIR / "report.html"
    target = REPORT_DIR / "report.pdf"
    page.write_text(render(TEMPLATE.read_text(encoding="utf-8"), Values()), encoding="utf-8")
    options = ["--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={target}"]
    subprocess.run([CHROME, *options, page.as_uri()], check=True, capture_output=True)
    print(page)
    print(target)


if __name__ == "__main__":
    main()
