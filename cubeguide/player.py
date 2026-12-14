"""Browser-only visualization of move states calculated and verified in Python."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_player(solution: dict) -> str:
    payload = json.dumps(solution).replace("<", "\\u003c")
    renderer = (ROOT / "cube-3d.js").read_text(encoding="utf-8").replace("</script", "<\\/script")
    template = (ROOT / "player.html").read_text(encoding="utf-8")
    return template.replace("/* CUBE_RENDERER */", renderer).replace("/* SOLUTION_DATA */", payload)
