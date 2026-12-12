"""CLI script wrapper for VeriGuard's 71-case Jailbreak, Obfuscation, Multi-Turn Crescendo & MCP Red-Team Suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from veriguard.security.benchmark import run_redteam_suite


def main() -> None:
    suite = PROJECT_ROOT / "eval" / "jailbreak_and_mcp_suite.jsonl"
    res = run_redteam_suite(suite, enable_onnx=False, enable_embed=False)
    out = PROJECT_ROOT / "eval" / "results" / "jailbreak_mcp_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
