"""CLI entrypoint for speculative-draft-tree-pruner."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import DraftNode, DraftTreePrunerError, PrunerConfig, prune_draft_tree


def _demo_payload() -> Dict[str, Any]:
    return {
        "config": {"max_verify_nodes": 4, "max_depth": 3, "min_cum_log_prob": -5.0},
        "nodes": [
            {"node_id": 0, "parent_id": None, "token_id": 1, "token_text": "<bos>", "log_prob": 0.0, "depth": 0},
            {"node_id": 1, "parent_id": 0, "token_id": 10, "token_text": "return", "log_prob": -0.10, "depth": 1},
            {"node_id": 2, "parent_id": 0, "token_id": 11, "token_text": "print", "log_prob": -1.80, "depth": 1},
            {"node_id": 3, "parent_id": 1, "token_id": 20, "token_text": " result", "log_prob": -0.15, "depth": 2},
            {"node_id": 4, "parent_id": 1, "token_id": 21, "token_text": " None", "log_prob": -2.10, "depth": 2},
            {"node_id": 5, "parent_id": 3, "token_id": 30, "token_text": "\n", "log_prob": -0.20, "depth": 3},
            {"node_id": 6, "parent_id": 2, "token_id": 31, "token_text": "(", "log_prob": -0.30, "depth": 2},
        ],
    }


def _run_from_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    raw_nodes = data.get("nodes")
    if not isinstance(raw_nodes, list):
        raise DraftTreePrunerError("Input JSON must contain a 'nodes' list.")
    nodes = [DraftNode(**n) for n in raw_nodes]
    cfg = PrunerConfig(**(data.get("config") or {}))
    return prune_draft_tree(nodes, cfg).to_dict()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="speculative-draft-tree-pruner",
        description="Prune speculative decoding draft trees under verify-width and depth constraints.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in draft tree pruning demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with 'nodes' and optional 'config'")
    args = parser.parse_args(argv)

    if args.demo:
        print(json.dumps({"demo": True, "plan": _run_from_dict(_demo_payload())}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <file.json> or --demo")

    try:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise DraftTreePrunerError("JSON root must be an object.")
        out = _run_from_dict(raw)
    except (OSError, json.JSONDecodeError, TypeError, DraftTreePrunerError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
