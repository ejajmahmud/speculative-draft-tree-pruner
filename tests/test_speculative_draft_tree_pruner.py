"""Unit tests for speculative-draft-tree-pruner."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from speculative_draft_tree_pruner import (
    DraftNode,
    DraftTreePrunerError,
    PrunerConfig,
    compute_expected_tau,
    prune_draft_tree,
)
from speculative_draft_tree_pruner.cli import main as cli_main


class TestSpeculativeDraftTreePruner(unittest.TestCase):
    def _sample_tree(self):
        return [
            DraftNode(0, None, 1, "<bos>", 0.0, 0),
            DraftNode(1, 0, 10, "the", -0.1, 1),
            DraftNode(2, 0, 11, "a", -2.2, 1),
            DraftNode(3, 1, 20, " quick", -0.15, 2),
            DraftNode(4, 1, 21, " slow", -1.9, 2),
            DraftNode(5, 3, 30, " fox", -0.2, 3),
            DraftNode(6, 2, 31, " dog", -0.2, 2),
        ]

    def test_pruning_preserves_high_prob_connected_spine(self):
        plan = prune_draft_tree(
            self._sample_tree(),
            PrunerConfig(max_verify_nodes=3, max_depth=3),
        )
        self.assertEqual(plan.kept_verify_nodes, 3)
        self.assertEqual(set(plan.kept_node_ids), {1, 3, 5})
        self.assertGreater(plan.tau_retention_ratio, 0.85)
        self.assertGreater(plan.verify_efficiency_gain, 1.5)

    def test_depth_cap_filters_deep_nodes(self):
        plan = prune_draft_tree(
            self._sample_tree(),
            PrunerConfig(max_verify_nodes=10, max_depth=2),
        )
        self.assertNotIn(5, plan.kept_node_ids)
        self.assertIn(5, plan.pruned_node_ids)

    def test_min_cum_log_prob_threshold(self):
        plan = prune_draft_tree(
            self._sample_tree(),
            PrunerConfig(max_verify_nodes=10, max_depth=4, min_cum_log_prob=-1.0),
        )
        # Only nodes 1 (-0.1), 3 (-0.25), 5 (-0.45) survive min_cum_log_prob=-1.0
        self.assertEqual(set(plan.kept_node_ids), {1, 3, 5})

    def test_compute_expected_tau_subset(self):
        tree = self._sample_tree()
        full_tau = compute_expected_tau(tree)
        spine_tau = compute_expected_tau(tree, active_ids={0, 1, 3})
        self.assertGreater(full_tau, spine_tau)
        self.assertGreater(spine_tau, 1.0)

    def test_invalid_trees_raise_error(self):
        with self.assertRaises(DraftTreePrunerError):
            prune_draft_tree([])
        with self.assertRaises(DraftTreePrunerError):
            DraftNode(0, None, 1, "x", 0.5, 0)
        with self.assertRaises(DraftTreePrunerError):
            prune_draft_tree([
                DraftNode(0, None, 1, "root", 0.0, 0),
                DraftNode(1, 99, 2, "orphan", -0.1, 1),
            ])
        with self.assertRaises(DraftTreePrunerError):
            prune_draft_tree([
                DraftNode(0, None, 1, "r1", 0.0, 0),
                DraftNode(1, None, 2, "r2", 0.0, 0),
            ])

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["demo"])
        self.assertEqual(data["plan"]["kept_verify_nodes"], 4)

        payload = {
            "config": {"max_verify_nodes": 2, "max_depth": 2},
            "nodes": [
                {"node_id": 0, "parent_id": None, "token_id": 1, "token_text": "<bos>", "log_prob": 0.0, "depth": 0},
                {"node_id": 1, "parent_id": 0, "token_id": 2, "token_text": "hi", "log_prob": -0.1, "depth": 1},
                {"node_id": 2, "parent_id": 1, "token_id": 3, "token_text": "!", "log_prob": -0.2, "depth": 2},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tree.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            res = json.loads(out.getvalue())
            self.assertEqual(res["kept_node_ids"], [1, 2])


if __name__ == "__main__":
    unittest.main()
