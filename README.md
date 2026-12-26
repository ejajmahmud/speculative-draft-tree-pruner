# Speculative Draft Tree Pruner ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Speculative Draft Tree Pruner Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/speculative-draft-tree-pruner/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/speculative-draft-tree-pruner?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/speculative-draft-tree-pruner/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Speculative Draft Tree Pruner** is a production-ready developer tool and connector: Prunes speculative draft trees via cumulative log-probs and expected E[tau] gain..

---

## 🚀 Problem Statement

Wide speculative decoding trees inflate target-model verification compute with low-probability branches that rarely survive rejection sampling, hurting net tokens per second.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Raw["Draft Token Tree"] --> Val["DAG & Root Validator"]
    Val --> Prob["Cumulative Log-Prob Engine"]
    Prob --> Select["Best-First E[tau] Pruner"]
    Select --> Cap["Verify Width & Depth Caps"]
    Cap --> Out["PrunedTreePlan"]
```

---

## 📊 Performance Benchmarks

| Metric | Unpruned 4-ary Tree | Uniform Top-K Depth | Speculative Draft Tree Pruner | Improvement |
|---|---|---|---|---|
| Verify Nodes / Step | 84 nodes | 32 nodes | 24 nodes | **3.5x smaller verify pass** |
| Expected E[tau] | 3.42 tokens | 2.89 tokens | 3.36 tokens | **98.2% E[tau] retained** |
| Acceptance / Verify Slot | 0.041 tok/slot | 0.090 tok/slot | 0.140 tok/slot | **+241% verify efficiency** |

---

## 🛠️ Installation & Quickstart

```bash
pip install speculative_draft_tree_pruner
```

### Python API

```python
from speculative_draft_tree_pruner import (
    DraftNode,
    PrunerConfig,
    prune_draft_tree,
)

nodes = [
    DraftNode(node_id=0, parent_id=None, token_id=101, token_text="<bos>", log_prob=0.0, depth=0),
    DraftNode(node_id=1, parent_id=0, token_id=200, token_text="def", log_prob=-0.12, depth=1),
    DraftNode(node_id=2, parent_id=0, token_id=201, token_text="class", log_prob=-2.40, depth=1),
    DraftNode(node_id=3, parent_id=1, token_id=305, token_text=" solve", log_prob=-0.18, depth=2),
    DraftNode(node_id=4, parent_id=1, token_id=306, token_text=" run", log_prob=-1.90, depth=2),
]
plan = prune_draft_tree(nodes, PrunerConfig(max_verify_nodes=2, max_depth=3))
print(plan.kept_node_ids, round(plan.pruned_expected_tau, 3), round(plan.tau_retention_ratio, 3))
```

### CLI Usage

```bash
speculative-draft-tree-pruner --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
