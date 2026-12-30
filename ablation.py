# -*- coding: utf-8 -*-
"""消融实验：在合成基准图谱上对比四种配置。

配置：
  1) 本文混合框架（A*/MCTS + 遗传优化 + 小样本校准 + 检索校验）
  2) 去遗传优化（w/o Genetic，固定默认权重）
  3) 去检索校验（w/o RAG）
  4) 纯 MCTS 基线（MCTS only）

结果写入 results/ablation_summary.json，并在终端打印对比表。
"""

import json
import os

import config
from kg import build_synthetic_graph, build_query_samples
from embeddings import EmbeddingStore
from framework import run_pipeline


CONFIGS = [
    ("本文混合框架", dict(use_genetic=True, use_rag=True, mcts_only=False)),
    ("去遗传优化", dict(use_genetic=False, use_rag=True, mcts_only=False)),
    ("去检索校验", dict(use_genetic=True, use_rag=False, mcts_only=False)),
    ("纯 MCTS 基线", dict(use_genetic=False, use_rag=False, mcts_only=True)),
]


def main():
    kg = build_synthetic_graph()
    store = EmbeddingStore(kg.entities, kg.relations, seed=config.RANDOM_SEED)
    store.count_entity_freq(kg.triples)
    store.align_with_triples(kg.triples)
    samples = build_query_samples(kg)
    print(f"查询样本数：{len(samples)}")

    results = []
    for name, opts in CONFIGS:
        metrics = run_pipeline(kg, store, samples, **opts)
        metrics["配置"] = name
        results.append(metrics)
        print(name, metrics)

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ablation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 终端对比表
    cols = ["Hits@1", "Hits@5", "Recall", "avg_nodes", "avg_candidates"]
    print("\n配置 | " + " | ".join(cols))
    for m in results:
        print(m["配置"] + " | " + " | ".join(str(m[c]) for c in cols))


if __name__ == "__main__":
    main()
