# -*- coding: utf-8 -*-
"""FastAPI 后端：把推理框架封装为可调用的 HTTP 服务。

启动：uvicorn server:app --host 0.0.0.0 --port 8000
接口：
  GET /reason?head=<实体>&relation=<关系>&top_k=<返回候选数>
  返回 Top-K 候选尾实体、得分、证据三元组与一致性分数。
"""

from fastapi import FastAPI, HTTPException

import config
import rag_check
import search
from kg import build_synthetic_graph
from embeddings import EmbeddingStore

app = FastAPI(title="知识图谱多跳推理框架")

KG = build_synthetic_graph()
STORE = EmbeddingStore(KG.entities, KG.relations, seed=config.RANDOM_SEED)
STORE.count_entity_freq(KG.triples)
STORE.align_with_triples(KG.triples)
STORE.calibrate()
WEIGHTS = {"w_g": 1.0, "w_h": 1.0, "explore": 1.414, "rag_weight": 1.0}


@app.get("/reason")
def reason(head: int, relation: int, top_k: int = 5):
    if head not in KG.entities or relation not in KG.relations:
        raise HTTPException(status_code=404, detail="实体或关系不存在")

    ranked, nodes = search.hybrid_search(KG, STORE, head, relation, WEIGHTS)
    evidence = rag_check.build_evidence_pool(KG, STORE, head, relation)

    predictions = []
    for tail, score in ranked[:top_k]:
        ok, consistency = rag_check.is_supported(STORE, head, relation, tail, evidence)
        predictions.append({
            "tail": tail,
            "score": round(float(score), 4),
            "supported": bool(ok),
            "consistency": round(float(consistency), 4),
        })

    return {
        "head": head,
        "relation": relation,
        "predictions": predictions,
        "evidence": [{"head": h, "relation": r, "tail": t} for (h, r, t), _ in evidence],
        "nodes_expanded": nodes,
    }


@app.get("/health")
def health():
    return {"status": "ok", "entities": len(KG.entities), "relations": len(KG.relations)}
