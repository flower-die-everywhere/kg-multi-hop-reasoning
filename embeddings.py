# -*- coding: utf-8 -*-
"""实体/关系嵌入、小样本特征校准与语义相似度。

说明：
  - 默认使用固定种子的随机向量作为离线演示嵌入；
  - 生产环境可接入 BERT / SentenceTransformer 等预训练语言模型，对实体与关系
    的自然语言描述编码后作为语义先验，见 encode_with_llm 的惰性导入接口；
  - 小样本校准：对低频实体嵌入向全局均值收缩，并做 L2 归一化，抑制样本不足
    导致的表征偏移。
"""

import random

import numpy as np

import config


def _l2_normalize(mat):
    norm = np.linalg.norm(mat, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return mat / norm


class EmbeddingStore:
    def __init__(self, entities, relations, seed=config.RANDOM_SEED,
                 llm_model_name=None):
        rng = np.random.default_rng(seed)
        self.entities = list(entities)
        self.relations = list(relations)
        self.entity_index = {e: i for i, e in enumerate(self.entities)}
        self.relation_index = {r: i for i, r in enumerate(self.relations)}

        if llm_model_name:
            # 可选：接入预训练语言模型编码实体/关系描述。
            # 需安装 torch 与 sentence-transformers；未安装时降级随机嵌入。
            self.entity_emb = self._encode_with_llm(entities, llm_model_name, rng)
            self.relation_emb = self._encode_with_llm(relations, llm_model_name, rng)
        else:
            self.entity_emb = rng.normal(size=(len(self.entities), config.EMBED_DIM))
            self.relation_emb = rng.normal(size=(len(self.relations), config.EMBED_DIM))

        self.entity_freq = np.ones(len(self.entities))

    @staticmethod
    def _encode_with_llm(keys, model_name, rng):
        """惰性导入 SentenceTransformer；依赖缺失时返回随机向量并提示。"""
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name)
            texts = [str(k) for k in keys]
            vecs = model.encode(texts, normalize_embeddings=True)
            return np.asarray(vecs, dtype=float)
        except Exception as exc:  # noqa: BLE001 - 降级路径，依赖可选
            print(f"[embeddings] LLM 编码不可用，降级随机嵌入：{exc}")
            return rng.normal(size=(len(keys), config.EMBED_DIM))

    def count_entity_freq(self, triples):
        """统计实体在三元组中的出现频次，供小样本校准使用。"""
        freq = np.zeros(len(self.entities))
        for h, _, t in triples:
            if h in self.entity_index:
                freq[self.entity_index[h]] += 1
            if t in self.entity_index:
                freq[self.entity_index[t]] += 1
        self.entity_freq = freq

    def align_with_triples(self, triples, alpha=0.6):
        """按三元组把实体嵌入朝其相连关系原型靠拢，形成可区分的语义信号。

        真实数据集上该对齐由预训练语言模型编码实体/关系描述完成；离线合成
        基准用规则对齐模拟这一语义先验。
        """
        rel_by_entity = {e: [] for e in self.entities}
        for h, r, t in triples:
            rel_by_entity.setdefault(h, []).append(r)
            rel_by_entity.setdefault(t, []).append(r)
        for e, rs in rel_by_entity.items():
            if not rs:
                continue
            proto = np.mean([self.relation_emb[self.relation_index[x]] for x in rs], axis=0)
            i = self.entity_index[e]
            self.entity_emb[i] = (1 - alpha) * self.entity_emb[i] + alpha * proto

    def calibrate(self, low_freq_threshold=3, shrink=0.5):
        """对低频实体嵌入向全局均值收缩，缓解小样本分布偏移。

        shrink 越大，低频实体越靠近全局均值；高频实体保持自身表示。
        """
        freq = self.entity_freq
        global_mean = self.entity_emb.mean(axis=0, keepdims=True)
        low = freq < low_freq_threshold
        for i in range(len(self.entities)):
            if low[i]:
                alpha = shrink * (1.0 - min(freq[i], low_freq_threshold) / low_freq_threshold)
                self.entity_emb[i] = (1 - alpha) * self.entity_emb[i] + alpha * global_mean[0]
        self.entity_emb = _l2_normalize(self.entity_emb)
        self.relation_emb = _l2_normalize(self.relation_emb)

    def entity_vec(self, entity):
        return self.entity_emb[self.entity_index[entity]]

    def relation_vec(self, relation):
        return self.relation_emb[self.relation_index[relation]]

    def semantic_score(self, entity_a, entity_b):
        """两实体嵌入余弦相似度，作为搜索启发式 h 的语义先验。"""
        va, vb = self.entity_vec(entity_a), self.entity_vec(entity_b)
        return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-8))

    def relation_match(self, entity, relation):
        """实体与关系的语义匹配分。"""
        v_e, v_r = self.entity_vec(entity), self.relation_vec(relation)
        return float(np.dot(v_e, v_r) / (np.linalg.norm(v_e) * np.linalg.norm(v_r) + 1e-8))
