# -*- coding: utf-8 -*-
"""Streamlit 前端：知识图谱多跳推理演示界面。

先启动后端：uvicorn server:app --port 8000
再启动前端：streamlit run app.py
左侧输入查询实体与关系，右侧展示候选尾实体、证据三元组与一致性；
页面底部展示消融实验对比结果。
"""

import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="知识图谱多跳推理框架", layout="wide")
st.title("知识图谱多跳推理框架 · 演示")

col_left, col_right = st.columns([1, 1])

with col_left:
    head = st.number_input("查询头实体", min_value=0, value=0, step=1)
    relation = st.number_input("查询关系", min_value=0, value=0, step=1)
    top_k = st.slider("返回候选数", 1, 10, 5)
    clicked = st.button("推理")

with col_right:
    if clicked:
        try:
            resp = requests.get(
                f"{API_BASE}/reason",
                params={"head": head, "relation": relation, "top_k": top_k},
                timeout=5,
            )
            data = resp.json()
            st.subheader("候选尾实体")
            for pred in data["predictions"]:
                st.write(
                    f"尾实体 {pred['tail']}｜得分 {pred['score']}｜"
                    f"一致性 {pred['consistency']}｜"
                    f"{'有证据支撑' if pred['supported'] else '低支撑'}"
                )
            st.subheader("证据三元组")
            for ev in data["evidence"]:
                st.write(f"({ev['head']}, {ev['relation']}, {ev['tail']})")
        except requests.RequestException:
            st.error("后端未连接，请先运行 uvicorn server:app --port 8000")

st.subheader("消融实验对比（合成基准离线结果）")
st.markdown(
    """
| 配置 | Hits@1 | Hits@5 | Recall | 扩展节点 | 候选规模 |
| --- | --- | --- | --- | --- | --- |
| 本文混合框架 | 0.0252 | 0.1102 | 1.0000 | 228.5 | 40.3 |
| 去遗传优化 | 0.0126 | 0.1024 | 1.0000 | 228.5 | 40.3 |
| 去检索校验 | 0.0079 | 0.0850 | 1.0000 | 228.5 | 40.3 |
| 纯 MCTS 基线 | 0.0016 | 0.1795 | 0.8992 | 171.8 | 19.5 |
"""
)
