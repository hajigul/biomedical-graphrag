"""Streamlit front end for the Biomedical GraphRAG service.

This is a second interface over exactly the same engine as the FastAPI app:
the planner, retrieval, answering and audit code is imported unchanged. It
exists because Streamlit Community Cloud hosts it free, with no card and no
container registry.

Run locally with:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

# Allow running from a checkout without installing the package.
SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from biograph.api.graphview import graph_payload, render_graph_html  # noqa: E402
from biograph.config import get_settings  # noqa: E402

st.set_page_config(page_title="Biomedical GraphRAG", page_icon="🧬", layout="wide")

EXAMPLES = [
    "Which approved drugs target genes in the TCA Cycle pathway?",
    "What genes participate in the Apoptosis pathway?",
    "Which drugs treat breast cancer?",
    "Which pathways are affected by Acetylsalicylic acid?",
    "Which genes are associated with asthma?",
    "Which drugs treat Zyzzlebork syndrome?",
]


@st.cache_resource(show_spinner=False)
def load_services():
    """Download the dataset if needed, then build the engine once per process."""
    from biograph.data.hetionet import build_subgraph, download, write_subgraph
    from biograph.pipeline import build_services

    settings = get_settings()
    settings.ensure_dirs()

    if not (settings.processed_dir / "nodes.tsv.gz").exists():
        with st.spinner("Preparing the knowledge graph (first run only, ~1 minute)…"):
            nodes_path, edges_path = download(settings.raw_dir)
            nodes, edges, _ = build_subgraph(nodes_path, edges_path)
            write_subgraph(nodes, edges, settings.processed_dir)

    with st.spinner("Loading the graph…"):
        return build_services()


def badge(label: str, tone: str = "muted") -> str:
    colour = {"ok": "#3fb950", "warn": "#d29922", "bad": "#f85149",
              "muted": "#8b98a5"}[tone]
    return (f'<span style="font-size:12px;padding:3px 9px;border-radius:20px;'
            f'border:1px solid {colour};color:{colour};margin-right:6px;'
            f'display:inline-block">{label}</span>')


def main() -> None:
    services = load_services()
    stats = services.store.stats()

    st.title("Biomedical GraphRAG")
    st.caption("Cited answers over a biomedical knowledge graph. Every claim "
               "points to the graph edge or paper it came from.")

    with st.sidebar:
        st.subheader("What is loaded")
        st.metric("Nodes", f"{stats.nodes:,}")
        st.metric("Edges", f"{stats.edges:,}")
        st.metric("Abstracts", f"{stats.documents:,}")
        st.caption(f"store: {services.settings.store} · "
                   f"generator: {services.builder.llm.name}")
        st.divider()
        st.markdown(
            "**How it works**\n\n"
            "1. The question is parsed into an intent and an anchor entity\n"
            "2. A bounded graph traversal collects candidate paths\n"
            "3. Literature is fused in by reciprocal rank fusion\n"
            "4. The answer is written, then audited against its own evidence\n\n"
            "Questions naming something outside the graph are refused rather "
            "than answered from the nearest match.\n\n"
            "[Source code](https://github.com/hajigul/biomedical-graphrag)"
        )
        st.caption("Research demonstration. Not for clinical use. "
                   "Graph data: Hetionet v1.0 (Himmelstein et al., eLife 2017).")

    if "question" not in st.session_state:
        st.session_state.question = EXAMPLES[0]

    st.write("**Try one of these**")
    columns = st.columns(3)
    for index, example in enumerate(EXAMPLES):
        if columns[index % 3].button(example, key=f"ex{index}",
                                     use_container_width=True):
            st.session_state.question = example

    question = st.text_input("Your question", key="question")
    if not question.strip():
        return

    answer = services.builder.build(services.retriever.retrieve(question))
    audit = answer.audit

    st.markdown("### Answer")
    st.write(answer.answer)

    badges = [
        badge("abstained" if answer.abstained else "answered",
              "warn" if answer.abstained else "ok"),
        badge(f"intent: {answer.intent}"),
        badge(f"citations valid {audit.citation_validity:.0%}",
              "ok" if audit.citation_validity == 1 else "bad"),
        badge(f"grounded {audit.grounded_fraction:.0%}",
              "ok" if audit.grounded_fraction >= 0.8 else "warn"),
        badge("&lt;1 ms" if answer.elapsed_ms < 1 else f"{answer.elapsed_ms} ms"),
    ]
    if audit.unsupported_entities:
        badges.append(badge(f"{len(audit.unsupported_entities)} entity not in evidence",
                            "bad"))
    st.markdown("".join(badges), unsafe_allow_html=True)

    if not answer.evidence:
        return

    graph_tab, evidence_tab = st.tabs(["Graph", f"Evidence ({len(answer.evidence)})"])

    with graph_tab:
        payload = graph_payload(answer)
        if payload["nodes"]:
            components.html(render_graph_html(payload, height=430), height=520)
        else:
            st.info("This answer came from the literature only, so there is no "
                    "graph path to draw.")

    with evidence_tab:
        for item in answer.evidence:
            if item.kind == "graph" and item.nodes:
                parts = [item.nodes[0].name]
                for edge, node in zip(item.edges, item.nodes[1:], strict=False):
                    parts.append(f"—{edge.rel_type}→")
                    parts.append(node.name)
                body = " ".join(parts)
                suffix = f"  \n*{item.reason}*" if item.reason else ""
                st.markdown(f"`[{item.marker}]`  {body}{suffix}")
            else:
                document = item.document
                link = (f"  [PubMed](https://pubmed.ncbi.nlm.nih.gov/{document.pmid}/)"
                        if document else "")
                st.markdown(f"`[{item.marker}]`  {item.text}{link}")


main()
