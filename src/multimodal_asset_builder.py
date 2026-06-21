"""Build cybersecurity visual/table assets for multimodal retrieval."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from .graph_builder import ThreatKnowledgeGraph
from .ocr_glm import GLMOCRClient
from .utils import OUTPUTS_DIR


@dataclass(slots=True)
class MultimodalAsset:
    """One retrievable multimodal asset derived from the threat graph."""

    asset_id: str
    modality: str
    title: str
    description: str
    file_path: str
    tags: list[str]
    linked_node_ids: list[str]
    ocr_text: str = ""
    ocr_status: str = "not_run"
    ocr_error: str = ""

    def retrieval_record(self) -> dict[str, Any]:
        """Convert visual/table asset into a text-retrievable record."""
        text = "\n".join(
            [
                f"Asset Title: {self.title}",
                f"Modality: {self.modality}",
                f"Description: {self.description}",
                f"Tags: {', '.join(self.tags)}",
                f"Linked Nodes: {', '.join(self.linked_node_ids[:30])}",
                f"File Path: {self.file_path}",
                f"OCR Status: {self.ocr_status}",
                f"OCR Error: {self.ocr_error}",
            ]
        ).strip()
        if self.ocr_text.strip():
            text = f"{text}\nOCR Text:\n{self.ocr_text.strip()}"

        return {
            "id": self.asset_id,
            "text": text,
            "metadata": {
                "asset_id": self.asset_id,
                "modality": self.modality,
                "title": self.title,
                "file_path": self.file_path,
                "tags": self.tags,
                "linked_node_ids": self.linked_node_ids,
                "ocr_text": self.ocr_text,
                "ocr_status": self.ocr_status,
                "ocr_error": self.ocr_error,
            },
        }


def _save_figure(fig: plt.Figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _build_threat_actor_relationship_asset(graph: ThreatKnowledgeGraph, output_dir: Path) -> MultimodalAsset:
    view = graph.threat_actor_relationship_graph()
    graph_nx = nx.DiGraph()
    for node in view.get("nodes", []):
        graph_nx.add_node(node["id"], name=node.get("name", node["id"]), entity=node.get("entity_type", "Other"))
    for edge in view.get("edges", []):
        graph_nx.add_edge(edge["source"], edge["target"], relationship=edge.get("relationship", "related-to"))

    fig, ax = plt.subplots(figsize=(12, 8))
    if graph_nx.number_of_nodes() > 0:
        pos = nx.spring_layout(graph_nx, seed=42, k=1.0 / max(1, graph_nx.number_of_nodes() ** 0.5))
        entity_palette = {
            "Threat Actor": "#c0392b",
            "Malware": "#d35400",
            "Tool": "#2980b9",
            "Technique": "#16a085",
            "Campaign": "#8e44ad",
            "Organization": "#2c3e50",
        }
        node_colors = [
            entity_palette.get(graph_nx.nodes[node].get("entity", "Other"), "#7f8c8d")
            for node in graph_nx.nodes
        ]
        nx.draw_networkx_nodes(graph_nx, pos, node_size=700, node_color=node_colors, ax=ax, alpha=0.9)
        nx.draw_networkx_edges(graph_nx, pos, ax=ax, alpha=0.6, arrows=True, arrowsize=14)
        labels = {node: graph_nx.nodes[node].get("name", node)[:24] for node in graph_nx.nodes}
        nx.draw_networkx_labels(graph_nx, pos, labels=labels, font_size=8, ax=ax)
    ax.set_title("Threat Actor Relationship Graph (Actor-Centric Projection)")
    ax.axis("off")

    figure_path = output_dir / "multimodal_threat_actor_relationship_graph.png"
    saved_path = _save_figure(fig, figure_path)
    linked_nodes = [node.get("id", "") for node in view.get("nodes", []) if node.get("id")]
    return MultimodalAsset(
        asset_id="mm_asset_actor_relationship_graph",
        modality="image",
        title="Threat Actor Relationship Graph",
        description=(
            "Actor-centered relationship graph linking threat actors to campaigns, malware, "
            "tools, and ATT&CK techniques."
        ),
        file_path=saved_path,
        tags=["threat-actor", "relationship-graph", "campaign", "malware", "technique"],
        linked_node_ids=linked_nodes,
    )


def _build_campaign_analysis_asset(graph: ThreatKnowledgeGraph, output_dir: Path) -> MultimodalAsset:
    view = graph.campaign_analysis_graph()
    df_edges = pd.DataFrame(view.get("edges", []))
    top_relationships = (
        df_edges["relationship"].value_counts().head(8).to_dict()
        if not df_edges.empty and "relationship" in df_edges
        else {}
    )

    fig, ax = plt.subplots(figsize=(11, 5))
    if top_relationships:
        pd.Series(top_relationships).sort_values().plot(kind="barh", ax=ax, color="#34495e")
        ax.set_xlabel("Count")
        ax.set_ylabel("Relationship Type")
    else:
        ax.text(0.5, 0.5, "No campaign relationships available.", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title("Campaign Relationship Distribution")

    figure_path = output_dir / "multimodal_campaign_relationship_distribution.png"
    saved_path = _save_figure(fig, figure_path)
    linked_nodes = [node.get("id", "") for node in view.get("nodes", []) if node.get("id")]
    return MultimodalAsset(
        asset_id="mm_asset_campaign_analysis_chart",
        modality="image",
        title="Campaign Relationship Distribution",
        description=(
            "Bar chart summarizing dominant relationship types around campaign entities. "
            "Useful for campaign behavior profiling."
        ),
        file_path=saved_path,
        tags=["campaign", "analysis", "relationship-distribution"],
        linked_node_ids=linked_nodes,
    )


def _build_cve_assets(graph: ThreatKnowledgeGraph, output_dir: Path) -> list[MultimodalAsset]:
    view = graph.cve_linkage_graph()
    rows: list[dict[str, str]] = []
    node_lookup = {node.get("id", ""): node for node in view.get("nodes", [])}

    for edge in view.get("edges", []):
        source = edge.get("source", "")
        target = edge.get("target", "")
        source_name = node_lookup.get(source, {}).get("name", source)
        source_entity = node_lookup.get(source, {}).get("entity_type", "Other")
        cve_name = node_lookup.get(target, {}).get("name", target)
        rows.append(
            {
                "source_id": source,
                "source_name": source_name,
                "source_entity_type": source_entity,
                "cve_node_id": target,
                "cve_id": cve_name,
                "relationship": edge.get("relationship", "related-to"),
            }
        )

    table_df = pd.DataFrame(rows)
    csv_path = output_dir / "multimodal_cve_linkage_table.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    table_df.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    if not table_df.empty:
        top_cves = table_df["cve_id"].value_counts().head(12).sort_values()
        top_cves.plot(kind="barh", ax=ax, color="#c0392b")
        ax.set_xlabel("Number of Linked Entities")
        ax.set_ylabel("CVE")
    else:
        ax.text(0.5, 0.5, "No CVE links available.", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title("CVE Linkage Frequency")
    chart_path = output_dir / "multimodal_cve_linkage_frequency.png"
    saved_chart_path = _save_figure(fig, chart_path)

    linked_nodes = [node.get("id", "") for node in view.get("nodes", []) if node.get("id")]
    table_asset = MultimodalAsset(
        asset_id="mm_asset_cve_table",
        modality="table",
        title="CVE Linkage Table",
        description=(
            "Tabular mapping from ATT&CK entities to CVE nodes extracted from references. "
            "Supports vulnerability correlation analysis."
        ),
        file_path=str(csv_path),
        tags=["cve", "table", "vulnerability", "linkage"],
        linked_node_ids=linked_nodes,
    )
    chart_asset = MultimodalAsset(
        asset_id="mm_asset_cve_frequency_chart",
        modality="image",
        title="CVE Linkage Frequency Chart",
        description="Chart of CVE identifiers ranked by number of linked entities in the CTI graph.",
        file_path=saved_chart_path,
        tags=["cve", "chart", "frequency", "linkage"],
        linked_node_ids=linked_nodes,
    )
    return [table_asset, chart_asset]


def _build_mitre_mapping_asset(graph: ThreatKnowledgeGraph, output_dir: Path) -> MultimodalAsset:
    mapping = graph.mitre_attack_mapping()
    attack_counter: dict[str, int] = {}
    for attack_ids in mapping.values():
        for attack_id in attack_ids:
            attack_counter[attack_id] = attack_counter.get(attack_id, 0) + 1

    fig, ax = plt.subplots(figsize=(12, 5))
    if attack_counter:
        top = pd.Series(attack_counter).sort_values(ascending=False).head(15).sort_values()
        top.plot(kind="barh", ax=ax, color="#16a085")
        ax.set_xlabel("Number of Referencing Nodes")
        ax.set_ylabel("ATT&CK ID")
    else:
        ax.text(0.5, 0.5, "No ATT&CK mappings available.", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title("MITRE ATT&CK Identifier Coverage")

    figure_path = output_dir / "multimodal_mitre_attack_coverage.png"
    saved_path = _save_figure(fig, figure_path)
    linked_nodes = list(mapping.keys())
    return MultimodalAsset(
        asset_id="mm_asset_mitre_coverage",
        modality="image",
        title="MITRE ATT&CK Coverage Chart",
        description=(
            "Visualization of ATT&CK identifier frequency across graph entities. "
            "Useful for quickly spotting dominant techniques and tactics."
        ),
        file_path=saved_path,
        tags=["mitre", "attack", "coverage", "technique", "tactic"],
        linked_node_ids=linked_nodes,
    )


def build_multimodal_assets(
    graph: ThreatKnowledgeGraph,
    output_dir: Path | None = None,
) -> list[MultimodalAsset]:
    """Generate multimodal cybersecurity assets from graph views.

    Returns:
        List of generated assets that can be indexed for multimodal retrieval.
    """
    output_dir = output_dir or (OUTPUTS_DIR / "multimodal")
    output_dir.mkdir(parents=True, exist_ok=True)

    assets: list[MultimodalAsset] = [
        _build_threat_actor_relationship_asset(graph, output_dir),
        _build_campaign_analysis_asset(graph, output_dir),
        _build_mitre_mapping_asset(graph, output_dir),
    ]
    assets.extend(_build_cve_assets(graph, output_dir))
    return assets


def multimodal_assets_to_records(assets: list[MultimodalAsset]) -> list[dict[str, Any]]:
    """Convert generated assets into records for sparse/dense retrieval."""
    return [asset.retrieval_record() for asset in assets]


def enrich_assets_with_ocr(
    assets: list[MultimodalAsset],
    ocr_client: GLMOCRClient | None = None,
) -> list[MultimodalAsset]:
    """Run OCR on all image assets and return enriched records.

    Non-image assets are preserved with `ocr_status='skipped'`.
    """
    client = ocr_client or GLMOCRClient()
    enriched: list[MultimodalAsset] = []

    for asset in assets:
        if asset.modality != "image":
            enriched.append(replace(asset, ocr_status="skipped"))
            continue

        result = client.extract_text(asset.file_path)
        status = "ok" if result.success else "error"
        enriched.append(
            replace(
                asset,
                ocr_text=result.text,
                ocr_status=status,
                ocr_error=result.error_message,
            )
        )

    return enriched
