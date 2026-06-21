"""Knowledge graph construction and graph-query utilities for CTI GraphRAG."""

from __future__ import annotations

import json
import logging
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx
from networkx.algorithms.community import louvain_communities

from .settings import SETTINGS
from .utils import (
    GRAPHS_DIR,
    canonical_entity_type,
    extract_attack_ids,
    extract_cves_from_object,
    extract_external_ids,
    flatten_kill_chain_phases,
    relationship_to_text,
)

logger = logging.getLogger(__name__)


class ThreatKnowledgeGraph:
    """Build and query a CTI relationship graph from ATT&CK STIX objects."""

    def __init__(self) -> None:
        self.graph = nx.DiGraph()
        self._object_by_id: dict[str, dict[str, Any]] = {}
        self._name_by_id: dict[str, str] = {}
        self._communities: list[set[str]] = []

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def build(self, objects: list[dict[str, Any]]) -> "ThreatKnowledgeGraph":
        """Build a graph from STIX objects and relationship edges."""
        self.graph.clear()
        self._object_by_id.clear()
        self._name_by_id.clear()

        for obj in objects:
            if obj.get("type") == "relationship":
                continue
            self._add_entity_node(obj)

        for obj in objects:
            if obj.get("type") != "relationship":
                continue
            self._add_relationship_edge(obj)

        self._add_cve_nodes_and_edges()

        logger.info(
            "ThreatKnowledgeGraph built with %d nodes and %d edges",
            self.graph.number_of_nodes(),
            self.graph.number_of_edges(),
        )
        return self

    def _add_entity_node(self, obj: dict[str, Any]) -> None:
        stix_id = obj.get("id", "")
        if not stix_id:
            return

        stix_type = obj.get("type", "unknown")
        name = obj.get("name") or stix_id
        entity_type = canonical_entity_type(stix_type)
        description = obj.get("description", "")
        external_ids = extract_external_ids(obj)
        attack_ids = extract_attack_ids("\n".join(external_ids + [description]))
        cves = extract_cves_from_object(obj)
        kill_chain_phases = flatten_kill_chain_phases(obj)

        self.graph.add_node(
            stix_id,
            id=stix_id,
            name=name,
            label=name,
            type=stix_type,
            node_type=stix_type,
            entity_type=entity_type,
            description=description,
            external_ids=external_ids,
            attack_ids=attack_ids,
            cves=cves,
            kill_chain_phases=kill_chain_phases,
            platforms=obj.get("x_mitre_platforms", []),
            sectors=obj.get("sectors", []),
            source_domain=obj.get("_source_domain", ""),
            source_domains=obj.get("_source_domains", []),
        )
        self._object_by_id[stix_id] = obj
        self._name_by_id[stix_id] = name

    def _add_relationship_edge(self, relationship: dict[str, Any]) -> None:
        source_ref = relationship.get("source_ref", "")
        target_ref = relationship.get("target_ref", "")
        if source_ref not in self.graph or target_ref not in self.graph:
            return

        rel_type = relationship.get("relationship_type", "related-to")
        description = relationship.get("description", "")
        edge_id = relationship.get("id", f"{source_ref}->{target_ref}:{rel_type}")

        self.graph.add_edge(
            source_ref,
            target_ref,
            id=edge_id,
            relationship=rel_type,
            relationship_type=rel_type,
            description=description,
            source_ref=source_ref,
            target_ref=target_ref,
        )

    def _add_cve_nodes_and_edges(self) -> None:
        for node_id, node_data in list(self.graph.nodes(data=True)):
            cves: list[str] = node_data.get("cves", []) or []
            for cve_id in cves:
                cve_node_id = f"cve::{cve_id}"
                if cve_node_id not in self.graph:
                    self.graph.add_node(
                        cve_node_id,
                        id=cve_node_id,
                        name=cve_id,
                        label=cve_id,
                        type="cve",
                        node_type="cve",
                        entity_type="CVE",
                        description=f"CVE extracted from ATT&CK references: {cve_id}",
                        external_ids=[cve_id],
                        attack_ids=[],
                        cves=[cve_id],
                        kill_chain_phases=[],
                        platforms=[],
                        sectors=[],
                    )
                if not self.graph.has_edge(node_id, cve_node_id):
                    self.graph.add_edge(
                        node_id,
                        cve_node_id,
                        id=f"{node_id}--references-cve--{cve_node_id}",
                        relationship="references-cve",
                        relationship_type="references-cve",
                        description=f"{node_id} references {cve_id}",
                        source_ref=node_id,
                        target_ref=cve_node_id,
                    )

    # ------------------------------------------------------------------
    # Community detection and global search
    # ------------------------------------------------------------------
    def detect_communities(self, min_size: int | None = None) -> list[set[str]]:
        """Detect graph communities for global retrieval."""
        min_size = min_size or SETTINGS.min_community_size
        if self.graph.number_of_nodes() == 0:
            self._communities = []
            return self._communities

        communities = louvain_communities(self.graph.to_undirected(), seed=SETTINGS.random_seed)
        self._communities = [community for community in communities if len(community) >= min_size]
        logger.info("Detected %d communities (min_size=%d)", len(self._communities), min_size)
        return self._communities

    def community_summaries(self, top_n: int | None = None) -> list[dict[str, Any]]:
        """Generate deterministic summaries for each detected community."""
        if not self._communities:
            self.detect_communities()

        summaries: list[dict[str, Any]] = []
        for index, community_nodes in enumerate(self._communities):
            subgraph = self.graph.subgraph(community_nodes)

            entity_counter = Counter(
                subgraph.nodes[node].get("entity_type", "Other") for node in subgraph.nodes
            )
            rel_counter = Counter(
                subgraph.edges[edge].get("relationship_type", "related-to") for edge in subgraph.edges
            )

            top_entities = ", ".join(
                f"{entity_type}:{count}" for entity_type, count in entity_counter.most_common(5)
            )
            top_relationships = ", ".join(
                f"{rel}:{count}" for rel, count in rel_counter.most_common(5)
            )

            sample_nodes = [subgraph.nodes[node].get("name", node) for node in list(subgraph.nodes)[:8]]
            summary_text = (
                f"Community {index} has {subgraph.number_of_nodes()} entities and "
                f"{subgraph.number_of_edges()} relationships. "
                f"Entity mix: {top_entities}. Relationship mix: {top_relationships}. "
                f"Sample nodes: {', '.join(sample_nodes)}"
            )
            summaries.append(
                {
                    "community_id": index,
                    "node_ids": list(community_nodes),
                    "size": subgraph.number_of_nodes(),
                    "summary_text": summary_text,
                    "entity_distribution": dict(entity_counter),
                    "relationship_distribution": dict(rel_counter),
                }
            )

        summaries.sort(key=lambda item: item["size"], reverse=True)
        if top_n is not None:
            return summaries[:top_n]
        return summaries

    # ------------------------------------------------------------------
    # Local graph traversal and cybersecurity views
    # ------------------------------------------------------------------
    def get_neighbors(self, node_id: str, depth: int = 1) -> dict[str, Any]:
        """Return neighborhood subgraph around a node up to `depth` hops."""
        if node_id not in self.graph:
            return {"nodes": [], "edges": []}

        frontier = {node_id}
        visited = {node_id}
        for _ in range(depth):
            next_frontier: set[str] = set()
            for current in frontier:
                next_frontier.update(self.graph.predecessors(current))
                next_frontier.update(self.graph.successors(current))
            frontier = next_frontier - visited
            visited.update(next_frontier)

        subgraph = self.graph.subgraph(visited)
        return {
            "nodes": [
                {
                    "id": node,
                    "name": data.get("name", node),
                    "label": data.get("label", data.get("name", node)),
                    "type": data.get("type", "unknown"),
                    "entity_type": data.get("entity_type", "Other"),
                }
                for node, data in subgraph.nodes(data=True)
            ],
            "edges": [
                {
                    "source": source,
                    "target": target,
                    "relationship": data.get("relationship_type", "related-to"),
                }
                for source, target, data in subgraph.edges(data=True)
            ],
        }

    def local_subgraph(self, seed_ids: list[str], depth: int = 2) -> dict[str, Any]:
        """Merge neighborhoods from multiple seed nodes for local search."""
        merged_nodes: dict[str, dict[str, Any]] = {}
        merged_edges: set[tuple[str, str, str]] = set()

        for seed_id in seed_ids:
            neighborhood = self.get_neighbors(seed_id, depth=depth)
            for node in neighborhood["nodes"]:
                merged_nodes[node["id"]] = node
            for edge in neighborhood["edges"]:
                merged_edges.add((edge["source"], edge["target"], edge["relationship"]))

        return {
            "nodes": list(merged_nodes.values()),
            "edges": [
                {"source": source, "target": target, "relationship": relationship}
                for source, target, relationship in sorted(merged_edges)
            ],
        }

    def search_by_name(self, query: str) -> list[dict[str, Any]]:
        """Case-insensitive node-name search."""
        lowered = query.lower().strip()
        if not lowered:
            return []

        results = []
        for node_id, data in self.graph.nodes(data=True):
            name = str(data.get("name", ""))
            if lowered in name.lower():
                results.append(
                    {
                        "id": node_id,
                        "name": name,
                        "type": data.get("type", "unknown"),
                        "entity_type": data.get("entity_type", "Other"),
                    }
                )
        return results

    def find_shortest_path(self, source: str, target: str) -> list[str] | None:
        """Find shortest path between two nodes ignoring direction."""
        try:
            return nx.shortest_path(self.graph.to_undirected(), source=source, target=target)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def mitre_attack_mapping(self) -> dict[str, list[str]]:
        """Return mapping from graph node ID to ATT&CK IDs."""
        mapping: dict[str, list[str]] = {}
        for node_id, data in self.graph.nodes(data=True):
            attack_ids = data.get("attack_ids", []) or []
            if attack_ids:
                mapping[node_id] = attack_ids
        return mapping

    def threat_actor_relationship_graph(self) -> dict[str, Any]:
        """Return a threat-actor-centered projection."""
        actor_nodes = [
            node
            for node, data in self.graph.nodes(data=True)
            if data.get("entity_type") == "Threat Actor"
        ]
        selected_nodes = set(actor_nodes)
        selected_edges = []

        for actor in actor_nodes:
            for _, target, edge_data in self.graph.out_edges(actor, data=True):
                target_entity = self.graph.nodes[target].get("entity_type", "Other")
                if target_entity in {"Malware", "Tool", "Technique", "Campaign", "Organization"}:
                    selected_nodes.add(target)
                    selected_edges.append((actor, target, edge_data.get("relationship_type", "related-to")))

        subgraph = self.graph.subgraph(selected_nodes)
        return {
            "nodes": [
                {
                    "id": node,
                    "name": subgraph.nodes[node].get("name", node),
                    "entity_type": subgraph.nodes[node].get("entity_type", "Other"),
                }
                for node in subgraph.nodes
            ],
            "edges": [
                {"source": source, "target": target, "relationship": relationship}
                for source, target, relationship in selected_edges
            ],
        }

    def campaign_analysis_graph(self) -> dict[str, Any]:
        """Return campaign-centered relationships for analysis."""
        campaigns = [
            node
            for node, data in self.graph.nodes(data=True)
            if data.get("entity_type") == "Campaign"
        ]
        sub_nodes: set[str] = set(campaigns)
        sub_edges: list[dict[str, Any]] = []

        for campaign in campaigns:
            neighbors = set(self.graph.predecessors(campaign)) | set(self.graph.successors(campaign))
            for neighbor in neighbors:
                sub_nodes.add(neighbor)
            for source, target, edge in self.graph.in_edges(campaign, data=True):
                sub_edges.append(
                    {
                        "source": source,
                        "target": target,
                        "relationship": edge.get("relationship_type", "related-to"),
                    }
                )
            for source, target, edge in self.graph.out_edges(campaign, data=True):
                sub_edges.append(
                    {
                        "source": source,
                        "target": target,
                        "relationship": edge.get("relationship_type", "related-to"),
                    }
                )

        subgraph = self.graph.subgraph(sub_nodes)
        return {
            "nodes": [
                {
                    "id": node,
                    "name": subgraph.nodes[node].get("name", node),
                    "entity_type": subgraph.nodes[node].get("entity_type", "Other"),
                }
                for node in subgraph.nodes
            ],
            "edges": sub_edges,
        }

    def cve_linkage_graph(self) -> dict[str, Any]:
        """Return subgraph containing CVE nodes and connected entities."""
        cve_nodes = [
            node
            for node, data in self.graph.nodes(data=True)
            if data.get("entity_type") == "CVE"
        ]
        linked_nodes: set[str] = set(cve_nodes)
        linked_edges: list[dict[str, Any]] = []

        for cve_node in cve_nodes:
            for source, target, edge in self.graph.in_edges(cve_node, data=True):
                linked_nodes.add(source)
                linked_edges.append(
                    {
                        "source": source,
                        "target": target,
                        "relationship": edge.get("relationship_type", "related-to"),
                    }
                )

        subgraph = self.graph.subgraph(linked_nodes)
        return {
            "nodes": [
                {
                    "id": node,
                    "name": subgraph.nodes[node].get("name", node),
                    "entity_type": subgraph.nodes[node].get("entity_type", "Other"),
                }
                for node in subgraph.nodes
            ],
            "edges": linked_edges,
        }

    # ------------------------------------------------------------------
    # Retrieval support
    # ------------------------------------------------------------------
    def relationship_texts(self) -> list[dict[str, Any]]:
        """Return edge-level text records for optional relationship embedding."""
        records: list[dict[str, Any]] = []
        for source, target, edge in self.graph.edges(data=True):
            source_name = self.graph.nodes[source].get("name", source)
            target_name = self.graph.nodes[target].get("name", target)
            relationship = {
                "relationship_type": edge.get("relationship_type", "related-to"),
                "description": edge.get("description", ""),
            }
            text = relationship_to_text(relationship, source_name=source_name, target_name=target_name)
            records.append(
                {
                    "id": f"edge::{source}::{target}::{edge.get('relationship_type', 'related-to')}",
                    "source_stix_id": source,
                    "text": text,
                    "name": f"{source_name} -> {target_name}",
                    "type": "relationship",
                    "entity_type": "Relationship",
                    "metadata": {
                        "source_ref": source,
                        "target_ref": target,
                        "relationship_type": edge.get("relationship_type", "related-to"),
                        "stix_id": edge.get("id", ""),
                        "stix_type": "relationship",
                        "entity_type": "Relationship",
                    },
                }
            )
        return records

    # ------------------------------------------------------------------
    # Persistence and stats
    # ------------------------------------------------------------------
    def save(self, path: Path | None = None) -> Path:
        """Save graph as a pickle plus sidecar JSON for communities."""
        path = path or (GRAPHS_DIR / "cti_graph.gpickle")
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "wb") as file_handle:
            pickle.dump(self.graph, file_handle)
        communities_path = path.with_suffix(".communities.json")
        with open(communities_path, "w", encoding="utf-8") as file_handle:
            json.dump([sorted(list(community)) for community in self._communities], file_handle, indent=2)

        logger.info("Saved graph to %s", path)
        return path

    def load(self, path: Path | None = None) -> "ThreatKnowledgeGraph":
        """Load a graph from gpickle if present."""
        path = path or (GRAPHS_DIR / "cti_graph.gpickle")
        with open(path, "rb") as file_handle:
            self.graph = pickle.load(file_handle)  # noqa: S301

        # Rebuild lookup tables for methods relying on these dictionaries.
        self._object_by_id.clear()
        self._name_by_id = {
            node_id: str(data.get("name", data.get("label", node_id)))
            for node_id, data in self.graph.nodes(data=True)
        }

        communities_path = path.with_suffix(".communities.json")
        if communities_path.exists():
            with open(communities_path, "r", encoding="utf-8") as file_handle:
                data = json.load(file_handle)
            self._communities = [set(item) for item in data]

        logger.info("Loaded graph from %s", path)
        return self

    def stats(self) -> dict[str, Any]:
        """Compute aggregate graph statistics."""
        node_type_counts = Counter(data.get("entity_type", "Other") for _, data in self.graph.nodes(data=True))
        stix_type_counts = Counter(data.get("type", "unknown") for _, data in self.graph.nodes(data=True))
        relationship_counts = Counter(
            data.get("relationship_type", "related-to") for _, _, data in self.graph.edges(data=True)
        )

        avg_degree = (
            sum(dict(self.graph.degree()).values()) / self.graph.number_of_nodes()
            if self.graph.number_of_nodes()
            else 0.0
        )

        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "entity_type_distribution": dict(node_type_counts),
            "stix_type_distribution": dict(stix_type_counts),
            "relationship_type_distribution": dict(relationship_counts),
            "communities": len(self._communities),
            "avg_degree": avg_degree,
        }


# Backward-compatible class alias
CTIGraphBuilder = ThreatKnowledgeGraph
