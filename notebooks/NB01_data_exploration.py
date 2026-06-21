# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.4
#   kernelspec:
#     display_name: Python 3.12
#     language: python
#     name: python3
# ---

# %% [markdown]
# # NB01 - Threat Intelligence Foundations, ATT&CK Data Modeling, and Knowledge Graph Design
#
# This notebook is the conceptual and technical foundation of the full project.
#
# ## Learning goals (zero-to-hero)
# 1. Understand how cyber threat intelligence artifacts map to graph entities.
# 2. Learn why ATT&CK STIX is a strong source for GraphRAG pipelines.
# 3. Build a production-ready threat graph with the exact entities we want the assistant to reason over.
# 4. Validate required cybersecurity capabilities before retrieval/generation work starts.
#
# ## Canonical entity set used throughout the project
# - Threat Actor
# - Malware
# - Vulnerability
# - CVE
# - Campaign
# - Tool
# - Technique
# - Organization
#
# ## Why start here?
# GraphRAG quality is bounded by graph quality. If entity normalization is inconsistent,
# local and global retrieval will look reasonable but fail under multi-hop threat questions.
#
# ## Design decisions and tradeoffs
# - **Chosen source**: MITRE ATT&CK STIX (Enterprise + Mobile + ICS)
#   - Why: explicit relationships + stable IDs + domain coverage.
#   - Tradeoff: does not include every vulnerability detail from external feeds (for example full NVD context).
# - **Chosen CVE strategy**: derive CVE nodes from ATT&CK references for reproducibility.
#   - Why: one-source pipeline, lower ops complexity.
#   - Not chosen (for v1): live NVD enrichment, because it introduces additional schema/version drift risk.
#
# ## Output artifacts produced here
# - Graph snapshot saved for downstream notebooks.
# - Entity/relationship distributions for README figures.
# - Required capability views: MITRE mapping, actor graph, campaign analysis, CVE linkage.

# %%
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.append(str(Path.cwd().parent))

from src.graph_builder import ThreatKnowledgeGraph
from src.ingestion import MITRECTIIngestor
from src.settings import SETTINGS
from src.utils import OUTPUTS_DIR, canonical_entity_type

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (11, 6)

# %% [markdown]
# ## Step 1 - Initialize ingestion and verify ATT&CK domain scope
#
# We intentionally lock to all three ATT&CK domains configured in settings:
# `enterprise,mobile,ics`.
#
# This notebook reads whatever is configured in `SETTINGS.attack_domains`, so the same code
# can be reused for narrower experiments without changing notebook logic.

# %%
ingestor = MITRECTIIngestor()
domain_paths = ingestor.ensure_domain_paths(force_update=False)

print("Configured ATT&CK domains:", SETTINGS.attack_domain_list)
for domain, path in domain_paths.items():
    print(f"  - {domain}: {path}")

# %% [markdown]
# ## Step 2 - Load, merge, and deduplicate STIX objects
#
# ### What happens here
# - Load STIX objects from each selected domain.
# - Merge by STIX ID.
# - Preserve provenance via `_source_domains` metadata.
#
# ### Why this matters
# The same entity can appear across ATT&CK domains. Deduplicating by STIX ID prevents
# duplicate nodes and inflated relationship counts in the graph.

# %%
objects = ingestor.load_objects()
filtered_objects = ingestor.filter_supported_objects(objects)

print(f"Merged STIX objects (pre-filter): {len(objects):,}")
print(f"Supported STIX objects: {len(filtered_objects):,}")

# Domain coverage diagnostics from provenance metadata
source_counter = Counter()
for obj in filtered_objects:
    for domain in obj.get("_source_domains", []):
        source_counter[domain] += 1

source_df = pd.DataFrame(source_counter.items(), columns=["source_domain", "count"]).sort_values(
    "count", ascending=False
)
print("\nObject contribution by ATT&CK domain:")
print(source_df.to_string(index=False))

# %% [markdown]
# ## Step 3 - Inspect raw STIX type distribution and canonical entity mapping
#
# ### Why canonical mapping?
# Raw STIX types are useful for traceability, but downstream reasoning is clearer when we map
# them into human-meaningful threat-intelligence entity families.

# %%
stix_counts = Counter(obj.get("type", "unknown") for obj in filtered_objects)
entity_counts = Counter(canonical_entity_type(obj.get("type", "unknown")) for obj in filtered_objects)

stix_df = pd.DataFrame(stix_counts.items(), columns=["stix_type", "count"]).sort_values("count", ascending=False)
entity_df = pd.DataFrame(entity_counts.items(), columns=["entity_type", "count"]).sort_values("count", ascending=False)

print("Top STIX types:")
print(stix_df.head(15).to_string(index=False))

print("\nCanonical entity distribution:")
print(entity_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.barplot(data=stix_df.head(15), x="count", y="stix_type", ax=axes[0], palette="Blues_r")
axes[0].set_title("Top ATT&CK STIX Types")
axes[0].set_xlabel("Count")
axes[0].set_ylabel("")

sns.barplot(data=entity_df, x="count", y="entity_type", ax=axes[1], palette="Greens_r")
axes[1].set_title("Canonical Threat Entity Types")
axes[1].set_xlabel("Count")
axes[1].set_ylabel("")

plt.tight_layout()
plt.show()

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUTS_DIR / "nb01_entity_type_overview.png", dpi=180)

# %% [markdown]
# ## Step 4 - Build the threat intelligence knowledge graph
#
# ### Graph design used in this project
# - **Nodes**: canonical entities mapped from STIX objects.
# - **Edges**: ATT&CK relationships + derived `references-cve` links.
# - **Directionality**: preserved for relationship semantics (source/target roles matter).
#
# ### Why directed graph?
# Threat relationships are asymmetric in many cases (`uses`, `targets`, `compromises`).
# Preserving edge direction keeps analyst meaning intact.

# %%
graph_builder = ThreatKnowledgeGraph().build(filtered_objects)
communities = graph_builder.detect_communities()
stats = graph_builder.stats()

print("Graph summary:")
for key, value in stats.items():
    if isinstance(value, dict):
        print(f"  - {key}: {len(value)} unique")
    else:
        print(f"  - {key}: {value}")

print(f"Detected communities: {len(communities):,}")

# %% [markdown]
# ## Step 5 - Required capability check: threat actor relationship graph
#
# This view is designed for questions like:
# - "Which tools does this actor use?"
# - "What campaigns and malware are linked to this group?"

# %%
actor_view = graph_builder.threat_actor_relationship_graph()
actor_nodes_df = pd.DataFrame(actor_view["nodes"])

print(f"Actor view nodes: {len(actor_view['nodes']):,}")
print(f"Actor view edges: {len(actor_view['edges']):,}")
print("\nSample actor-centric nodes:")
print(actor_nodes_df.head(12).to_string(index=False))

# %% [markdown]
# ## Step 6 - Required capability check: campaign analysis graph
#
# Campaign-centric subgraphs are useful for operational analysis:
# - linked actors,
# - related tools/malware,
# - technique context.

# %%
campaign_view = graph_builder.campaign_analysis_graph()
campaign_nodes_df = pd.DataFrame(campaign_view["nodes"])

print(f"Campaign view nodes: {len(campaign_view['nodes']):,}")
print(f"Campaign view edges: {len(campaign_view['edges']):,}")
print("\nSample campaign nodes:")
print(campaign_nodes_df.head(12).to_string(index=False))

# %% [markdown]
# ## Step 7 - Required capability check: CVE linkage graph
#
# CVE nodes are generated from ATT&CK references and connected back to citing entities.
# This enables vulnerability-aware graph traversal without requiring external feeds.

# %%
cve_view = graph_builder.cve_linkage_graph()
cve_nodes_df = pd.DataFrame(cve_view["nodes"])

print(f"CVE view nodes: {len(cve_view['nodes']):,}")
print(f"CVE view edges: {len(cve_view['edges']):,}")
print("\nSample CVE-linked nodes:")
print(cve_nodes_df.head(12).to_string(index=False))

# %% [markdown]
# ## Step 8 - Required capability check: MITRE ATT&CK mapping coverage
#
# We verify how many graph nodes carry ATT&CK IDs (`Txxxx`, `TAxxxx`) used in mapping tasks.

# %%
mitre_mapping = graph_builder.mitre_attack_mapping()
print(f"Nodes with ATT&CK IDs: {len(mitre_mapping):,}")

for node_id, attack_ids in list(mitre_mapping.items())[:15]:
    print(f"{node_id}: {attack_ids[:4]}")

# %% [markdown]
# ## Step 9 - Preview global-search communities
#
# Global GraphRAG retrieval works on community summaries. This check verifies those summaries
# exist and are interpretable.

# %%
community_summaries = graph_builder.community_summaries(top_n=5)
community_df = pd.DataFrame(
    [
        {
            "community_id": item["community_id"],
            "size": item["size"],
            "summary": item["summary_text"][:220] + "...",
        }
        for item in community_summaries
    ]
)

print(community_df.to_string(index=False))

# %% [markdown]
# ## Step 10 - Persist graph artifacts for downstream sections

# %%
graph_path = graph_builder.save()
print(f"Saved graph snapshot: {graph_path}")

# %% [markdown]
# ## What we learned
# 1. ATT&CK STIX across Enterprise/Mobile/ICS can be merged into one coherent graph.
# 2. The canonical entity model supports all required threat-intelligence use cases.
# 3. CVE linkages and community summaries are now ready for GraphRAG retrieval.
#
# Next notebook: **NB02 - Section 1: ChromaDB + GraphRAG**.
