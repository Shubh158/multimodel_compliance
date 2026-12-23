"""Azure AI Search policy store: hybrid (BM25 + vector) retrieval over the policy clauses."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from ..models import PolicyClause
from .base import load_policies

VECTOR_FIELD = "content_vector"


class AzureSearchRetriever:
    def __init__(self, endpoint: str, api_key: str, index_name: str,
                 embed: Callable[[str], list[float]], policies_dir: str | Path) -> None:
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient

        self._client = SearchClient(endpoint, index_name, AzureKeyCredential(api_key))
        self._embed = embed
        # The clause list is small and static; keep it locally for prompts and validation.
        self._clauses = load_policies(policies_dir)

    def search(self, query: str, k: int) -> list[PolicyClause]:
        from azure.search.documents.models import VectorizedQuery

        results = self._client.search(
            search_text=query,
            vector_queries=[VectorizedQuery(vector=self._embed(query), k_nearest_neighbors=k, fields=VECTOR_FIELD)],
            select=["rule_id", "title", "severity", "content", "source"],
            top=k,
        )
        return [PolicyClause(rule_id=r["rule_id"], title=r["title"], severity=r["severity"],
                             text=r["content"], source=r.get("source", "")) for r in results]

    def all_clauses(self) -> list[PolicyClause]:
        return list(self._clauses)


def build_index(endpoint: str, api_key: str, index_name: str, embed: Callable[[str], list[float]],
                policies_dir: str | Path, dimensions: int) -> int:
    """Create (or update) the search index and upload every policy clause with its embedding."""
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration, SearchableField, SearchField, SearchFieldDataType, SearchIndex,
        SimpleField, VectorSearch, VectorSearchProfile,
    )

    index = SearchIndex(
        name=index_name,
        fields=[
            SimpleField(name="id", type=SearchFieldDataType.String, key=True),
            SimpleField(name="rule_id", type=SearchFieldDataType.String, filterable=True),
            SearchableField(name="title"),
            SimpleField(name="severity", type=SearchFieldDataType.String, filterable=True),
            SearchableField(name="content"),
            SimpleField(name="source", type=SearchFieldDataType.String),
            SearchField(name=VECTOR_FIELD, type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                        searchable=True, vector_search_dimensions=dimensions,
                        vector_search_profile_name="policy-vectors"),
        ],
        vector_search=VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw")],
            profiles=[VectorSearchProfile(name="policy-vectors", algorithm_configuration_name="hnsw")],
        ),
    )
    credential = AzureKeyCredential(api_key)
    SearchIndexClient(endpoint, credential).create_or_update_index(index)

    clauses = load_policies(policies_dir)
    docs = [{
        "id": c.rule_id, "rule_id": c.rule_id, "title": c.title, "severity": c.severity,
        "content": c.text, "source": c.source, VECTOR_FIELD: embed(f"{c.title}\n{c.text}"),
    } for c in clauses]
    SearchClient(endpoint, index_name, credential).merge_or_upload_documents(docs)
    return len(docs)
