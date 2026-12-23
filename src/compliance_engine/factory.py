"""Builds the real components from settings: Azure OpenAI (or OpenAI), Azure AI Search (or local
BM25), and Azure AI Video Indexer when it is configured."""
from __future__ import annotations

from .config import Settings
from .graph import Pipeline
from .ingestion import VideoIndexerClient
from .judge import LLMJudge
from .retrieval import LocalBM25Retriever


def chat_model(s: Settings):
    if s.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        if not s.openai_api_key:
            raise RuntimeError("Set OPENAI_API_KEY (or use LLM_PROVIDER=azure)")
        return ChatOpenAI(model=s.openai_chat_model, api_key=s.openai_api_key, temperature=s.llm_temperature)

    from langchain_openai import AzureChatOpenAI

    if not (s.azure_openai_endpoint and s.azure_openai_api_key):
        raise RuntimeError("Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY (see .env.example)")
    return AzureChatOpenAI(
        azure_endpoint=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        api_version=s.azure_openai_api_version,
        azure_deployment=s.azure_openai_chat_deployment,
        temperature=s.llm_temperature,
        max_retries=3,
        timeout=120,
    )


def embedder(s: Settings):
    from langchain_openai import AzureOpenAIEmbeddings

    emb = AzureOpenAIEmbeddings(
        azure_endpoint=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        api_version=s.azure_openai_api_version,
        azure_deployment=s.azure_openai_embedding_deployment,
    )
    return emb.embed_query


def retriever(s: Settings):
    if s.retriever == "azure":
        from .retrieval.azure_search import AzureSearchRetriever

        if not (s.azure_search_endpoint and s.azure_search_api_key):
            raise RuntimeError("Set AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY, or use RETRIEVER=local")
        return AzureSearchRetriever(s.azure_search_endpoint, s.azure_search_api_key, s.azure_search_index,
                                    embedder(s), s.policies_dir)
    return LocalBM25Retriever(s.policies_dir)


def video_indexer(s: Settings) -> VideoIndexerClient | None:
    needed = [s.azure_subscription_id, s.azure_resource_group, s.video_indexer_account_name,
              s.video_indexer_account_id]
    if not all(needed):
        return None
    return VideoIndexerClient(
        subscription_id=s.azure_subscription_id, resource_group=s.azure_resource_group,
        account_name=s.video_indexer_account_name, account_id=s.video_indexer_account_id,
        location=s.video_indexer_location, poll_seconds=s.video_indexer_poll_s,
        timeout_seconds=s.video_indexer_timeout_s,
    )


def build_pipeline(s: Settings) -> Pipeline:
    return Pipeline(
        retriever=retriever(s),
        judge=LLMJudge(chat_model(s)),
        indexer=video_indexer(s),
        top_k=s.retrieval_top_k,
        price_input_per_1m=s.price_input_per_1m,
        price_output_per_1m=s.price_output_per_1m,
    )
