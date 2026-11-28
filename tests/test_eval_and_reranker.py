"""Tests for two-stage reranking and retrieval evaluation metrics (Hit@K, MRR@K, keyword recall)."""

from pathlib import Path

from mind.config import Settings
from mind.eval.runner import EvalCase, evaluate_retrieval, load_eval_cases
from mind.ingestion.chunker import RecursiveTokenChunker
from mind.models import DocumentElement, DocumentMetadata, ParsedDocument, SearchResult
from mind.pipeline import MindPipeline
from mind.vectorstore.qdrant import QdrantVectorStore


class _TwoSectionParser:
    def parse(self, source: str | Path) -> ParsedDocument:
        return ParsedDocument(
            metadata=DocumentMetadata(
                doc_id="doc-rerank-1",
                source=str(source),
                filename="nutrition.pdf",
                file_type="pdf",
                title="Nutrition",
                page_count=2,
            ),
            elements=[
                DocumentElement(
                    content="Water",
                    element_type="heading",
                    headings=["Water"],
                    page_numbers=[1],
                ),
                DocumentElement(
                    content="Water is essential for hydration and thermoregulation.",
                    element_type="text",
                    headings=["Water"],
                    page_numbers=[1],
                ),
                DocumentElement(
                    content="Minerals",
                    element_type="heading",
                    headings=["Minerals"],
                    page_numbers=[2],
                ),
                DocumentElement(
                    content="Selenium functions primarily as an antioxidant in the human body.",
                    element_type="text",
                    headings=["Minerals"],
                    page_numbers=[2],
                ),
            ],
        )


class _UniformEmbedder:
    """Returns identical dense vectors so reranker must break ties."""

    dimension = 1024

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 1023 for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [1.0] + [0.0] * 1023


class _KeywordReranker:
    """Simple deterministic reranker boosting chunks mentioning selenium."""

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        scored = []
        for r in results:
            score = 0.99 if "selenium" in r.text.lower() else 0.10
            extra = dict(r.extra)
            extra["retrieval_score"] = r.score
            scored.append(r.model_copy(update={"score": score, "extra": extra}))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]


class _NoopLLM:
    def generate(
        self,
        question: str,
        contexts: list[SearchResult],
        model: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[str, str, dict[str, int]]:
        return "ok", model or "test", {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}


def test_reranker_and_eval_metrics(tmp_path: Path) -> None:
    store = QdrantVectorStore(collection_name="test_rerank", vector_size=1024, in_memory=True)
    pipeline = MindPipeline(
        settings=Settings(_env_file=None),
        parser=_TwoSectionParser(),  # type: ignore[arg-type]
        chunker=RecursiveTokenChunker(chunk_size=500, chunk_overlap=75, min_chunk_tokens=0),
        embedder=_UniformEmbedder(),
        reranker=_KeywordReranker(),
        vectorstore=store,
        llm=_NoopLLM(),
    )
    pipeline.ingest_file("nutrition.pdf")

    # Reranker promotes page 2 (selenium) to rank #1 and preserves retrieval_score
    reranked = pipeline.retrieve(
        "What does selenium do?",
        top_k=1,
        search_mode="dense",
        rerank=True,
    )
    assert len(reranked) == 1
    assert reranked[0].page_numbers == [2]
    assert reranked[0].score == 0.99
    assert "retrieval_score" in reranked[0].extra

    # Eval runner computes Hit@K, MRR@K, and Keyword Recall
    cases = [
        EvalCase(
            id="selenium-q",
            question="What does selenium do?",
            expected_pages=[2],
            expected_keywords=["selenium", "antioxidant"],
            expected_file="nutrition.pdf",
        )
    ]
    report = evaluate_retrieval(pipeline, cases, top_k=2, search_mode="dense", rerank=True)
    assert report.hit_at_k == 1.0
    assert report.mrr_at_k == 1.0
    assert report.avg_keyword_recall == 1.0
    assert report.label == "dense+rerank"

    # Load real nutrition_eval.json dataset
    loaded = load_eval_cases(Path("evals/nutrition_eval.json"))
    assert len(loaded) >= 5
