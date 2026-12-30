"""The search environment the agent acts in: SEARCH and OPEN, both locked to the question date.

The time lock lives here, inside the tools. A page of a document published after the
question date, or of a document with no known publication date, is never returned by
`search` or `open`, whatever the prompt says. With no question date there is no cutoff.
"""

from __future__ import annotations

import re
from datetime import date
from typing import TYPE_CHECKING, Protocol

from vg_rag.schemas import DocumentChunk, RetrievalFilter
from vg_rag.verifier.claim_checks import (
    SourcePage,
    same_label,
    scope_key,
    normalize_text,
    parse_period,
)

if TYPE_CHECKING:
    from vg_rag.retrieval.hybrid_retriever import HybridRetriever

_TOKEN_RE = re.compile(r"\w{3,}")


def is_visible(page: SourcePage, tau: date | None) -> bool:
    """The time lock: a page exists for the agent only if its document was published by tau."""
    if tau is None:
        return True
    return page.published_on is not None and page.published_on <= tau


def matches_filters(
    page: SourcePage,
    ticker: str | None = None,
    period: str | None = None,
    scope: str | None = None,
) -> bool:
    """Metadata filters of SEARCH. A filter that is not given matches every page."""
    if ticker and not same_label(page.ticker, ticker):
        return False
    if period and parse_period(page.period) != parse_period(period):
        return False
    if scope and scope_key(page.scope) != scope_key(scope):
        return False
    return True


class Environment(Protocol):
    """What the agent can do to the corpus."""

    tau: date | None

    def tickers(self) -> list[str]: ...

    def search(
        self,
        query: str,
        ticker: str | None = None,
        period: str | None = None,
        scope: str | None = None,
    ) -> list[SourcePage]: ...

    def open(self, doc_id: str, page: int) -> SourcePage | None: ...


class InMemoryEnvironment:
    """A small corpus held in memory, ranked by how many query words a page contains.

    Used by the tests and as the reference for the time lock; real runs use
    `RetrieverEnvironment`.
    """

    def __init__(self, pages: list[SourcePage], tau: date | None = None, top_k: int = 5) -> None:
        self.tau = tau
        self.top_k = top_k
        self._pages = [page for page in pages if is_visible(page, tau)]

    def tickers(self) -> list[str]:
        return sorted({page.ticker for page in self._pages if page.ticker})

    def search(
        self,
        query: str,
        ticker: str | None = None,
        period: str | None = None,
        scope: str | None = None,
    ) -> list[SourcePage]:
        words = set(_TOKEN_RE.findall(normalize_text(query)))
        scored: list[tuple[int, int, SourcePage]] = []
        for position, page in enumerate(self._pages):
            if not matches_filters(page, ticker, period, scope):
                continue
            overlap = len(words & set(_TOKEN_RE.findall(normalize_text(page.text))))
            if overlap:
                scored.append((-overlap, position, page))
        return [page for _, _, page in sorted(scored, key=lambda item: item[:2])[: self.top_k]]

    def open(self, doc_id: str, page: int) -> SourcePage | None:
        for candidate in self._pages:
            if candidate.doc_id == doc_id and candidate.page == page:
                return candidate
        return None


def page_from_chunk(
    chunk: DocumentChunk,
    published: dict[str, date] | None = None,
    number_locale: str = "en",
    default_scope: str | None = None,
) -> SourcePage:
    """Turn an indexed chunk into a page.

    A chunk that knows its page number is page `page` of document `doc_id`. A chunk
    without one is treated as a one-page document named after the chunk, so that
    every claim still points to exactly one (document, page) pair.
    """
    meta = chunk.metadata
    has_page = meta.page is not None
    return SourcePage(
        doc_id=meta.doc_id if has_page else chunk.chunk_id,
        page=meta.page if has_page else 1,
        text=chunk.text,
        ticker=meta.company,
        period=meta.period or (str(meta.year) if meta.year else None),
        scope=meta.scope or default_scope,
        published_on=(published or {}).get(meta.doc_id),
        unit=meta.unit,
        number_locale=number_locale,
        source_id=chunk.chunk_id,
    )


class RetrieverEnvironment:
    """The repo's hybrid retriever behind the SEARCH / OPEN interface.

    SEARCH passes its filters to the retriever, which treats them as hints and relaxes
    them when nothing matches. OPEN can only reopen a page that a SEARCH of this episode
    returned, because the index stores chunks, not whole documents.
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        catalogue: list[str],
        tau: date | None = None,
        top_k: int = 5,
        published: dict[str, date] | None = None,
        number_locale: str = "en",
        default_scope: str | None = None,
    ) -> None:
        self.tau = tau
        self.top_k = top_k
        self._retriever = retriever
        self._catalogue = sorted(set(catalogue))
        self._published = published
        self._number_locale = number_locale
        self._default_scope = default_scope
        self._seen: dict[tuple[str, int], SourcePage] = {}

    def tickers(self) -> list[str]:
        return list(self._catalogue)

    def search(
        self,
        query: str,
        ticker: str | None = None,
        period: str | None = None,
        scope: str | None = None,
    ) -> list[SourcePage]:
        year, _ = parse_period(period)
        retrieval_filter = RetrievalFilter(
            company=ticker or None, year=year, scope=scope_key(scope) if scope else None
        )
        # With a time lock, fetch more than top_k so that dropping locked pages still leaves k.
        fetch = self.top_k if self.tau is None else self.top_k * 3
        hits = self._retriever.retrieve(
            query=query,
            top_k=fetch,
            retrieval_filter=None if retrieval_filter.is_empty() else retrieval_filter,
        )
        pages: list[SourcePage] = []
        for hit in hits:
            page = page_from_chunk(
                hit.chunk, self._published, self._number_locale, self._default_scope
            )
            if is_visible(page, self.tau):
                self._seen[(page.doc_id, page.page)] = page
                pages.append(page)
        return pages[: self.top_k]

    def open(self, doc_id: str, page: int) -> SourcePage | None:
        return self._seen.get((doc_id, page))
