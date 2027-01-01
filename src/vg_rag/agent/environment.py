"""The search environment the agent acts in: SEARCH and OPEN, both locked to the question date.

The time lock lives here, inside the tools. A page of a document published after the
question date, or of a document with no known publication date, is never returned by
`search` or `open`, whatever the prompt says. With no question date there is no cutoff.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date
from typing import TYPE_CHECKING, Protocol

from vg_rag.schemas import DocumentChunk, RetrievalFilter
from vg_rag.verifier.claim_checks import (
    Slot,
    SourcePage,
    check_ent,
    check_per,
    check_scope,
    normalize_text,
    parse_period,
    same_label,
    scope_key,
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


def fits_slot(slot: Slot, page: SourcePage) -> bool:
    """The three checks that need only metadata: the page's ticker, period and scope fit the slot."""
    return check_ent(slot, page) and check_per(slot, page) and check_scope(slot, page)


def documents_for(slot: Slot, pages: Iterable[SourcePage]) -> list[str]:
    """Idx(slot): the documents with at least one page that fits the slot.

    A claim can pass only on such a page, so an empty list means the slot cannot be filled
    from these pages at all. The pages given must already be the ones visible at the
    question date.
    """
    documents: dict[str, None] = {}
    for page in pages:
        if page.doc_id not in documents and fits_slot(slot, page):
            documents[page.doc_id] = None
    return list(documents)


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

    def index(self, slot: Slot) -> list[str] | None:
        """Documents visible at the question date that can hold the slot; None if unknown."""
        ...

    def document_summaries(self) -> list[SourcePage]:
        """First visible page of each document at the question date, for document-level retrieval."""
        ...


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

    def index(self, slot: Slot) -> list[str] | None:
        return documents_for(slot, self._pages)

    def document_summaries(self) -> list[SourcePage]:
        first_by_doc: dict[str, SourcePage] = {}
        for page in self._pages:
            prev = first_by_doc.get(page.doc_id)
            if prev is None or page.page < prev.page:
                first_by_doc[page.doc_id] = page
        return list(first_by_doc.values())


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
    # FinQA indexes several independently citable rows/sentences on each physical page.
    doc_id = chunk.chunk_id if meta.dataset == "finqa" or not has_page else meta.doc_id
    return SourcePage(
        doc_id=doc_id,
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

    SEARCH with a company filter only ever returns pages of that company: a page of another
    company can never pass the ent check, so showing it helps nobody. When the period and
    scope filters leave nothing, they are given up one after the other; the company is not.
    Without a company filter the retriever is asked once and may relax the filters itself.
    OPEN can only reopen a page that a SEARCH of this episode returned, because the index
    stores chunks, not whole documents. `index_pages` is the whole corpus as pages; with it
    the environment can say which documents can hold a slot.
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
        index_pages: list[SourcePage] | None = None,
    ) -> None:
        self.tau = tau
        self._index_pages = index_pages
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
        scope = scope_key(scope) if scope else None
        if not ticker:
            return self._remember(self._fetch(query, None, year, scope))

        # The retriever drops every filter when a filtered search finds nothing, the company
        # included. So its hits are checked here, and the filters are relaxed in a fixed
        # order: first without the scope, then without the year, never without the company.
        for relaxed_year, relaxed_scope in dict.fromkeys([(year, scope), (year, None), (None, None)]):
            hits = self._fetch(query, ticker, relaxed_year, relaxed_scope)
            pages = [page for page in hits if same_label(page.ticker, ticker)]
            if pages:
                return self._remember(pages)
        return []

    def _fetch(
        self, query: str, ticker: str | None, year: int | None, scope: str | None
    ) -> list[SourcePage]:
        """One call to the retriever, as pages, with the pages locked at the question date removed."""
        retrieval_filter = RetrievalFilter(company=ticker or None, year=year, scope=scope)
        # With a time lock, fetch more than top_k so that dropping locked pages still leaves k.
        fetch = self.top_k if self.tau is None else self.top_k * 3
        hits = self._retriever.retrieve(
            query=query,
            top_k=fetch,
            retrieval_filter=None if retrieval_filter.is_empty() else retrieval_filter,
        )
        pages = [
            page_from_chunk(hit.chunk, self._published, self._number_locale, self._default_scope)
            for hit in hits
        ]
        return [page for page in pages if is_visible(page, self.tau)]

    def _remember(self, pages: list[SourcePage]) -> list[SourcePage]:
        """Keep the pages a SEARCH returns, so that OPEN can show them again."""
        shown = pages[: self.top_k]
        for page in shown:
            self._seen[(page.doc_id, page.page)] = page
        return shown

    def open(self, doc_id: str, page: int) -> SourcePage | None:
        return self._seen.get((doc_id, page))

    def index(self, slot: Slot) -> list[str] | None:
        if self._index_pages is None:
            return None
        return documents_for(slot, (page for page in self._index_pages if is_visible(page, self.tau)))

    def document_summaries(self) -> list[SourcePage]:
        if self._index_pages is None:
            return []
        first_by_doc: dict[str, SourcePage] = {}
        for page in self._index_pages:
            if not is_visible(page, self.tau):
                continue
            prev = first_by_doc.get(page.doc_id)
            if prev is None or page.page < prev.page:
                first_by_doc[page.doc_id] = page
        return list(first_by_doc.values())
