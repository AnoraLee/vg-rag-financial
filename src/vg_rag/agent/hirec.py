"""HiREC baseline: Hierarchical Retrieval with Evidence Curation (Choe et al., Findings of ACL).

Implements the zero-training multi-step RAG pipeline of Choe, Kim & Jung ("Hierarchical
Retrieval with Evidence Curation for Open-Domain Financial Question Answering on Standardized
Documents") under the proposal's controlled setup:
1. shared slot decomposition (1 LLM call) and shared Point-in-Time environment D_tau;
2. Hierarchical Retrieval (0 LLM calls per round):
   - Document Level: ranks visible document headers / first-page summaries (company, period,
     scope, opening text) to isolate up to `max_docs` candidate documents first;
   - Passage Level: retrieves fine-grained passages inside those target document scopes;
3. Evidence Curation (1 LLM call per round):
   - Passage Filter: retains only pages relevant to the question from the candidate pool;
   - Answerability Checker: decides whether curated passages already cover every needed figure;
   - Complementary Question Generator: writes a targeted follow-up query when evidence is missing;
4. Answer / Claim Generation (1 LLM call) over the curated evidence pages, followed by the
   same deterministic derived-slot calculation and six-check final acceptance rule (`decide`)
   as ReAct, Retry-on-Reject, Self-Eval Search, Multi-rollout Voting and VG-RAG.

No rule-based verifier signal (Phi or F_t) is shown during the search loop; all guidance comes
from hierarchical document->passage narrowing and the LLM's own evidence curation. Total LLM
calls after slot decomposition are capped at `call_budget = 18` (B <= 19 total calls).
"""

from __future__ import annotations

import heapq
import json
import re
import time
from collections.abc import Callable
from datetime import date
from functools import lru_cache
from typing import Any

from pydantic import BaseModel

from vg_rag.llm.client import LLMClientProtocol
from vg_rag.schemas import RAGResult, StepTrace
from vg_rag.verifier.claim_checks import (
    SourcePage,
    normalize_text,
    parse_period,
    same_label,
    scope_key,
)

from .environment import Environment, matches_filters
from .loop import (
    Episode,
    build_result,
    decide,
    execute,
    not_understood_result,
    outcome_text,
    page_header,
    page_id,
    prepare,
    render_slots,
    slots_trace,
    snippet,
)
from .slots import decompose
from .turns import (
    CHECKED,
    READ_HELP,
    TURN_SYSTEM,
    UNCHECKED,
    claim_items,
    open_lookup_slots,
    reply_shape,
    unchecked_decision,
)

_WORD_RE = re.compile(r"\w{2,}")

CURATION_SYSTEM = (
    "You curate evidence from standardized financial filings. Filter out irrelevant or "
    "boilerplate pages, check whether the remaining pages are sufficient to answer every "
    "needed figure, and if not, write one complementary search query for the missing data. "
    "Reply with one JSON object and nothing else."
)

CURATION_HELP = (
    "Review the candidate pages above and reply with one JSON object:\n"
    '{"keep_pages": ["<page ref such as P1>", ...], '
    '"answerable": true or false, '
    '"complementary_query": "<query for missing figures when answerable is false>", '
    '"ticker": "<optional target company>", '
    '"period": "<optional target period>", '
    '"scope": "<optional consolidated or separate>"}\n'
    "- `keep_pages`: list only page refs that contain figures or facts relevant to the slots.\n"
    "- `answerable`: true only if `keep_pages` already contain every lookup slot figure needed.\n"
    "- `complementary_query`: required when `answerable` is false; focus on the specific missing "
    "metric, company or fiscal period."
)


class HiRECConfig(BaseModel):
    """Settings of the HiREC baseline under matched LLM call budget."""

    max_iterations: int = 17  # bounded by call_budget - 1 (reserving 1 call for final generation)
    call_budget: int = 18  # LLM calls after slot decomposition (B = 1 + 18 = 19)
    max_docs: int = 3  # top documents selected at the Document Retriever stage
    header_chars: int = 400  # opening characters used in each document's first-page summary
    curation_chars: int = 7500  # character budget shown to the LLM Evidence Curator
    screen_chars: int = 9000  # character budget shown to the final Claim Generator
    final_check: bool = True


def _doc_summary_text(page: SourcePage, header_chars: int) -> str:
    meta = " ".join(part for part in (page.ticker, page.period, page.scope, page.doc_id) if part)
    return f"{meta} {page.text[:header_chars]}"


@lru_cache(maxsize=4096)
def _summary_words(text: str) -> frozenset[str]:
    """Reuse document tokens across queries while bounding memory on larger corpora."""
    return frozenset(_WORD_RE.findall(normalize_text(text)))


def rank_target_documents(
    query: str,
    summaries: list[SourcePage],
    *,
    ticker: str | None = None,
    period: str | None = None,
    scope: str | None = None,
    max_docs: int = 3,
    header_chars: int = 400,
) -> list[SourcePage]:
    """Stage 1a (Document Retriever): rank visible documents by metadata + first-page summary."""
    if not summaries:
        return []

    q_norm = normalize_text(query)
    q_words = set(_WORD_RE.findall(q_norm))
    q_year, q_quarter = parse_period(period or query)

    def scores():
        for idx, doc_page in enumerate(summaries):
            if ticker and not same_label(doc_page.ticker, ticker):
                continue
            if scope and doc_page.scope and scope_key(doc_page.scope) != scope_key(scope):
                continue

            score = 0.0
            if doc_page.ticker and normalize_text(doc_page.ticker) in q_norm:
                score += 6.0
            elif ticker and same_label(doc_page.ticker, ticker):
                score += 6.0

            d_year, d_quarter = parse_period(doc_page.period)
            if q_year is not None and d_year == q_year:
                score += 3.0
                if q_quarter is not None and d_quarter == q_quarter:
                    score += 1.5
            elif period and matches_filters(doc_page, period=period):
                score += 3.0

            summary_words = _summary_words(_doc_summary_text(doc_page, header_chars))
            overlap = len(q_words & summary_words)
            score += min(4.0, overlap * 0.5)

            if score > 0:
                yield -score, idx, doc_page

    return [page for _, _, page in heapq.nsmallest(max(1, max_docs), scores())]


def build_curation_prompt(
    question: str,
    episode: Episode,
    candidate_refs: list[str],
    curated_refs: set[str],
    searches: list[str],
    curation_chars: int,
) -> str:
    """Prompt for HiREC Stage 2: Passage Filter + Answerability Check + Complementary Query."""
    lines = [f"Question: {question}"]
    if episode.env.tau is not None:
        lines.append(
            f"Question date: {episode.env.tau.isoformat()}. "
            "Only reports published on or before this date exist."
        )
    # Render slots without rule-verifier feedback (UNCHECKED keeps guidance purely LLM-driven).
    lines += ["", "Figures needed (slots):", *render_slots(episode, UNCHECKED)]
    if searches:
        lines += ["", "Searches already tried:", *searches]

    lines += ["", "Candidate pages retrieved so far:"]
    if not candidate_refs:
        lines.append("(no pages retrieved yet)")
    else:
        share = max(250, curation_chars // max(1, len(candidate_refs)))
        for ref in candidate_refs:
            idx = int(ref[1:]) - 1
            page = episode.pages[idx]
            tag = " [currently curated]" if ref in curated_refs else ""
            lines += [
                page_header(episode, page, UNCHECKED) + tag,
                snippet(page.text, episode.last_query or question, share),
                "",
            ]
    lines += [CURATION_HELP]
    return "\n".join(lines)


def _valid_page_refs(raw_refs: Any, total_pages: int) -> list[str]:
    if not isinstance(raw_refs, list):
        return []
    kept: list[str] = []
    for item in raw_refs:
        text = str(item).strip().upper()
        if text.startswith("P") and text[1:].isdigit():
            num = int(text[1:])
            if 1 <= num <= total_pages and f"P{num}" not in kept:
                kept.append(f"P{num}")
    return kept


class HiRECPipeline:
    """HiREC: Hierarchical Document->Passage Retrieval + Iterative LLM Evidence Curation."""

    mode = "hirec"

    def __init__(
        self,
        llm: LLMClientProtocol,
        environment_factory: Callable[[date | None], Environment],
        config: HiRECConfig | None = None,
    ) -> None:
        self.llm = llm
        self.environment_factory = environment_factory
        self.config = config or HiRECConfig()
        self.record = CHECKED if self.config.final_check else UNCHECKED

    def _hierarchical_retrieve(
        self,
        episode: Episode,
        summaries: list[SourcePage],
        query: str,
        ticker: str | None,
        period: str | None,
        scope: str | None,
    ) -> tuple[list[str], list[str]]:
        """Stage 1: Document-level narrowing followed by passage-level retrieval."""
        top_docs = rank_target_documents(
            query,
            summaries,
            ticker=ticker,
            period=period,
            scope=scope,
            max_docs=self.config.max_docs,
            header_chars=self.config.header_chars,
        )

        pages_before = len(episode.pages)
        doc_scopes: list[tuple[str | None, str | None, str | None]] = []
        for doc_page in top_docs:
            key = (doc_page.ticker or ticker, doc_page.period or period, doc_page.scope or scope)
            if key not in doc_scopes:
                doc_scopes.append(key)

        if not doc_scopes:
            doc_scopes = [(ticker, period, scope)]

        for d_ticker, d_period, d_scope in doc_scopes:
            cand = prepare(
                {
                    "action": "SEARCH",
                    "query": query,
                    "ticker": d_ticker,
                    "period": d_period,
                    "scope": d_scope,
                },
                episode,
                UNCHECKED,
            )
            if cand.problem is None:
                execute(cand, episode, UNCHECKED, lambda c, s, p, t: None)  # type: ignore[arg-type]

        # Fallback to an unfiltered passage search if document-scoped searches found no new page.
        if len(episode.pages) == pages_before and any(doc_scopes[0]):
            fallback = prepare({"action": "SEARCH", "query": query}, episode, UNCHECKED)
            if fallback.problem is None:
                execute(fallback, episode, UNCHECKED, lambda c, s, p, t: None)  # type: ignore[arg-type]

        new_refs = [f"P{i + 1}" for i in range(pages_before, len(episode.pages))]
        chosen_docs = [doc.doc_id for doc in top_docs]
        return chosen_docs, new_refs

    def run(
        self,
        question: str,
        sample_id: str = "",
        tau: date | None = None,
        **_: Any,
    ) -> RAGResult:
        started = time.perf_counter()
        cfg = self.config
        env = self.environment_factory(tau)
        attempts: list[dict[str, Any]] = []
        decomposition, calls = decompose(self.llm, question, env.tickers(), record=attempts)
        if decomposition is None:
            return not_understood_result(self.mode, question, sample_id, attempts, calls, started)

        episode = Episode(decomposition=decomposition, env=env)
        max_rounds = min(cfg.max_iterations, max(1, cfg.call_budget - 1))

        query = question
        ticker: str | None = None
        period: str | None = None
        scope: str | None = None

        curated_refs: list[str] = []
        tried_queries: set[tuple[str, str, str, str]] = set()
        search_log: list[str] = []
        used_calls = 0
        summaries = env.document_summaries()

        for iteration in range(1, max_rounds + 1):
            sig = (
                normalize_text(query),
                normalize_text(ticker or ""),
                normalize_text(period or ""),
                normalize_text(scope or ""),
            )
            if sig in tried_queries:
                break
            tried_queries.add(sig)

            chosen_docs, new_refs = self._hierarchical_retrieve(episode, summaries, query, ticker, period, scope)
            search_desc = f"{iteration}. query={query!r} (docs={len(chosen_docs)}, new_pages={len(new_refs)})"
            search_log.append(search_desc)

            # Pool shown to curator: already-curated pages + newly retrieved pages (bounded to last 10).
            candidate_refs = list(dict.fromkeys([*curated_refs, *new_refs]))
            if not candidate_refs and episode.pages:
                candidate_refs = [f"P{i + 1}" for i in range(max(0, len(episode.pages) - 6), len(episode.pages))]
            candidate_refs = candidate_refs[-10:]

            cur_prompt = build_curation_prompt(
                question=question,
                episode=episode,
                candidate_refs=candidate_refs,
                curated_refs=set(curated_refs),
                searches=search_log,
                curation_chars=cfg.curation_chars,
            )
            reply = self.llm.generate_json(user_prompt=cur_prompt, system_prompt=CURATION_SYSTEM)
            used_calls += 1

            payload = reply if isinstance(reply, dict) else {}
            kept = _valid_page_refs(payload.get("keep_pages"), len(episode.pages))
            if kept:
                curated_refs = kept
            elif not curated_refs and new_refs:
                curated_refs = new_refs[:3]

            answerable = bool(payload.get("answerable")) and bool(curated_refs)
            next_query = str(payload.get("complementary_query") or "").strip()
            next_ticker = str(payload.get("ticker") or "").strip() or None
            next_period = str(payload.get("period") or "").strip() or None
            next_scope = str(payload.get("scope") or "").strip() or None

            retrieved_ids = [page_id(episode.pages[int(r[1:]) - 1]) for r in new_refs]
            episode.traces.append(
                StepTrace(
                    step=len(episode.traces) + 1,
                    query=json.dumps(payload, ensure_ascii=False, default=str)[:1200],
                    retrieved_chunk_ids=retrieved_ids,
                    action_taken=(
                        f"HIREC {iteration} | docs {len(chosen_docs)}, new {len(new_refs)}, "
                        f"curated {curated_refs or '[]'}, answerable={answerable}"
                    ),
                )
            )

            if answerable or iteration >= max_rounds or used_calls + 1 >= cfg.call_budget:
                break
            if not next_query:
                break
            query, ticker, period, scope = next_query, next_ticker, next_period, next_scope

        # Stage 3: Final Claim Generation using ONLY the curated evidence pages.
        if curated_refs:
            episode.view = [episode.pages[int(r[1:]) - 1] for r in curated_refs]
        else:
            episode.view = episode.pages[-min(len(episode.pages), 5) :]

        if episode.view and used_calls < cfg.call_budget:
            gen_lines = [
                f"Question: {question}",
                *(
                    [
                        f"Question date: {env.tau.isoformat()}. "
                        "Only reports published on or before this date exist."
                    ]
                    if env.tau is not None
                    else []
                ),
                "",
                "Slots (the figures needed):",
                *render_slots(episode, UNCHECKED),
                "",
                "Curated evidence pages:",
            ]
            share = cfg.screen_chars // max(1, len(episode.view))
            for page in episode.view:
                gen_lines += [
                    page_header(episode, page, UNCHECKED),
                    snippet(page.text, question, share),
                    "",
                ]
            # READ_HELP holds the claim rules; the reply shape is written out per open slot,
            # as in the reading prompt of Single-pass RAG and Retry-on-Reject.
            gen_lines += ["", READ_HELP, reply_shape(open_lookup_slots(episode, UNCHECKED))]

            gen_reply = self.llm.generate_json(
                user_prompt="\n".join(gen_lines),
                system_prompt=TURN_SYSTEM,
            )
            used_calls += 1

            from vg_rag.verifier.claim_checks import verify_claim

            claim_logs = [
                execute(
                    prepare({**item, "action": "PROPOSE"}, episode, self.record),
                    episode,
                    self.record,
                    verify_claim,
                )[0]
                for item in claim_items(gen_reply)
            ]
            logged = "; ".join(claim_logs) or "no claim was written"
            if cfg.final_check:
                logged += f" | phi {episode.phi():.2f}"
            episode.traces.append(
                StepTrace(
                    step=len(episode.traces) + 1,
                    query=json.dumps(gen_reply, ensure_ascii=False, default=str)[:1200],
                    action_taken=f"PASS final | {logged}",
                )
            )

        decision = (
            decide(decomposition, episode.claims, env)
            if cfg.final_check
            else unchecked_decision(decomposition, episode.claims)
        )
        episode.traces.append(
            StepTrace(
                step=len(episode.traces) + 1,
                query="final check" if cfg.final_check else "no final check",
                action_taken=outcome_text(decision),
            )
        )
        return build_result(
            self.mode,
            question,
            sample_id,
            decision,
            episode,
            [slots_trace(decomposition), *episode.traces],
            calls + used_calls,
            started,
        )
