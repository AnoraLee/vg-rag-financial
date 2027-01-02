"""Run the slot-based methods of the proposal on one benchmark.

Step-by-step methods: ReAct, Multi-rollout Voting, VG-RAG, Self-Eval Search.
Turn-level methods: Single-pass RAG (with or without the final check) and Retry-on-Reject.

All of them use the same slots, the same claim format and the same final check (the six claim
checks). Budget in LLM calls per question, with the defaults below:
- single_pass: 1 slot call + 1 generation                 = 2
- retry:     1 slot call + 1 pass + up to 8 retries of 2  = 18
- react:     1 slot call + up to 18 steps of 1 candidate    = 19
- voting:    1 slot call + 3 rollouts of up to 6 steps      = 19
- vg_rag:    1 slot call + up to 6 steps of 3 candidates    = 19
- vg_rag_adaptive: 1 slot call + up to 18 steps / 18 calls with adaptive 1-3 candidates = 19
- self_eval: 1 slot call + 18 calls shared by candidates and the LLM's judgments = 19

VG-RAG runs the checks after every PROPOSE and uses the result as feedback, to choose among
the candidates, and to stop. Each of these can be switched off for an ablation. Self-Eval
Search is the same loop with the same switches; the LLM judges each claim instead of the rules.

A pass of the turn-level methods is one retrieval and one generation. Retry-on-Reject gets the
reasons for a rejection only after a complete pass, then searches and writes its claims again.

The corpus has no publication dates yet, so these runs have no question date and the time
lock is off. Give the environment a `published` table and pass `tau` to switch it on.
"""

from __future__ import annotations

import argparse
import textwrap
from collections import Counter
from pathlib import Path

from vg_rag.agent import (
    AgentConfig,
    HiRECConfig,
    HiRECPipeline,
    MultiRolloutVotingPipeline,
    ReActPipeline,
    RetrieverEnvironment,
    RetryOnRejectPipeline,
    SelfEvalSearchPipeline,
    SinglePassPipeline,
    VerifierGuidedPipeline,
    page_from_chunk,
    retry_config,
    vg_rag_config,
)
from vg_rag.agent.guided import vg_rag_adaptive_config
from vg_rag.config import load_config
from vg_rag.eval import (
    format_summary_markdown,
    run_evaluation,
)
from vg_rag.eval.runner import describe_run
from vg_rag.eval.selective import format_selective_table
from vg_rag.ingestion import load_chunks_jsonl, load_eval_samples_jsonl
from vg_rag.ingestion.loaders import _try_parse_numeric
from vg_rag.llm import OpenAICompatibleLLMClient
from vg_rag.retrieval import open_retriever
from vg_rag.schemas import RAGResult, StepTrace

# How each dataset writes numbers, and the scope assumed when a chunk does not state one.
# FinanceBench is made of US filings (10-K, 10-Q, 8-K), whose statements are consolidated.
DATASET_SETTINGS = {
    "financebench": {"number_locale": "en", "default_scope": "consolidated"},
    "tatqa": {"number_locale": "en", "default_scope": None},
    "finqa": {"number_locale": "en", "default_scope": "consolidated"},
    # LOFin is made of the same kind of US filings.
    "lofin": {"number_locale": "en", "default_scope": "consolidated"},
}
FALLBACK_SETTINGS = {"number_locale": "vi", "default_scope": None}
DEFAULT_STEPS = {
    "react": 18,
    "voting": 6,
    "vg_rag": 6,
    "vg_rag_adaptive": 18,
    "self_eval": 6,
    "hirec": 17,
}
GUIDED = {"vg_rag": VerifierGuidedPipeline, "self_eval": SelfEvalSearchPipeline}


class KeepGoing:
    """Record failed questions in the trace and continue the run."""

    def __init__(self, inner, mode: str) -> None:
        self.inner = inner
        self.mode = mode
        self.errors: list[tuple[str, str]] = []

    def run(self, question: str, sample_id: str = "", **kwargs) -> RAGResult:
        try:
            return self.inner.run(question, sample_id=sample_id, **kwargs)
        except Exception as error:  # noqa: BLE001
            self.errors.append((sample_id, repr(error)))
            trace = StepTrace(step=0, query="error", action_taken=f"error: {error!r}"[:500])
            return RAGResult(
                sample_id=sample_id,
                mode=self.mode,
                question=question,
                final_answer="ERROR (this question crashed; see the trace)",
                steps=[trace],
            )


def refusal_kinds(results: list[RAGResult]) -> Counter[str]:
    """How the refused questions ended: strong, weak, agent or not_understood."""
    kinds: Counter[str] = Counter()
    for result in results:
        ends = [step.action_taken for step in result.steps if step.action_taken.startswith("refused (")]
        if ends and not result.verified:
            kinds[ends[-1][len("refused (") : ends[-1].index(")")]] += 1
    return kinds


def print_traces(samples: list, results: list[RAGResult], width: int = 64) -> None:
    """Show every question step by step: what was done, and the model's own JSON behind it.

    Lines are folded at `width` characters so that a notebook shows them without sideways
    scrolling.
    """

    def show(label: str, text: str) -> None:
        print(
            textwrap.fill(
                " ".join(text.split()),
                width=width,
                initial_indent=label,
                subsequent_indent=" " * len(label),
            )
        )

    by_id = {sample.sample_id: sample for sample in samples}
    for result in results:
        sample = by_id.get(result.sample_id)
        gold = sample.gold_answer if sample else "?"
        print()
        show("=== ", f"{result.sample_id} | gold: {str(gold)[:80]} | answer: {result.final_answer[:80]}")
        show("Q:  ", result.question[:400])
        for step in result.steps:
            show(f"{step.step:>2} | ", step.action_taken[:600])
            if step.query and step.query[:1] in "{[":
                show("   model: ", step.query[:1500])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one slot-based method of the proposal.")
    parser.add_argument(
        "--mode",
        choices=[
            "single_pass",
            "retry",
            "react",
            "voting",
            "vg_rag",
            "vg_rag_adaptive",
            "self_eval",
            "hirec",
        ],
        required=True,
    )
    parser.add_argument("--dataset", default="financebench")
    parser.add_argument("--eval-file", default=None)
    parser.add_argument("--chunks-file", default=None, help="Processed chunks JSONL (company list).")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--tag", default=None, help="Optional variant tag appended to canonical run name.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--numeric-only",
        action="store_true",
        help="Keep only questions whose gold answer is a number (the agent answers with a number).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Action steps per rollout. Default: 18 for react and vg_rag_adaptive, 6 for the other modes.",
    )
    parser.add_argument(
        "--no-final-check",
        action="store_true",
        help="single_pass only: take the claims as written (Single-pass RAG without verifier).",
    )
    parser.add_argument(
        "--call-budget",
        type=int,
        default=18,
        help="LLM calls after the slot call (retry, hirec, and vg_rag_adaptive).",
    )
    parser.add_argument("--rollouts", type=int, default=3, help="Rollouts (voting only).")
    parser.add_argument(
        "--vote-temperature",
        type=float,
        default=0.7,
        help="Sampling temperature of the rollouts (voting only).",
    )
    parser.add_argument(
        "--candidates", type=int, default=3, help="Candidates per step (vg_rag and self_eval)."
    )
    parser.add_argument(
        "--adaptive-base-candidates",
        type=int,
        default=2,
        help="Desired candidates k on step 1 or after progress (vg_rag_adaptive only).",
    )
    parser.add_argument(
        "--adaptive-stall-candidates",
        type=int,
        default=3,
        help="Desired candidates k after a step without progress (vg_rag_adaptive only; 2 keeps k fixed).",
    )
    parser.add_argument(
        "--candidate-temperature",
        type=float,
        default=0.7,
        help="Sampling temperature when there is more than one candidate (vg_rag, vg_rag_adaptive, self_eval).",
    )
    parser.add_argument("--no-feedback", action="store_true", help="Ablation: no reason feedback.")
    parser.add_argument("--no-page-tags", action="store_true", help="Ablation: no page labels.")
    parser.add_argument(
        "--no-strong-refusal",
        action="store_true",
        help="Ablation: do not refuse from the index before searching.",
    )
    parser.add_argument(
        "--show-traces",
        action="store_true",
        help="Print, for every question, each step and what the model wrote (for small runs).",
    )
    parser.add_argument("--base-config", help="Override the base config selected for this dataset.")
    parser.add_argument("--llm-config", default="configs/llm_ollama.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(dataset=args.dataset, base_config_path=args.base_config, llm_config_path=args.llm_config)
    eval_path = (
        Path(args.eval_file)
        if args.eval_file
        else Path(cfg.paths.eval_data) / f"{args.dataset}_eval.jsonl"
    )
    samples = load_eval_samples_jsonl(eval_path)
    if args.numeric_only:
        samples = [
            sample
            for sample in samples
            if sample.gold_numeric is not None or _try_parse_numeric(sample.gold_answer) is not None
        ]
    if args.limit is not None:
        samples = samples[: args.limit]

    chunks_path = (
        Path(args.chunks_file)
        if args.chunks_file
        else Path(cfg.paths.processed_data) / f"{args.dataset}_chunks.jsonl"
    )
    chunks = load_chunks_jsonl(chunks_path)
    catalogue = sorted({chunk.metadata.company for chunk in chunks if chunk.metadata.company})
    settings = DATASET_SETTINGS.get(args.dataset, FALLBACK_SETTINGS)
    # The whole corpus as pages: the index VG-RAG asks "can any document hold this slot?".
    index_pages = [
        page_from_chunk(
            chunk,
            number_locale=settings["number_locale"],
            default_scope=settings["default_scope"],
        )
        for chunk in chunks
    ]
    unchecked = args.mode in {"single_pass", "hirec"} and args.no_final_check
    if args.dataset == "tatqa" and not unchecked and not any(p.ticker and p.scope for p in index_pages):
        raise SystemExit(
            "TAT-QA excerpts lack the company and reporting scope required by the slot verifier. "
            "Use the baseline preset for this corpus or supply sourced metadata before a checked run."
        )
    max_steps = args.max_steps if args.max_steps is not None else DEFAULT_STEPS.get(args.mode, 0)
    label = args.mode
    if args.mode == "single_pass":
        label = "single_pass_unchecked" if args.no_final_check else "single_pass_checked"
        size = "1 pass"
    elif args.mode == "retry":
        label = "retry_on_reject"
        size = f"up to {retry_config(args.call_budget).max_passes} passes"
    elif args.mode == "hirec":
        size = f"up to {min(max_steps, max(1, args.call_budget - 1))} curation rounds"
    elif args.mode == "vg_rag_adaptive":
        size = (
            f"adaptive call_budget={args.call_budget}, max_steps={max_steps}, "
            f"k={args.adaptive_base_candidates}/{args.adaptive_stall_candidates}"
        )
    else:
        size = f"max_steps={max_steps}"
    run_name, run_metadata = describe_run(
        args.dataset, label, cfg.llm, eval_path,
        run_name=args.run_name, tag=args.tag, limit=args.limit,
    )
    print(
        f"[08] {label}: {len(samples)} questions, {len(catalogue)} companies, "
        f"{len(index_pages)} pages, k={cfg.retrieval.top_k}, {size}, time lock off"
    )

    llm = OpenAICompatibleLLMClient(cfg.llm)

    with open_retriever(cfg) as retriever:

        def environment_factory(tau):  # one fresh environment per question (and per rollout)
            return RetrieverEnvironment(
                retriever,
                catalogue,
                tau=tau,
                top_k=cfg.retrieval.top_k,
                number_locale=settings["number_locale"],
                default_scope=settings["default_scope"],
                index_pages=index_pages,
            )

        if args.mode == "single_pass":
            pipeline = SinglePassPipeline(
                llm=llm,
                environment_factory=environment_factory,
                final_check=not args.no_final_check,
            )
        elif args.mode == "retry":
            pipeline = RetryOnRejectPipeline(
                llm=llm,
                environment_factory=environment_factory,
                config=retry_config(args.call_budget),
            )
        elif args.mode == "hirec":
            pipeline = HiRECPipeline(
                llm=llm,
                environment_factory=environment_factory,
                config=HiRECConfig(
                    max_iterations=max_steps,
                    call_budget=args.call_budget,
                    final_check=not args.no_final_check,
                ),
            )
        elif args.mode == "vg_rag_adaptive":
            pipeline = VerifierGuidedPipeline(
                llm=llm,
                environment_factory=environment_factory,
                config=vg_rag_adaptive_config(
                    max_steps=max_steps,
                    call_budget=args.call_budget,
                    base_candidates=args.adaptive_base_candidates,
                    stall_candidates=args.adaptive_stall_candidates,
                    candidate_temperature=args.candidate_temperature,
                    feedback=not args.no_feedback,
                    tag_pages=not args.no_page_tags,
                    strong_refusal=not args.no_strong_refusal,
                ),
            )
        elif args.mode in GUIDED:  # one setting for both, so that only the judge differs
            pipeline = GUIDED[args.mode](
                llm=llm,
                environment_factory=environment_factory,
                config=vg_rag_config(
                    max_steps=max_steps,
                    candidates=args.candidates,
                    candidate_temperature=args.candidate_temperature,
                    feedback=not args.no_feedback,
                    tag_pages=not args.no_page_tags,
                    strong_refusal=not args.no_strong_refusal,
                ),
            )
        else:
            pipeline = ReActPipeline(
                llm=llm,
                environment_factory=environment_factory,
                config=AgentConfig(max_steps=max_steps),
            )
            if args.mode == "voting":
                pipeline = MultiRolloutVotingPipeline(
                    pipeline, rollouts=args.rollouts, temperature=args.vote_temperature
                )

        guarded = KeepGoing(pipeline, label)
        results, summary = run_evaluation(
            pipeline=guarded,
            samples=samples,
            run_name=run_name,
            outputs_dir=cfg.paths.outputs,
            run_metadata=run_metadata,
        )

    calls = [result.num_steps for result in results]
    print(format_summary_markdown(summary, title=f"{label} run: {run_name}"))
    print(format_selective_table([(run_name, summary["selective"])]))
    out_root = Path(cfg.paths.outputs)
    print(
        f"[08] Saved outputs -> {out_root / 'runs' / f'{run_name}.jsonl'}, "
        f"{out_root / 'reports' / f'{run_name}.json'}, "
        f"{out_root / 'reports' / f'{run_name}.md'}"
    )
    if calls:
        print(f"LLM calls per question: mean {sum(calls) / len(calls):.1f}, max {max(calls)}")
    if args.show_traces:
        print_traces(samples, results)
    kinds = refusal_kinds(results)
    if kinds:
        print("Refusals by kind: " + ", ".join(f"{kind} {count}" for kind, count in sorted(kinds.items())))
    if guarded.errors:
        print(
            f"WARNING: {len(guarded.errors)} of {len(samples)} questions crashed and are counted "
            "as refusals above. Do not report this table before rerunning them:"
        )
        for sample_id, message in guarded.errors[:20]:
            print(f"  {sample_id}: {message[:200]}")


if __name__ == "__main__":
    main()
