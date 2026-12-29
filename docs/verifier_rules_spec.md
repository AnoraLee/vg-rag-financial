# Rule-Based Verifier Specification (R1–R5)

Each rule returns structured `RuleViolation` records with `action` in `{"re_retrieve", "re_reason", "re_calculate"}` and optional `suggested_query` / `suggested_filter` for Qdrant payload filtering. All rules can be toggled independently in `configs/verifier_rules.yaml` for ablation studies.

| Rule | Name | Checks Performed | Primary Action |
|---|---|---|---|
| **R1** | Period / Entity / Scope | Requested company, fiscal year(s), quarter(s) (EN `Q1 2023` & VI `Quý 1 2023`), and consolidation scope (`consolidated`/`hợp nhất` vs `separate`/`riêng`) match cited chunks. | `re_retrieve` with metadata filter |
| **R2** | Unit / Scale / Currency | Monetary scale consistency across operands (`thousands`/`nghìn`, `millions`/`triệu`, `billions`/`tỷ`, `%`), currency consistency (`USD`, `VND`, `EUR`), and alignment with question expectations. | `re_reason` |
| **R3** | Numerical Grounding | Every `ExtractedFact.value` must appear in the text of its cited `chunk_id` (handles comma separators, rounding tolerances, and accounting negatives in parentheses `(1,234)`). | `re_reason` (or `re_retrieve` if chunk missing) |
| **R4** | Symbolic Arithmetic | Evaluates `draft.formula` via strict Python AST sandbox (`+`, `-`, `*`, `/`, `**`, `abs`, `round`, `min`, `max`, `pow`, `sum`) and compares against `draft.numeric_answer`. Supports deterministic auto-correction when R4 is the sole error. | `re_calculate` |
| **R5** | Section / Footnote Completeness | Verifies all cited `chunk_id`s exist in the retrieved pool, requested statement sections (`income_statement`, `balance_sheet`, `cash_flow`) are covered, and cross-referenced footnotes (`Note X` / `Thuyết minh X`) are retrieved. | `re_retrieve` with `section` / `note_ref` filter |

## Ablation Configuration

Edit `configs/verifier_rules.yaml`:

```yaml
r1_period_entity_scope: true
r2_unit_scale: true
r3_numerical_grounding: true
r4_symbolic_arithmetic: true
r5_section_note_completeness: true
relative_tolerance: 0.01
absolute_tolerance: 0.0001
auto_correct_r4_only: true
```
