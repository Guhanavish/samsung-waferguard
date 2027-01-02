# ADR-003: Hypothesis-Testing Agent with Deterministic Safety Gates & Signed Human Approval

- **Status:** Accepted
- **Context:** Generic chatbots blame downstream inspection tools (`INSP-11`), hallucinate SOP IDs, suffer confirmation bias, and pose severe safety risk if allowed to issue autonomous equipment holds.
- **Decision:** Structure investigation as a bounded (`<= 4` loops) LangGraph `OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE -> DRAFT` loop guarded by `DownstreamBlameGate`, `FalsificationGate`, `CitationValidator`, `TechnicianNoteInjectionGuard`, `@circuit_breaker` rule-based fallback, `HashChainAuditLog`, and HMAC-verified `ApprovalGate`.
- **Consequences:** Zero downstream-blame dossiers, 100% falsification & citation rigor, tamper-evident audit logs, and zero unauthorised equipment actions.
