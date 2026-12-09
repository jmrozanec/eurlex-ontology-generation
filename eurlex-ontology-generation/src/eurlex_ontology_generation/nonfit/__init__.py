"""Non-fit tracking (T16): find provisions the rule schema cannot hold properly.

A *non-fit* is a provision that ends up squeezed into the schema's catch-alls
(free-text ``condition`` constraints, ``action = other``, free-named
``legal_patterns``) or is not extracted at all because it is not a plain
must / may / must-not (amendment instructions, entry-into-force dates,
derogations). Each case becomes one :class:`NonFitRecord` with a verbatim
quote from the chunk, so a human can trace it to the source text.

Modules:
- ``record``: the record format, quote anchoring, JSONL I/O.
- ``detectors``: deterministic, model-agnostic detectors (no LLM calls).
- ``log``: the per-act log the extraction agent's ``report_nonfit`` tool writes during a run.
- ``scan``: run the detectors over a run folder and write the log.
- ``evaluate``: recall of the log against the gap-flagged gold rules.
"""
