"""Slice filter predicates as code. Each module: PROJECT_COLUMNS (metadata only, never text),
CFG (thresholds; overridden by measured values from build_log.json policy_overrides),
apply(row, cfg) -> (keep: bool, score_u8: int, weight_u8: int)."""
