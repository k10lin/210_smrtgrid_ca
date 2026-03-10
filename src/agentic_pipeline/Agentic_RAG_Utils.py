OPERATOR_PREFIXES = [
    "time_window_filter",
    "extreme_event_subset",
    "aggregation",
    "normalization",
    "document_lookup",
    "concept_retrieval"
]

def get_base_feature(feature: str) -> str:
    base = feature
    prefixes = sorted(OPERATOR_PREFIXES, key=len, reverse=True)
    changed = True
    while changed:
        changed = False
        for op in prefixes:
            prefix = f"{op}_"
            if base.startswith(prefix):
                base = base[len(prefix):]
                changed = True
                break
    return base
