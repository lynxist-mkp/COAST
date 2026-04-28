from __future__ import annotations

import re
from collections.abc import Sequence


def chunk_expression(
    expression: str,
    manual_sub_queries: Sequence[str] | None = None,
    *,
    force_single_clause: bool = False,
) -> list[str]:
    text = str(expression or "").strip()
    if manual_sub_queries:
        return [str(item).strip() for item in manual_sub_queries if str(item).strip()]
    if force_single_clause:
        return [text] if text else []
    normalized = text.replace("，", ",").replace("；", ";")
    pattern = re.compile(
        r"\s*(?:,?\s+and\s+then\s+|,?\s+then\s+|,?\s+after\s+that\s+|,?\s+afterwards\s+|"
        r",?\s+subsequently\s+|,?\s+followed\s+by\s+|,?\s+while\s+|;|接着|然后|之后|接著|随后)\s*",
        flags=re.IGNORECASE,
    )
    parts = [part.strip(" ,;") for part in pattern.split(normalized) if part.strip(" ,;")]
    return parts or ([text] if text else [])


__all__ = ["chunk_expression"]
