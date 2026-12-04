"""MkDocs hook: turn repo-relative source links (outside docs/) into GitHub blob URLs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

REPO_BLOB = "https://github.com/juliandzzz/symrs/blob/main"
REPO_ROOT = Path(".").resolve()
DOCS_ROOT = (REPO_ROOT / "docs").resolve()
LINK_RE = re.compile(r"(\[[^\]]+\]\()([^)#\s]+)(#[^)\s]*)?(\))")


def on_page_markdown(markdown: str, *, page: Any, **kwargs: Any) -> str:
    src_path = (DOCS_ROOT / page.file.src_path).resolve()

    def _replace(match: re.Match[str]) -> str:
        prefix, target, anchor, suffix = match.groups()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)
        resolved = (src_path.parent / target).resolve()
        try:
            resolved.relative_to(DOCS_ROOT)
            return match.group(0)
        except ValueError:
            pass
        try:
            rel = resolved.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return match.group(0)
        return f"{prefix}{REPO_BLOB}/{rel}{anchor or ''}{suffix}"

    return LINK_RE.sub(_replace, markdown)
