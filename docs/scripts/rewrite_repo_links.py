"""Python-Markdown extension for Zensical: rewrite repo-relative links outside docs/."""

from __future__ import annotations

import posixpath
import re
from pathlib import Path
from typing import Any

from markdown import Extension, Markdown
from markdown.preprocessors import Preprocessor
from zensical.extensions.context import ContextPreprocessor

REPO_BLOB = "https://github.com/juliandzzz/symrs/blob/main"
REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = (REPO_ROOT / "docs").resolve()
DOCS_README = (DOCS_ROOT / "README.md").resolve()
LINK_RE = re.compile(r"(\[[^\]]+\]\()([^)#\s]+)(#[^)\s]*)?(\))")


def rewrite_markdown(markdown: str, page_path: str) -> str:
    src_path = (DOCS_ROOT / page_path).resolve()
    page_dir = posixpath.dirname(page_path)

    def _replace(match: re.Match[str]) -> str:
        prefix, target, anchor, suffix = match.groups()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            return match.group(0)
        resolved = (src_path.parent / target).resolve()
        if resolved == DOCS_README:
            rel_index = posixpath.relpath("docs-index.md", start=page_dir or ".")
            return f"{prefix}{rel_index}{anchor or ''}{suffix}"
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


class RepoLinkPreprocessor(Preprocessor):
    """Rewrite repo-relative source links and docs/README.md references."""

    def run(self, lines: list[str]) -> list[str]:
        ctx = ContextPreprocessor.from_markdown(self.md)
        if ctx is None or not ctx.page.path:
            return lines
        rewritten = rewrite_markdown("\n".join(lines), ctx.page.path)
        return rewritten.split("\n")


class RepoLinkExtension(Extension):
    """Register :class:`RepoLinkPreprocessor` before Markdown link parsing."""

    def extendMarkdown(self, md: Markdown) -> None:
        md.preprocessors.register(RepoLinkPreprocessor(md), "symrs_repo_links", 28)


def makeExtension(**kwargs: Any) -> RepoLinkExtension:
    """Return the Python-Markdown extension instance."""
    return RepoLinkExtension(**kwargs)
