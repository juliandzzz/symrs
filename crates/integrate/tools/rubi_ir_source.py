"""Discover integration-rule files and Rubi.m's static load schedule."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NoReturn

from rubi_syntax import _mask_comments, _tokenize


class SourceError(ValueError):
    """The checkout does not have the expected static Rubi loader."""


@dataclass(frozen=True, slots=True)
class SourceFile:
    path: Path
    relative: str
    loader_line: int | None
    elementary: bool | None
    chapter: int
    section: str

    def active(self, elementary: bool) -> bool:
        return self.loader_line is not None and (
            self.elementary is None or self.elementary == elementary
        )


def discover(checkout: Path) -> list[SourceFile]:
    package = checkout / "Rubi"
    directory = package / "IntegrationRules"
    loader = package / "Rubi.m"
    if not directory.is_dir() or not loader.is_file():
        raise SourceError(f"not a Rubi checkout: {checkout}")
    disk = {path.relative_to(directory).as_posix() for path in directory.rglob("*.m")}
    if not disk:
        raise SourceError(f"no .m files under {directory}")
    schedule = _Loader(loader).load_schedule()
    result = []
    seen = set()
    for relative, line, elementary in schedule:
        if relative not in disk:
            raise SourceError(f"{loader}:{line}: rule file does not exist: {relative}")
        if relative in seen:
            raise SourceError(f"{loader}:{line}: a second load of {relative} has undefined precedence")
        result.append(_source_file(directory, relative, line, elementary))
        seen.add(relative)
    result.extend(_source_file(directory, relative, None, None) for relative in sorted(disk - seen))
    return result


def _source_file(directory: Path, relative: str, line: int | None, elementary: bool | None) -> SourceFile:
    path = PurePosixPath(relative)
    chapter = re.match(r"([0-9]+) ", path.parts[0])
    section = re.match(r"([0-9]+(?:\.[0-9]+)*[a-z]?)\s", path.stem)
    if chapter is None or not 1 <= int(chapter[1]) <= 255:
        raise SourceError(f"cannot infer chapter from {relative}")
    return SourceFile(directory / path, relative, line, elementary, int(chapter[1]),
                      section[1] if section else path.stem)


_Load = tuple[str, int, bool | None]


class _Loader:
    def __init__(self, path: Path):
        self.path = path
        source = path.read_text(encoding="utf-8-sig")
        masked = _mask_comments(source, path)
        self.tokens = [(token.text, token.line)
                       for token in _tokenize(masked, path, source.splitlines())]
        self.index = 0

    def load_schedule(self) -> list[_Load]:
        self._seek(("LoadRules", "[", "$utilityPackage", "]", ";"))
        schedule = self._loads(None, "$RuleCount")
        self._expect("$RuleCount", "=", "Length", "[", "DownValues", "[", "Int", "]", "]", ";")
        if not schedule:
            self._fail("empty integration-rule load schedule")
        return schedule

    def _loads(self, elementary: bool | None, stop: str, *other_stops: str) -> list[_Load]:
        result = []
        while self._peek() not in (stop, *other_stops):
            if self._accept(";"):
                continue
            if elementary is None and self._accept("If"):
                self._expect("[", "$LoadElementaryFunctionRules", "===", "True", ",")
                result.extend(self._loads(True, "]", ","))
                if self._accept(","):
                    result.extend(self._loads(False, "]"))
                self._expect("]")
                continue
            line = self._line()
            self._expect("LoadRules", "[", "FileNameJoin", "[", "{")
            parts = [self._component()]
            while self._accept(","):
                parts.append(self._component())
            self._expect("}", "]", "]")
            result.append(("/".join(parts) + ".m", line, elementary))
        return result

    def _component(self) -> str:
        value = self._peek()
        if not value.startswith('"') or not value.endswith('"'):
            self._fail("expected a literal rule path component")
        component = value[1:-1]
        if component in {"", ".", ".."} or any(c in component for c in '/\\"'):
            self._fail("unsupported rule path component")
        self.index += 1
        return component

    def _seek(self, target: tuple[str, ...]) -> None:
        values = tuple(value for value, _ in self.tokens)
        matches = [i for i in range(len(values)) if values[i:i + len(target)] == target]
        if len(matches) != 1:
            self._fail("expected one LoadRules[$utilityPackage] anchor")
        self.index = matches[0] + len(target)

    def _expect(self, *values: str) -> None:
        for value in values:
            if not self._accept(value):
                self._fail(f"expected {value!r} in the static rule loader, got {self._peek()!r}")

    def _accept(self, value: str) -> bool:
        if self._peek() == value:
            self.index += 1
            return True
        return False

    def _peek(self) -> str:
        return self.tokens[self.index][0] if self.index < len(self.tokens) else "<EOF>"

    def _line(self) -> int:
        return self.tokens[min(self.index, len(self.tokens) - 1)][1] if self.tokens else 1

    def _fail(self, message: str) -> NoReturn:
        raise SourceError(f"{self.path}:{self._line()}: {message}")
