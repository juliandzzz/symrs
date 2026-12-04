"""Audit the full MIT RUBI corpus or emit a static CAS rule table without Wolfram."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rubi_ir_emit import emit
from rubi_ir_lower import LoweredRule, LoweringError, lower
from rubi_ir_source import SourceError, SourceFile, discover
from rubi_syntax import ParseError, ParseIssue, Rule, read_rules


@dataclass(frozen=True, slots=True)
class LocatedRule:
    source: SourceFile
    line: int
    rule: LoweredRule
    occurrence: int
    quarantine: str | None = None

    @property
    def id(self) -> str:
        suffix = f"#{self.occurrence}" if self.occurrence > 1 else ""
        return f"{self.source.relative}:{self.line}{suffix}"


@dataclass(frozen=True, slots=True)
class Diagnostic:
    line: int
    stage: str
    message: str
    column: int | None = None


@dataclass(slots=True)
class FileAudit:
    source: SourceFile
    parsed: int
    rules: list[LocatedRule]
    failures: list[Diagnostic]
    step_fallbacks: int = 0


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("upstream", type=Path, help="RUBI repository checkout")
    cli.add_argument(
        "--audit",
        action="store_true",
        help="report corpus coverage, diagnostics, and required host IDs",
    )
    cli.add_argument(
        "--emit",
        "--output",
        type=Path,
        metavar="DIR",
        help="write static Rust tables to DIR",
    )
    cli.add_argument(
        "--check", action="store_true", help="verify --emit DIR without changing files"
    )
    cli.add_argument(
        "--no-elementary",
        action="store_true",
        help="set $LoadElementaryFunctionRules=False",
    )
    cli.add_argument(
        "--include-unloaded",
        action="store_true",
        help="also emit never-loaded files in path order, before the active terminal fallback",
    )
    cli.add_argument(
        "--section",
        action="append",
        default=[],
        metavar="PREFIX",
        help="emit only matching chapter sections (repeatable sample filter)",
    )
    cli.add_argument(
        "--limit", type=int, help="emit at most this many rules (sample filter)"
    )
    args = cli.parse_args()
    if not (args.audit or args.emit):
        cli.error("select --audit and/or --emit DIR")
    if not args.emit and (
        args.check or args.include_unloaded or args.section or args.limit is not None
    ):
        cli.error("--check, --include-unloaded, --section and --limit require --emit")
    if args.limit is not None and args.limit < 1:
        cli.error("--limit must be positive")
    try:
        compiled = compile_corpus(args.upstream)
        elementary = not args.no_elementary
        if args.audit:
            print_audit(compiled, elementary)
        if args.emit:
            sources = [
                report
                for report in compiled
                if report.source.active(elementary)
                or (args.include_unloaded and report.source.loader_line is None)
            ]
            ordered = select_rules(compiled, elementary, args.include_unloaded)
            if args.section:
                sections = tuple(args.section)
                sources = [
                    report
                    for report in sources
                    if report.source.section.startswith(sections)
                ]
                ordered = [
                    entry
                    for entry in ordered
                    if entry.source.section.startswith(sections)
                ]
            if args.limit is not None:
                ordered = ordered[: args.limit]
            if not ordered:
                cli.error("no lowered rules selected for emission")
            emit(args.emit, ordered, sources, check=args.check)
            represented = len({entry.source.relative for entry in ordered})
            verb = "Verified" if args.check else "Emitted"
            print(
                f"{verb} {len(ordered):,} typed rules from {represented:,} of {len(sources):,} audited files in {args.emit}"
            )
    except (OSError, ValueError) as error:
        cli.error(str(error))


def compile_corpus(upstream: Path) -> list[FileAudit]:
    return [_compile_file(source) for source in discover(upstream)]


def select_rules(
    corpus: list[FileAudit],
    elementary: bool,
    include_unloaded: bool = False,
) -> list[LocatedRule]:
    active = [
        rule
        for report in corpus
        if report.source.active(elementary)
        for rule in report.rules
        if rule.quarantine is None
    ]
    fallbacks = [index for index, rule in enumerate(active) if rule.rule.terminal]
    if fallbacks and fallbacks != [len(active) - 1]:
        raise SourceError(
            "authored catch-all CannotIntegrate must occur once, after the active rules"
        )
    if include_unloaded:
        supplemental = [
            rule
            for report in corpus
            if report.source.loader_line is None
            for rule in report.rules
            if not rule.rule.terminal and rule.quarantine is None
        ]
        position = fallbacks[0] if fallbacks else len(active)
        active[position:position] = supplemental
    return active


def print_audit(corpus: list[FileAudit], elementary: bool) -> None:
    active = [report for report in corpus if report.source.active(elementary)]
    disabled = [
        report
        for report in corpus
        if report.source.loader_line is not None
        and not report.source.active(elementary)
    ]
    dormant = [report for report in corpus if report.source.loader_line is None]
    print("RUBI audit (offline; non-display $LoadShowSteps=False branch)")
    print(
        f"Default emission: Rubi.m LoadRules order, then source order; elementary={elementary}."
    )
    print("This is authored order, not Mathematica's finalized DownValues order.")
    print(
        "Never-loaded files are audited, not emitted by default. Active terminal fallback stays last."
    )
    for label, reports in (
        ("Corpus", corpus),
        ("Active loader", active),
        ("Disabled loader branches", disabled),
        ("Never loaded", dormant),
    ):
        parsed = sum(report.parsed for report in reports)
        rules = sum(len(report.rules) for report in reports)
        parse = sum(d.stage == "parse" for report in reports for d in report.failures)
        lowering = sum(
            d.stage == "lower" for report in reports for d in report.failures
        )
        step_fallbacks = sum(report.step_fallbacks for report in reports)
        print(
            f"{label}: {len(reports):,} files; {parsed:,} parsed; {rules:,} lowered; "
            f"{parse:,} parse failures; {lowering:,} lowering failures."
        )
        if step_fallbacks:
            print(
                f"  {parsed - step_fallbacks:,} top-level definitions + {step_fallbacks:,} non-display fallbacks."
            )
    quarantined = [entry for report in active for entry in report.rules if entry.quarantine]
    emitted = sum(len(report.rules) for report in active) - len(quarantined)
    print(f"Active emission: {emitted:,} executable rules; {len(quarantined):,} quarantined upstream defects.")
    for entry in quarantined:
        print(f"  {entry.id}: {entry.quarantine}")
    rules = [entry.rule for report in corpus for entry in report.rules]
    active_rules = [entry.rule for report in active for entry in report.rules]
    host_dependent = sum(
        bool(rule.host.predicates or rule.host.builtins) for rule in rules
    )
    active_host_dependent = sum(
        bool(rule.host.predicates or rule.host.builtins) for rule in active_rules
    )
    print(
        f"Typed predicate/builtin dispatch: {host_dependent:,} lowered rules ({active_host_dependent:,} active); "
        f"{len(rules) - host_dependent:,} without those IDs."
    )
    print(
        "Required host IDs are dependencies, not proof that a particular host implements them."
    )
    for category in ("predicates", "builtins"):
        total = _host_use(rules, category)
        selected = _host_use(active_rules, category)
        print(f"Host {category} (dependent rules: corpus / active):")
        for name in sorted(total):
            print(f"  {name}: {total[name]:,} / {selected[name]:,}")
    if dormant:
        print("Files not loaded by Rubi.m:")
        for report in dormant:
            print(f"  {report.source.relative}")
    if any(report.failures for report in corpus):
        print("Diagnostics:")
        for report in corpus:
            for diagnostic in report.failures:
                column = (
                    f":{diagnostic.column}" if diagnostic.column is not None else ""
                )
                print(
                    f"  {report.source.relative}:{diagnostic.line}{column}: "
                    f"{diagnostic.stage}: {diagnostic.message}"
                )


def _compile_file(source: SourceFile) -> FileAudit:
    issues: list[ParseIssue] = []
    report = FileAudit(source, 0, [], [])
    occurrences: Counter[int] = Counter()
    step_lines: list[int] = []
    try:
        for rule in read_rules(
            source.path,
            issues=issues,
            full=True,
            include_step_fallbacks=True,
            step_fallback_lines=step_lines,
        ):
            report.parsed += 1
            occurrences[rule.line] += 1
            try:
                lowered = lower(rule)
            except LoweringError as error:
                report.failures.append(Diagnostic(rule.line, "lower", str(error)))
                continue
            report.rules.append(
                LocatedRule(source, rule.line, lowered, occurrences[rule.line], _quarantine(source, rule))
            )
    except ParseError as error:
        report.failures.append(
            Diagnostic(error.line, "parse", error.message, error.column)
        )
    report.step_fallbacks = len(step_lines)
    report.failures.extend(
        Diagnostic(issue.line, "parse", issue.message, issue.column) for issue in issues
    )
    report.failures.sort(key=lambda failure: (failure.line, failure.column or 0))
    return report


def _quarantine(source: SourceFile, rule: Rule) -> str | None:
    # For L=Log[c*x^n], the proposed G(L)/n differentiates to G'(L)/x, not G(L)/x.
    # At G(0)=0 (Erf, FresnelC, or Sin with the faulty variable guard), G'(0) is nonzero.
    match Path(source.relative).name, rule.rhs:
        case (
            "8.1 Error functions.m" | "8.2 Fresnel integral functions.m"
            | "8.4 Trig integral functions.m" | "8.5 Hyperbolic integral functions.m",
            ("call", "Times", (
                ("call", "Divide", (("integer", 1), ("name", "n"))),
                ("call", "Subst", (("call", "F", _), ("name", "x"), ("call", "Log", _))),
            )),
        ):
            return "missing Int inside logarithmic substitution: yields G'(L)/x instead of G(L)/x"

    # The affine substitution requires e*g=d*h. With d=e=f=g=1,h=2 and m=1,
    # the proposed primitive differentiates to (1+x)*F[...], not (1+2*x)*F[...].
    if Path(source.relative).name == "8.1 Error functions.m":
        match rule.guard:
            case ("call", "And", (("call", "And", (_, ("call", "EqQ", (
                ("call", "Subtract", (
                    ("call", "Times", (("name", "e"), ("name", "f"))),
                    ("call", "Times", (("name", "d"), ("name", "g"))),
                )), ("integer", 0),
            )))), ("call", "MemberQ", _))):
                return "affine substitution requires e*g=d*h; authored guard checks e*f=d*g"
    return None


def _host_use(rules: list[LoweredRule], category: str) -> Counter[str]:
    return Counter(name for rule in rules for name in getattr(rule.host, category))


if __name__ == "__main__":
    main()
