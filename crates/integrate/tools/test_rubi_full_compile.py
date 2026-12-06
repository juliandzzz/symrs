"""Test full-corpus lowering, load policy, and deterministic emission on small fixtures."""

from pathlib import Path

import pytest
from rubi_full_compile import compile_corpus, print_audit, select_rules
from rubi_ir_emit import Exponent, Shape, decide, emit
from rubi_ir_lower import (
    Default,
    DefaultKind,
    LoweringError,
    Op,
    OpCode,
    Pat,
    PatKind,
    lower,
)
from rubi_ir_source import SourceError, discover
from rubi_syntax import parse_rules


def test_patterns_preserve_binder_aliases_and_inert_heads(tmp_path):
    rule = _lower(tmp_path, "Int[(a_. + b_.*sin[x_])^n_., x_Symbol] := Sin[x] + b")

    assert rule.pattern.kind == PatKind.POW
    base, exponent = rule.pattern.args
    assert base.kind == PatKind.ADD
    offset, product = base.args[0]
    assert offset == Pat(PatKind.OPT_VAR, (0, Default(DefaultKind.ADD)))
    assert exponent == Pat(PatKind.OPT_VAR, (2, Default(DefaultKind.POW)))
    assert product.args[0][1] == Pat(
        PatKind.CALL, ("rubi::sin", (Pat(PatKind.INTEGRATION_VAR),))
    )
    assert rule.rhs[:2] == (Op(OpCode.VAR), Op(OpCode.CALL, ("sin", 1)))


def test_guard_and_local_condition_have_distinct_lazy_programs(tmp_path):
    rule = _lower(
        tmp_path,
        "Int[u_, x_Symbol] := With[{a = Rt[u, 2]}, "
        "Int[a, x] /; NeQ[a,0]] /; FreeQ[u,x] && GtQ[u,0]",
    )

    assert rule.guard[0].code == OpCode.AND
    assert rule.rhs[0].code == OpCode.EVAL
    (scope,) = rule.rhs[0].args
    assert scope[2:4] == (Op(OpCode.BUILTIN, ("Rt", 2)), Op(OpCode.BIND, (1,)))
    assert scope[-1] == Op(
        OpCode.IF,
        (
            (Op(OpCode.SLOT, (1,)), Op(OpCode.VAR), Op(OpCode.RECURSE)),
            (Op(OpCode.REJECT),),
        ),
    )
    assert rule.host.builtins == {"Rt"}
    assert rule.host.predicates == {"FreeQ", "GtQ", "NeQ"}


def test_uninitialized_module_symbols_get_lexical_slots(tmp_path):
    rule = _lower(tmp_path, "Int[u_, x_Symbol] := Module[{a}, a = u^2; a*x]")
    assert rule.rhs[0].code == OpCode.EVAL
    (scope,) = rule.rhs[0].args
    assert scope[0] == Op(OpCode.FRESH, (1,))
    assert scope[4:7] == (
        Op(OpCode.BIND, (1,)),
        Op(OpCode.SLOT, (1,)),
        Op(OpCode.DROP),
    )
    returned = _lower(tmp_path, "Int[u_, x_Symbol] := Module[{a}, a*x]")
    assert returned.rhs[0].args[0][:2] == (Op(OpCode.FRESH, (1,)), Op(OpCode.SLOT, (1,)))


def test_uncaptured_dynamic_and_held_heads_do_not_become_passive_calls(tmp_path):
    dynamic = _lower(tmp_path, "Int[F_[x_], x_Symbol] := F[x]")
    assert dynamic.pattern == Pat(
        PatKind.CALL_SLOT, (0, (Pat(PatKind.INTEGRATION_VAR),))
    )
    assert dynamic.rhs == (
        Op(OpCode.SLOT, (0,)),
        Op(OpCode.VAR),
        Op(OpCode.CALL_VALUE, (1,)),
    )

    with pytest.raises(LoweringError, match="unsupported expression form Sum"):
        _lower(tmp_path, "Int[u_, x_Symbol] := Sum[u^i,{i,1,3,2}]")
    with pytest.raises(LoweringError, match="unsupported expression form UnknownQ"):
        _lower(tmp_path, "Int[u_, x_Symbol] := u /; UnknownQ[u]")


def test_matchq_uses_outer_literals_and_private_captures(tmp_path):
    rule = _lower(
        tmp_path, "Int[Sin[u_],x_Symbol] := u /; MatchQ[u,u_. + n*x /; FreeQ[u,x]]",
    )
    subject, matcher = rule.guard
    assert subject == Op(OpCode.SLOT, (0,))
    assert rule.rhs == (Op(OpCode.SLOT, (0,)),)
    (pattern,) = matcher.args
    assert matcher.code == OpCode.MATCH
    assert pattern.kind == PatKind.CONDITION
    addition, condition = pattern.args
    assert addition.args[0][0] == Pat(PatKind.OPT_VAR, (1, Default(DefaultKind.ADD)))
    assert Pat(PatKind.VALUE, ((Op(OpCode.VAR),),)) in addition.args[0][1].args[0]
    assert condition[0] == Op(OpCode.SLOT, (1,))


def test_integer_sum_and_block_declare_lexical_symbols(tmp_path):
    rule = _lower(
        tmp_path, "Int[u_, x_Symbol] := Block[{$UseGamma=False}, If[$UseGamma,0,Sum[u,{u,1,u/2}]]]",
    )
    (scope,) = rule.rhs[0].args
    assert scope[:3] == (Op(OpCode.SYM, ("False",)), Op(OpCode.BIND, (1,)), Op(OpCode.SLOT, (1,)))
    (_, (iteration,)) = scope[3].args
    assert iteration.code == OpCode.FINITE_SUM
    slot, lower, upper, body = iteration.args
    assert lower == (Op(OpCode.INT, (1,)),)
    assert Op(OpCode.SLOT, (0,)) in upper
    assert upper[-1] == Op(OpCode.BUILTIN, ("Floor", 1))
    assert slot == 2 and body == (Op(OpCode.SLOT, (2,)),)


def test_curried_derivative_and_prime_patterns_agree(tmp_path):
    first = _lower(tmp_path, "Int[Derivative[1][f_][x_], x_Symbol] := Derivative[0][f][x]")
    second = _lower(tmp_path, "Int[f_'[x_], x_Symbol] := f[x]")
    assert first.pattern == second.pattern == Pat(PatKind.CALL, ("Derivative", (
        Pat(PatKind.INT, (1,)), Pat(PatKind.VAR, (0,)), Pat(PatKind.INTEGRATION_VAR),
    )))
    assert first.rhs[-1] == Op(OpCode.CALL, ("Derivative", 3))


def test_exact_decimal_and_optional_integration_variable(tmp_path):
    rule = _lower(tmp_path, "Int[x_.*(a_ + b_.*x_^2)^(-0.5),x_Symbol]:=x")
    numerator, power = rule.pattern.args[0]
    assert numerator == Pat(PatKind.OPTIONAL, (Pat(PatKind.INTEGRATION_VAR), Default(DefaultKind.MUL)))
    assert power.args[1] == Pat(PatKind.RAT, (-1, 2))


def test_dispatch_does_not_prune_optional_alternative_or_pow_aliases():
    variable = Pat(PatKind.INTEGRATION_VAR)
    optional = Pat(PatKind.OPT_VAR, (0, Default(DefaultKind.ADD)))
    alternative = Pat(PatKind.ALTERNATIVES, ((optional, Pat(PatKind.INT, (2,))),))
    sin = Pat(PatKind.CALL, ("sin", (variable,)))
    exp = Pat(PatKind.CALL, ("exp", (sin,)))
    add = Pat(PatKind.ADD, ((alternative, sin),))
    table = decide(
        [variable, exp, add, Pat(PatKind.POW, (sin, Pat(PatKind.RAT, (1, 2))))]
    )

    assert table.heads == ("exp", "sin")
    assert [(key.shape, key.exponent, key.heads) for key in table.keys] == [
        (Shape.ATOM, Exponent.ANY, 0),
        (Shape.POW, Exponent.ANY, 1),
        (Shape.ANY, Exponent.ANY, 2),
        (Shape.POW, Exponent.HALF, 2),
    ]
    assert len(table.buckets) == 9 * 65
    half_sin_start, half_sin_length = table.buckets[6 * 65 + 2]
    assert table.postings[half_sin_start : half_sin_start + half_sin_length] == (2, 3)


def test_reserved_call_aliases_do_not_require_pruned_head_bits():
    optional = Pat(PatKind.OPT_VAR, (0, Default(DefaultKind.ADD)))
    variable = Pat(PatKind.INTEGRATION_VAR)
    literal = Pat(PatKind.INT, (2,))
    expressions = [
        Pat(PatKind.CALL, (head, (variable, literal, optional)))
        for head in ("exp", "Power", "real_power")
    ]
    table = decide(expressions)
    assert table.heads == ("exp",)
    assert all(key.shape == Shape.ANY for key in table.keys)
    assert [key.heads for key in table.keys] == [1, 0, 0]


def test_loader_branches_and_fallback_order(tmp_path):
    root = _checkout(tmp_path)
    reports = compile_corpus(root)

    assert [r.source.section for r in reports] == [
        "1.2",
        "1.1",
        "1.3",
        "9.3",
        "1.0",
        "9.4",
    ]
    assert [r.source.section for r in select_rules(reports, True)] == [
        "1.2",
        "1.1",
        "9.3",
    ]
    assert [r.source.section for r in select_rules(reports, False)] == [
        "1.2",
        "1.3",
        "9.3",
    ]
    augmented = select_rules(reports, True, include_unloaded=True)
    assert [r.source.section for r in augmented] == ["1.2", "1.1", "1.0", "9.3"]
    assert augmented[-1].rule.terminal


def test_failed_loader_does_not_invent_a_sorted_active_order(tmp_path):
    root = _checkout(tmp_path)
    loader = root / "Rubi/Rubi.m"
    loader.write_text(
        loader.read_text().replace("$LoadElementaryFunctionRules", "$NewFlag")
    )

    with pytest.raises(SourceError, match="expected.*LoadElementaryFunctionRules"):
        discover(root)


def test_emit_is_deterministic_and_audit_reports_unsupported_rules(tmp_path, capsys):
    root = _checkout(tmp_path)
    source_path = root / "Rubi/IntegrationRules/1 Algebraic/1.1 First.m"
    with source_path.open("a", encoding="utf-8") as source:
        print("Int[u_, x_Symbol] := Root[u, x, 3]", file=source)
    reports = compile_corpus(root)
    print_audit(reports, True)
    audit = capsys.readouterr().out
    assert "1.1 First.m:2: lower: unsupported expression form Root" in audit
    assert (
        "Active loader: 3 files; 4 parsed; 3 lowered; 0 parse failures; 1 lowering failures."
        in audit
    )
    assert "3 top-level definitions + 1 non-display fallbacks." in audit

    left, right = tmp_path / "left", tmp_path / "right"
    selected = select_rules(reports, True)
    active = [report for report in reports if report.source.active(True)]
    emit(left, selected, active)
    emit(right, selected, active)
    files = {
        path.relative_to(left): path.read_bytes()
        for path in left.rglob("*")
        if path.is_file()
    }
    assert files == {
        path.relative_to(right): path.read_bytes()
        for path in right.rglob("*")
        if path.is_file()
    }
    emit(left, selected, active, check=True)
    rust = b"".join(data for path, data in files.items() if path.suffix == ".rs")
    assert str(tmp_path).encode() not in rust
    assert b"decode_decision_tree(RUBI_TABLES_BIN)" in rust
    assert b'include_bytes!("rubi_tables.bin")' in rust
    blob = files[Path("rubi_tables.bin")]
    assert blob.startswith(b"RUBITBL\x01")
    assert b"ShowStep" not in blob
    assert b"1\t2\t0\t1\t0\t1 Algebraic/1.1 First.m" in files[Path("sources.tsv")]

    bad_path = left / "mod.rs"
    bad_path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="missing or changed generated files: mod.rs"):
        emit(left, selected, active, check=True)
    assert bad_path.read_bytes() == b"corrupt"
    emit(left, selected, active)
    assert bad_path.read_bytes() == files[Path("mod.rs")]

    extra = left / "notes.txt"
    extra.write_text("user data", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected files.*notes.txt"):
        emit(left, selected, active, check=True)
    with pytest.raises(ValueError, match="unexpected files.*notes.txt"):
        emit(left, selected, active)
    assert extra.read_text(encoding="utf-8") == "user data"


def test_emit_records_sources_with_no_supported_rules(tmp_path):
    root = _checkout(tmp_path)
    path = root / "Rubi/IntegrationRules/1 Algebraic/1.1 First.m"
    path.write_text(
        "Int[u_, x_Symbol] := Unsupported[u]",
        encoding="utf-8",
    )
    reports = compile_corpus(root)
    rules = select_rules(reports, True)
    output = tmp_path / "generated"
    emit(output, rules, [report for report in reports if report.source.active(True)])
    assert "0\t1\t0\t1\t0\t1 Algebraic/1.1 First.m" in (output / "sources.tsv").read_text(
        encoding="utf-8"
    )


def test_proven_bad_source_is_lowered_but_not_dispatched(tmp_path, capsys):
    root = _checkout(tmp_path)
    package = root / "Rubi"
    specials = package / "IntegrationRules/8 Special functions"
    specials.mkdir()
    source = specials / "8.1 Error functions.m"
    lead = "Int[F_[d_.*(a_.+b_.*Log[c_.*x_^n_.])]/x_,x_Symbol] := 1/n*Subst["
    rest = ",x,Log[c*x^n]] /; FreeQ[{a,b,c,d,n},x] && MemberQ[{Erf,Erfc,Erfi},F]"
    source.write_text(f"{lead}F[d*(a+b*x)]{rest}\n{lead}Int[F[d*(a+b*x)],x]{rest}\n", encoding="utf-8")
    loader = package / "Rubi.m"
    script = loader.read_text(encoding="utf-8")
    loader.write_text(script.replace("LoadRules[$utilityPackage];",
        'LoadRules[$utilityPackage];\nLoadRules[FileNameJoin[{"8 Special functions", "8.1 Error functions"}]];'),
        encoding="utf-8",
    )
    reports = compile_corpus(root)
    report = next(item for item in reports if item.source.path == source)
    assert report.parsed == len(report.rules) == 2
    assert report.rules[0].quarantine is not None
    assert report.rules[1].quarantine is None
    assert [rule.line for rule in select_rules(reports, True) if rule.source.path == source] == [2]
    print_audit(reports, True)
    assert "1 quarantined upstream defects" in capsys.readouterr().out


def _lower(tmp_path: Path, text: str):
    path = tmp_path / "rule.m"
    path.write_text(text, encoding="utf-8")
    (rule,) = parse_rules(path, full=True)
    return lower(rule)


def _checkout(root: Path) -> Path:
    package = root / "Rubi"
    algebraic = package / "IntegrationRules/1 Algebraic"
    misc = package / "IntegrationRules/9 Miscellaneous"
    algebraic.mkdir(parents=True)
    misc.mkdir()
    (algebraic / "1.0 Dormant.m").write_text(
        "Int[x_^5,x_Symbol] := x^6/6", encoding="utf-8"
    )
    (algebraic / "1.1 First.m").write_text(
        "Int[x_^2,x_Symbol] := x^3/3" + chr(10), encoding="utf-8"
    )
    (algebraic / "1.2 Second.m").write_text(
        "If[TrueQ[$LoadShowSteps], Int[x_,x_Symbol] := ShowStep[10], Int[x_,x_Symbol] := 20]",
        encoding="utf-8",
    )
    (algebraic / "1.3 Alternate.m").write_text(
        "Int[x_^3,x_Symbol] := x^4/4", encoding="utf-8"
    )
    fallback = "Int[u_, x_] := CannotIntegrate[u,x]"
    (misc / "9.3 Misc.m").write_text(fallback, encoding="utf-8")
    (misc / "9.4 Obsolete.m").write_text(fallback, encoding="utf-8")
    (package / "Rubi.m").write_text(
        chr(10).join(
            [
                "LoadRules[$utilityPackage];",
                '(* outer (* LoadRules[FileNameJoin[{"1 Algebraic", "1.0 Dormant"}]]; *) *)',
                'LoadRules[FileNameJoin[{"1 Algebraic", "1.2 Second"}]];',
                "If[$LoadElementaryFunctionRules===True,",
                '  LoadRules[FileNameJoin[{"1 Algebraic", "1.1 First"}]],',
                '  LoadRules[FileNameJoin[{"1 Algebraic", "1.3 Alternate"}]]];',
                'LoadRules[FileNameJoin[{"9 Miscellaneous", "9.3 Misc"}]];',
                "$RuleCount=Length[DownValues[Int]];",
            ]
        ),
        encoding="utf-8",
    )
    return root
