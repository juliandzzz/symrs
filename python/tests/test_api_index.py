"""Zero-drift and lookup contract tests for the offline ``symrs.api`` index."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import symrs
from symrs import api

_PACKAGE_DIR = Path(symrs.__file__).resolve().parent


def test_all_public_submodules_and_exports_are_indexed() -> None:
    disk_modules = sorted(
        p.stem for p in _PACKAGE_DIR.glob("*.py") if not p.stem.startswith("_")
    )
    indexed_modules = [entry.name for entry in api.list_modules()]
    assert sorted(indexed_modules) == disk_modules

    for mod_name in disk_modules:
        live = importlib.import_module(f"symrs.{mod_name}")
        exported = getattr(live, "__all__", ())
        for symbol_name in exported:
            info = api.show(f"symrs.{mod_name}.{symbol_name}")
            assert info.name == symbol_name or any(
                alias.endswith(f".{symbol_name}") for alias in info.aliases
            )


def test_search_and_show_new_and_core_domains() -> None:
    galois_hits = api.search("galois group", limit=5)
    assert galois_hits
    assert galois_hits[0].qualname == "symrs.ant.galois_group"
    assert "_types." not in galois_hits[0].signature

    pers_hits = api.search("persistent homology", limit=5)
    assert any(hit.qualname == "symrs.topology.persistent_homology" for hit in pers_hits)

    nf = api.show("NumberField")
    assert nf.qualname == "symrs.ant.NumberField"
    assert nf.guide == "docs/math/ant.md"
    assert nf.methods

    member = api.show("NumberField.class_group")
    assert member.qualname == "symrs.ant.NumberField.class_group"
    assert member.kind in {"method", "attribute"}

    ant_classes = api.list_module("ant", kind="class")
    assert any(item.name == "EllipticCurveQ" for item in ant_classes)



def test_nested_domain_submodules_are_searchable_and_inspectable() -> None:
    eos = api.show("CubicEos")
    assert eos.qualname == "symrs.statmech.thermodynamics.CubicEos"
    assert eos.guide == "docs/physics/statmech.md"
    assert any(m.name == "critical_constants" for m in eos.methods)

    tmdd = api.show("symrs.bio.pharmacology.TmddRates")
    assert tmdd.kind == "class"
    assert tmdd.guide == "docs/bioscience/bio.md"

    ccsd = api.show("derive_ccsd")
    assert ccsd.qualname == "symrs.amo_optics.manybody.derive_ccsd"
    assert not ccsd.signatures[0].startswith("derive_ccsd(self")

    thermo_syms = api.list_module("statmech.thermodynamics")
    assert any(s.name == "CubicEos" for s in thermo_syms)
    assert any(s.name == "certify_binary_eutectic" for s in thermo_syms)

    hits = api.search("eutectic", module="statmech", limit=5)
    assert any(h.qualname == "symrs.statmech.thermodynamics.certify_binary_eutectic" for h in hits)

    sub = api.show("symrs.statmech.thermodynamics")
    assert sub.kind == "submodule"

def test_show_unknown_raises_with_suggestions() -> None:
    with pytest.raises(KeyError, match="Did you mean"):
        api.show("NumberFiel")


def test_cli_json_subcommands() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "symrs.api", "search", "smith", "normal", "form", "--json", "--limit", "5"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert isinstance(payload, list) and len(payload) >= 1
    assert all("qualname" in item and "signature" in item for item in payload)

    show_proc = subprocess.run(
        [sys.executable, "-m", "symrs.api", "show", "symrs.topology.SimplicialComplex", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    shown = json.loads(show_proc.stdout)
    assert shown["qualname"] == "symrs.topology.SimplicialComplex"
    assert shown["guide"] == "docs/math/topology.md"
