"""Expose typed PyO3 re-exports at their public Griffe paths."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from dataclasses import fields
from typing import Any

import griffe

_PRIVATE_PREFIX = "symrs._"


class PyO3DocstringExtension(griffe.Extension):
    """Resolve public exports, using live docstrings only where source docs are absent."""

    def on_class_members(self, *, cls: griffe.Class, **kwargs: Any) -> None:
        # Native namespace modules expose nested classes not listed in __all__.
        if cls.path.startswith("symrs."):
            _document_constructor(cls)

    def on_package(self, *, pkg: griffe.Module, **kwargs: Any) -> None:
        if pkg.name != "symrs":
            return

        exports: dict[str, griffe.Object] = {}
        public_paths = {"symrs._symrs._Assumptions": "symrs.core.Assumptions"}
        for module in pkg.modules.values():
            if module.name.startswith("_"):
                continue
            live = importlib.import_module(module.path)
            for name in live.__all__:
                obj = getattr(live, name)
                if inspect.isclass(obj) or inspect.isroutine(obj):
                    target = _document_export(module, name, obj)
                    exports[target.path] = target
                    if name == target.name:
                        public_paths.setdefault(target.path, f"{module.path}.{name}")

        for target in exports.values():
            _publicize_types(target, public_paths)

    # Griffe 1 uses this name on the Python 3.9 documentation toolchain.
    on_package_loaded = on_package


def _document_export(
    module: griffe.Module, name: str, live: Callable[..., Any]
) -> griffe.Object:
    member = module.members[name]
    try:
        target = member.final_target if member.is_alias else member
    except griffe.AliasResolutionError:
        # A compiled function can be exported before its typed stub exists.
        if not inspect.isroutine(live):
            raise
        target = _inspect_function(name, live)
        module.set_member(name, target)
    if isinstance(target, griffe.Attribute):
        target = _promote_assignment(module, name, target, live)

    _enrich_docstring(target, live)
    if isinstance(target, griffe.Class):
        for name, child in target.members.items():
            if name in vars(live):
                _enrich_docstring(child, getattr(live, name))
    return target


def _promote_assignment(
    module: griffe.Module, name: str, attribute: griffe.Attribute, live: Callable[..., Any]
) -> griffe.Class | griffe.Function:
    """Turn an exported assignment into a class/function at the same public path."""
    target = _assigned_target(attribute)
    if target is None:
        if not inspect.isroutine(live):
            raise TypeError(f"No typed definition for {module.path}.{name}")
        target = _inspect_function(name, live)
        rendered = target
    elif _has_namespace_receiver(target):
        # Protocol stubs model the native module as an object, not a namespace.
        target = _strip_namespace_receiver(name, target)
        rendered = target
    else:
        rendered = griffe.Alias(name, target)

    if not target.docstring and attribute.docstring:
        target.docstring = attribute.docstring
    rendered.parent = module
    module.set_member(name, rendered)
    return target


def _assigned_target(attribute: griffe.Attribute) -> griffe.Class | griffe.Function | None:
    modules = attribute.modules_collection
    seen: set[str] = set()
    while attribute.path not in seen:
        seen.add(attribute.path)
        value = attribute.value
        if not isinstance(value, (griffe.ExprName, griffe.ExprAttribute)):
            return None  # Factory calls have no statically declared function object.

        path = value.canonical_path
        parent, _, name = path.rpartition(".")
        namespace = _find_member(modules, parent)
        if isinstance(namespace, griffe.Attribute) and namespace.annotation:
            # Native namespaces such as hep and _commutative are typed as stub classes.
            path = f"{namespace.annotation.canonical_path}.{name}"
        target = _find_member(modules, path)
        if isinstance(target, (griffe.Class, griffe.Function)):
            return target
        overloads = _find_overloads(modules, path)
        if overloads:
            return _combine_overloads(name, overloads)
        if not isinstance(target, griffe.Attribute):
            raise TypeError(f"{attribute.path} does not resolve to a typed class or function: {path}")
        attribute = target
    raise TypeError(f"Cyclic exported assignment at {attribute.path}")


def _find_member(modules: griffe.ModulesCollection, path: str) -> griffe.Object | None:
    try:
        member = modules.get_member(path)
    except KeyError:
        parent_path, sep, name = path.rpartition(".")
        if not sep:
            return None
        owner = _find_member(modules, parent_path)
        if not isinstance(owner, griffe.Class):
            return None
        member = owner.all_members.get(name)
        if member is None:
            return None
    return member.final_target if member.is_alias else member


def _find_overloads(modules: griffe.ModulesCollection, path: str) -> list[griffe.Function]:
    parent_path, sep, name = path.rpartition(".")
    if not sep:
        return []
    owner = _find_member(modules, parent_path)
    if isinstance(owner, griffe.Module):
        return list(owner.overloads.get(name, ()))
    if isinstance(owner, griffe.Class):
        for cls in (owner, *owner.mro()):
            overloads = cls.overloads.get(name)
            if overloads:
                return list(overloads)
    return []

def _combine_overloads(name: str, overloads: list[griffe.Function]) -> griffe.Function:
    first = overloads[0]
    docstring = next((ov.docstring for ov in overloads if ov.docstring), None)
    combined = griffe.Function(
        name,
        parameters=first.parameters,
        returns=first.returns,
        docstring=docstring,
        parent=first.parent,
    )
    combined.overloads = overloads
    return combined


def _strip_namespace_receiver(name: str, target: griffe.Function) -> griffe.Function:
    def _drop_self(fn: griffe.Function) -> griffe.Function:
        params = list(fn.parameters)
        if params and params[0].name == "self":
            params = params[1:]
        return griffe.Function(
            name,
            parameters=griffe.Parameters(*params),
            returns=fn.returns,
            docstring=fn.docstring,
        )

    stripped = _drop_self(target)
    if target.overloads:
        stripped.overloads = [_drop_self(ov) for ov in target.overloads]
    return stripped


def _has_namespace_receiver(target: griffe.Class | griffe.Function) -> bool:
    return (
        isinstance(target, griffe.Function)
        and target.parent.is_class
        and target.parent.name.endswith("Module")
        and "self" in target.parameters
    )


def _inspect_function(name: str, live: Callable[..., Any]) -> griffe.Function:
    """Recover a signature for callables created by a Python factory."""
    signature = inspect.signature(live)
    parameters = griffe.Parameters(*(
        griffe.Parameter(
            p.name,
            kind=griffe.ParameterKind[p.kind.name.lower()],
            annotation=_annotation_text(p.annotation),
            default=None if p.default is inspect.Parameter.empty else repr(p.default),
        )
        for p in signature.parameters.values()
    ))
    return griffe.Function(name, parameters=parameters, returns=_annotation_text(signature.return_annotation))


def _annotation_text(annotation: Any) -> str | None:
    if annotation is inspect.Parameter.empty:
        return None
    return annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)


def _enrich_docstring(member: griffe.Object | griffe.Alias, live: object) -> None:
    if not member.docstring and (doc := getattr(live, "__doc__", None)):
        member.docstring = griffe.Docstring(doc, parent=member, parser="numpy")


def _document_constructor(cls: griffe.Class) -> None:
    """Use a declared __new__ signature when it defines the public constructor."""
    new = cls.members.get("__new__")
    if (
        "__init__" not in cls.members
        and isinstance(new, griffe.Function)
        and "_unconstructible" not in new.parameters
    ):
        # Griffe obtains class parameters from __init__, including when
        # checking Parameters sections on the class docstring.
        cls.set_member(
            "__init__",
            griffe.Function("__init__", parameters=new.parameters, docstring=new.docstring),
        )


def _publicize_types(obj: griffe.Object, public_paths: dict[str, str]) -> None:
    """Point type links at the public API instead of native stub modules."""
    if isinstance(obj, griffe.Class):
        for member in obj.members.values():
            if not member.is_alias:
                _publicize_types(member, public_paths)
    elif isinstance(obj, griffe.Function):
        obj.returns = _public_annotation(obj.returns, public_paths)
        for parameter in obj.parameters:
            parameter.annotation = _public_annotation(parameter.annotation, public_paths)
            parameter.default = _public_annotation(parameter.default, public_paths)
        for overload in obj.overloads or ():
            _publicize_types(overload, public_paths)
    elif isinstance(obj, griffe.Attribute):
        obj.annotation = _public_annotation(obj.annotation, public_paths)
        obj.value = _public_annotation(obj.value, public_paths)
    if obj.docstring and not isinstance(obj.docstring, _PublicDocstring):
        obj.docstring = _PublicDocstring(obj.docstring, public_paths)


class _PublicDocstring(griffe.Docstring):
    """Keep source prose and apply the same link policy to parsed docstring types."""

    def __init__(self, source: griffe.Docstring, public_paths: dict[str, str]) -> None:
        super().__init__(
            source.value, lineno=source.lineno, endlineno=source.endlineno,
            parent=source.parent, parser=source.parser, parser_options=source.parser_options,
        )
        self._public_paths = public_paths

    def parse(self, *args: Any, **kwargs: Any) -> list[griffe.DocstringSection]:
        sections = super().parse(*args, **kwargs)
        for section in sections:
            if isinstance(section.value, list):
                for item in section.value:
                    if isinstance(item, griffe.DocstringElement):
                        item.annotation = _public_annotation(item.annotation, self._public_paths)
        return sections


def _public_annotation(
    value: str | griffe.Expr | None, public_paths: dict[str, str]
) -> str | griffe.Expr | None:
    if isinstance(value, (griffe.ExprName, griffe.ExprAttribute)):
        path = value.canonical_path
        if path.startswith(_PRIVATE_PREFIX):
            if path in public_paths:
                module, _, name = public_paths[path].rpartition(".")
                return griffe.ExprName(name, parent=module)
            return griffe.ExprName(value.canonical_name)
    elif isinstance(value, griffe.Expr):
        # Composite annotations are Griffe expression dataclasses: keep the
        # exact type syntax and only rewrite references to native symbols.
        for field in fields(value):
            part = getattr(value, field.name)
            if isinstance(part, griffe.Expr):
                setattr(value, field.name, _public_annotation(part, public_paths))
            elif isinstance(part, list):
                setattr(value, field.name, [_public_annotation(child, public_paths) for child in part])
    return value
