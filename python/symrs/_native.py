"""Load and run self-describing native evaluation kernels.

A kernel is a C99 shared library emitted by `Evaluator.compile()`. Its
exported metadata supplies the input, output, and source-domain guard contract
to a fresh process. Kernels with guards are evaluated through the checked ABI,
so `evaluate()` raises `ValueError` at the first rejected input point.
`CompiledRealEvaluator` and `CompiledComplexEvaluator` are aliases of
`NativeEvaluator`; the library determines the numeric mode.
"""

from __future__ import annotations

import ctypes
import html
import os
from collections.abc import Callable, Sequence
from functools import cache
from typing import Any, Protocol

from . import _symrs

__all__ = ["CompiledComplexEvaluator", "CompiledRealEvaluator", "NativeEvaluator"]

_DOUBLE_POINTER = ctypes.POINTER(ctypes.c_double)
_PARALLEL_MIN_POINTS = 4096


class _ArrayLike(Protocol):
    def __array__(self, *args: Any, **kwargs: Any) -> Any: ...


_PointsInput = Sequence[Sequence[complex]] | Sequence[complex] | _ArrayLike


@cache
def _numpy():
    try:
        import numpy
    except ImportError:  # NumPy is optional.
        return None
    return numpy


class NativeEvaluator:
    """Evaluate points with a compiled C99 kernel loaded from a shared library.

    Parameters
    ----------
    so_path : str or os.PathLike
        Path to the generated shared library.
    fn_name : str
        Kernel name supplied when compiling the library.

    Examples
    --------
    Compile a temporary kernel with a C99 compiler, then evaluate one point:

    >>> from symrs import E, S
    >>> compiled = E("x^2 + 1").evaluator([S("x")]).native_compile()
    >>> compiled.input_count, compiled.output_count, compiled.is_complex
    (1, 1, False)
    >>> print(compiled([2.0])[0][0])
    5.0
    """

    def __init__(self, so_path: os.PathLike[str] | str, fn_name: str) -> None:
        """Load a kernel and read its exported metadata."""
        self._path = os.path.abspath(so_path)
        self._function = str(fn_name)
        library = ctypes.CDLL(self._path)
        input_count = getattr(library, f"{self._function}_input_count")
        input_count.restype = ctypes.c_size_t
        input_count.argtypes = []
        output_count = getattr(library, f"{self._function}_output_count")
        output_count.restype = ctypes.c_size_t
        output_count.argtypes = []
        self._input_count = int(input_count())
        self._output_count = int(output_count())
        mode = getattr(library, f"{self._function}_complex_mode", None)
        self._complex = False
        if mode is not None:
            mode.restype = ctypes.c_int
            mode.argtypes = []
            self._complex = bool(mode())
        evaluate = getattr(library, f"{self._function}_eval")
        evaluate.restype = None
        evaluate.argtypes = [_DOUBLE_POINTER, _DOUBLE_POINTER, ctypes.c_size_t]
        self._library = library
        self._evaluate = evaluate
        self._parallel_evaluate: Callable[[int, Callable[[int, int], None]], None] | None = None
        # Older and external libraries remain serial unless they opt in to chunking.
        parallel_safe = getattr(library, f"{self._function}_parallel_safe", None)
        if parallel_safe is not None:
            parallel_safe.restype = ctypes.c_int
            parallel_safe.argtypes = []
            if parallel_safe() == 1:
                self._parallel_evaluate = getattr(_symrs, "_native_eval_parallel", None)
        self._guard_count = 0
        self._evaluate_checked: Callable[..., int] | None = None
        self._guard_message: Callable[[int], bytes] | None = None
        guard_count = getattr(library, f"{self._function}_guard_count", None)
        if guard_count is not None:
            guard_count.restype = ctypes.c_size_t
            guard_count.argtypes = []
            count = int(guard_count())
            if count:
                checked = getattr(library, f"{self._function}_eval_checked", None)
                if checked is None:
                    raise ValueError(
                        f"native kernel {self._function!r} declares {count} domain guard(s) "
                        "but has no checked evaluation ABI"
                    )
                checked.restype = ctypes.c_int
                checked.argtypes = [
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_size_t),
                ]
                message = getattr(library, f"{self._function}_guard_message", None)
                if message is not None:
                    message.restype = ctypes.c_char_p
                    message.argtypes = [ctypes.c_size_t]
                self._guard_count = count
                self._evaluate_checked = checked
                self._guard_message = message

    @classmethod
    def load(cls, so_path: os.PathLike[str] | str, fn_name: str) -> NativeEvaluator:
        """Load an existing kernel using metadata embedded in its library.

        Parameters
        ----------
        so_path : str or os.PathLike
            Path to the compiled shared library.
        fn_name : str
            Name supplied when compiling the kernel.

        Returns
        -------
        NativeEvaluator
            Evaluator ready to run the loaded kernel.

        Examples
        --------
        Reload a kernel while its temporary library is still available:

        >>> from symrs import E, S
        >>> from symrs.numerics import NativeEvaluator
        >>> compiled = E("2*x").evaluator([S("x")]).native_compile()
        >>> reloaded = NativeEvaluator.load(compiled.path, compiled.function_name)
        >>> print(reloaded([[3.0]])[0][0])
        6.0
        """
        return cls(so_path, fn_name)

    @property
    def function_name(self) -> str:
        """Return the exported kernel name."""
        return self._function

    @property
    def path(self) -> str:
        """Return the absolute path to the shared library."""
        return self._path

    @property
    def input_count(self) -> int:
        """Return the number of input values per point."""
        return self._input_count

    @property
    def output_count(self) -> int:
        """Return the number of output values per point."""
        return self._output_count

    @property
    def is_complex(self) -> bool:
        """Return whether the kernel uses complex inputs and outputs."""
        return self._complex

    def evaluate(self, points: _PointsInput) -> Any:
        """Evaluate the kernel at each input point.

        Parameters
        ----------
        points : array-like
            Input values with shape ``(n_points, input_count)``. A nonempty
            flat sequence is treated as one point. Real kernels require real values.

        Returns
        -------
        numpy.ndarray or list of list
            One row per point and one column per output. With NumPy installed,
            the array has dtype ``float64`` for real kernels or ``complex128``
            for complex kernels; otherwise, the result is a nested list.

        Raises
        ------
        ValueError
            If a checked kernel rejects a point because a source domain
            condition is false, or if the point shape is invalid.

        Examples
        --------
        >>> from symrs import E, S
        >>> compiled = E("x^2 + 1").evaluator([S("x")]).native_compile()
        >>> [float(row[0]) for row in compiled.evaluate([[2.0], [3.0]])]
        [5.0, 10.0]
        """
        numpy = _numpy()
        if numpy is not None:
            return self._evaluate_numpy(numpy, points)
        return self._evaluate_ctypes(points)

    def __call__(self, points: _PointsInput) -> Any:
        """Evaluate points with the same input and output shapes as `evaluate()`."""
        return self.evaluate(points)

    def __repr__(self) -> str:
        """Show the kernel name, dimensions, and numeric mode."""
        return (
            f"NativeEvaluator({self._function!r}, inputs={self._input_count}, "
            f"outputs={self._output_count}, complex={self._complex})"
        )

    def _repr_html_(self) -> str:
        """Render a compact Jupyter HTML summary card for this C99 kernel."""
        mode = "complex128" if self._complex else "float64"
        parallel = "Rayon parallel" if self._parallel_evaluate is not None else "serial"
        fn = html.escape(self._function)
        lib = html.escape(os.path.basename(self._path))
        return (
            '<div style="border:1px solid #cbd5e1;border-radius:8px;padding:8px 12px;'
            'display:inline-block;font-family:system-ui,sans-serif;font-size:13px;">'
            f"<strong>NativeEvaluator</strong> <code>{fn}</code> "
            f'<span style="background:#eef2ff;color:#4338ca;padding:1px 6px;border-radius:4px;font-size:11px;">{mode}</span> '
            f'<span style="background:#f0fdfa;color:#0d9488;padding:1px 6px;border-radius:4px;font-size:11px;">{parallel}</span>'
            f'<div style="color:#475569;margin-top:4px;">inputs: {self._input_count} · outputs: {self._output_count} · library: <code>{lib}</code></div>'
            "</div>"
        )

    def _evaluate_numpy(self, numpy: Any, points: _PointsInput) -> Any:
        inputs = numpy.asarray(points)
        if inputs.ndim == 1:
            inputs = inputs.reshape(1, -1) if inputs.size else inputs.reshape(0, self._input_count)
        if inputs.ndim != 2 or inputs.shape[1] != self._input_count:
            raise ValueError(f"expected points of shape (N, {self._input_count})")
        if not self._complex and numpy.iscomplexobj(inputs):
            raise TypeError("real evaluator does not accept complex points")
        dtype = numpy.complex128 if self._complex else numpy.float64
        packed = numpy.ascontiguousarray(inputs, dtype=dtype)
        n_points = len(packed)
        parallel = self._parallel_evaluate if n_points >= _PARALLEL_MIN_POINTS else None
        # Rayon callbacks read from aligned storage not exposed to the caller.
        if not packed.flags.aligned or (
            parallel is not None and (packed is inputs or not packed.flags.owndata)
        ):
            packed = packed.copy()
        outputs = numpy.empty((n_points, self._output_count), dtype=dtype)
        checked = self._evaluate_checked
        if checked is None:
            if parallel is None:
                self._evaluate(
                    packed.ctypes.data_as(_DOUBLE_POINTER),
                    outputs.ctypes.data_as(_DOUBLE_POINTER),
                    n_points,
                )
            else:

                def run_chunk(start: int, count: int) -> None:
                    end = start + count
                    self._evaluate(
                        packed[start:end].ctypes.data_as(_DOUBLE_POINTER),
                        outputs[start:end].ctypes.data_as(_DOUBLE_POINTER),
                        count,
                    )

                parallel(n_points, run_chunk)
        elif parallel is None:
            invalid = ctypes.c_size_t(0)
            status = checked(
                packed.ctypes.data_as(_DOUBLE_POINTER),
                outputs.ctypes.data_as(_DOUBLE_POINTER),
                n_points,
                ctypes.byref(invalid),
            )
            if status:
                raise self._guard_failure(int(invalid.value), int(status))
        else:
            failures: list[tuple[int, int]] = []

            def run_checked_chunk(start: int, count: int) -> None:
                end = start + count
                invalid = ctypes.c_size_t(0)
                status = checked(
                    packed[start:end].ctypes.data_as(_DOUBLE_POINTER),
                    outputs[start:end].ctypes.data_as(_DOUBLE_POINTER),
                    count,
                    ctypes.byref(invalid),
                )
                if status:
                    failures.append((start + int(invalid.value), int(status)))

            parallel(n_points, run_checked_chunk)
            self._check_guard_errors(failures)
        return outputs

    def _evaluate_ctypes(self, points: _PointsInput) -> list[list[Any]]:
        rows = self._rows(points)
        width = 2 if self._complex else 1
        flat: list[float] = []
        for row in rows:
            if len(row) != self._input_count:
                raise ValueError(f"expected {self._input_count} values per point, got {len(row)}")
            if self._complex:
                for value in row:
                    number = complex(value)
                    flat.append(number.real)
                    flat.append(number.imag)
            else:
                flat.extend(float(value) for value in row)
        inputs = (ctypes.c_double * max(len(flat), 1))(*flat)
        outputs = (ctypes.c_double * max(len(rows) * self._output_count * width, 1))()
        n_points = len(rows)
        parallel = self._parallel_evaluate if n_points >= _PARALLEL_MIN_POINTS else None
        checked = self._evaluate_checked
        if checked is None:
            if parallel is None:
                self._evaluate(inputs, outputs, n_points)
            else:
                input_step = self._input_count * width * ctypes.sizeof(ctypes.c_double)
                output_step = self._output_count * width * ctypes.sizeof(ctypes.c_double)

                def run_chunk(start: int, count: int) -> None:
                    self._evaluate(
                        ctypes.cast(ctypes.byref(inputs, start * input_step), _DOUBLE_POINTER),
                        ctypes.cast(ctypes.byref(outputs, start * output_step), _DOUBLE_POINTER),
                        count,
                    )

                parallel(n_points, run_chunk)
        elif parallel is None:
            invalid = ctypes.c_size_t(0)
            status = checked(inputs, outputs, n_points, ctypes.byref(invalid))
            if status:
                raise self._guard_failure(int(invalid.value), int(status))
        else:
            input_step = self._input_count * width * ctypes.sizeof(ctypes.c_double)
            output_step = self._output_count * width * ctypes.sizeof(ctypes.c_double)
            failures: list[tuple[int, int]] = []

            def run_checked_chunk(start: int, count: int) -> None:
                invalid = ctypes.c_size_t(0)
                status = checked(
                    ctypes.cast(ctypes.byref(inputs, start * input_step), _DOUBLE_POINTER),
                    ctypes.cast(ctypes.byref(outputs, start * output_step), _DOUBLE_POINTER),
                    count,
                    ctypes.byref(invalid),
                )
                if status:
                    failures.append((start + int(invalid.value), int(status)))

            parallel(n_points, run_checked_chunk)
            self._check_guard_errors(failures)
        values = list(outputs)
        if self._complex:
            results = [
                complex(values[2 * index], values[2 * index + 1])
                for index in range(len(rows) * self._output_count)
            ]
        else:
            results = values
        nested = [
            results[index * self._output_count : (index + 1) * self._output_count]
            for index in range(len(rows))
        ]
        return nested

    def _guard_failure(self, point: int, guard: int) -> ValueError:
        message = f"guard {guard}"
        if self._guard_message is not None:
            raw = self._guard_message(guard - 1)
            if raw:
                message = raw.decode("utf-8", "replace")
        return ValueError(f"source domain condition is false: {message} at point {point}")

    def _check_guard_errors(self, failures: list[tuple[int, int]]) -> None:
        if failures:
            point, guard = min(failures)
            raise self._guard_failure(point, guard)

    @staticmethod
    def _rows(points: _PointsInput) -> list[list[Any]]:
        raw: Any = points
        tolist = getattr(raw, "tolist", None)
        if callable(tolist):
            raw = tolist()
        rows = list(raw)
        if not rows:
            return []
        if not isinstance(rows[0], (list, tuple)):
            return [rows]
        return [list(row) for row in rows]


CompiledRealEvaluator = NativeEvaluator
CompiledComplexEvaluator = NativeEvaluator
