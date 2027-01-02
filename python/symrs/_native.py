"""Load and run self-describing native evaluation kernels.

A kernel is a C99 shared library emitted by `Evaluator.compile()`. Its
exported metadata supplies the input, output, and source-domain guard contract
to a fresh process. Kernels with guards are evaluated through the checked ABI,
so `evaluate()` raises `ValueError` at the first rejected input point.
The library specifies whether inputs and outputs are real or complex.
"""

from __future__ import annotations

import ctypes
import html
import os
from collections.abc import Callable, Sequence
from functools import cache
from typing import Any, Protocol, Union

from . import _symrs

__all__ = ["NativeEvaluator"]

_DOUBLE_POINTER = ctypes.POINTER(ctypes.c_double)
_PARALLEL_MIN_POINTS = 4096


class _ArrayLike(Protocol):
    def __array__(self, *args: Any, **kwargs: Any) -> Any: ...


_PointsInput = Union[Sequence[Sequence[complex]], Sequence[complex], _ArrayLike]


@cache
def _numpy():
    try:
        import numpy
    except ImportError:  # NumPy is optional.
        return None
    return numpy


def _kernel_flag(library: ctypes.CDLL, name: str) -> bool:
    flag = getattr(library, name)
    flag.restype = ctypes.c_int
    flag.argtypes = []
    value = flag()
    if value not in (0, 1):
        raise ValueError(f"native kernel {name} returned {value}, expected 0 or 1")
    return bool(value)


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
        self._complex = _kernel_flag(library, f"{self._function}_complex_mode")
        evaluate = getattr(library, f"{self._function}_eval")
        evaluate.restype = None
        evaluate.argtypes = [_DOUBLE_POINTER, _DOUBLE_POINTER, ctypes.c_size_t]
        self._library = library
        self._evaluate = evaluate
        parallel = getattr(library, f"{self._function}_eval_parallel")
        parallel.restype = ctypes.c_int
        parallel.argtypes = [
            _DOUBLE_POINTER,
            _DOUBLE_POINTER,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        ]
        parallel_safe = _kernel_flag(library, f"{self._function}_parallel_safe")
        self._parallel_evaluate = parallel if parallel_safe else None
        self._scheduler = _symrs._native_eval_parallel()
        self._parallel_min_points = _PARALLEL_MIN_POINTS
        parallel_min = getattr(library, f"{self._function}_parallel_min_points", None)
        if parallel_min is not None:
            parallel_min.restype = ctypes.c_size_t
            parallel_min.argtypes = []
            threshold = int(parallel_min())
            if threshold >= 2:
                self._parallel_min_points = threshold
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
        n_points = len(inputs)
        # Workers require a private snapshot; combine packing, dtype conversion
        # and alignment into that one copy, including for strided input views.
        if self._parallel_evaluate is not None and n_points >= self._parallel_min_points:
            packed = numpy.array(inputs, dtype=dtype, order="C", copy=True)
        else:
            packed = numpy.ascontiguousarray(inputs, dtype=dtype)
            if not packed.flags.aligned:
                packed = packed.copy()
        outputs = numpy.empty((n_points, self._output_count), dtype=dtype)
        self._run(
            packed.ctypes.data_as(_DOUBLE_POINTER),
            outputs.ctypes.data_as(_DOUBLE_POINTER),
            n_points,
        )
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
        self._run(inputs, outputs, len(rows))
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

    def _run(self, inputs: Any, outputs: Any, count: int) -> None:
        parallel = self._parallel_evaluate
        checked = self._evaluate_checked
        invalid = ctypes.c_size_t()
        if parallel is not None and count >= self._parallel_min_points:
            status = parallel(inputs, outputs, count, ctypes.byref(invalid), self._scheduler)
        elif checked is not None:
            status = checked(inputs, outputs, count, ctypes.byref(invalid))
        else:
            self._evaluate(inputs, outputs, count)
            return
        if status == -1:
            raise InterruptedError("computation cancelled")
        if status:
            raise self._guard_failure(int(invalid.value), int(status))

    def _guard_failure(self, point: int, guard: int) -> ValueError:
        message = f"guard {guard}"
        if self._guard_message is not None:
            raw = self._guard_message(guard - 1)
            if raw:
                message = raw.decode("utf-8", "replace")
        return ValueError(f"source domain condition is false: {message} at point {point}")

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
