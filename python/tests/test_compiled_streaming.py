from itertools import chain
from struct import pack

import pytest
from symrs import CompiledExpr, E, integer


@pytest.fixture(scope="module")
def compiled() -> CompiledExpr:
    return E("sin(x) + y^2 - x*y").compile(["x", "y"])


@pytest.mark.parametrize("chunk_size", [1, 257, 4_096, 10_000])
def test_stream_chunks_match_batch_bits(
    compiled: CompiledExpr, chunk_size: int
) -> None:
    rows = [(i / 8_192, 1.0 - i / 4_096) for i in range(-2_051, 2_052)]
    columns = list(zip(*rows))
    sizes = [
        min(chunk_size, len(rows) - start) for start in range(0, len(rows), chunk_size)
    ]

    row_chunks = compiled.eval_stream_rows(
        (iter(row) for row in rows), chunk_size=chunk_size
    )
    col_chunks = compiled.eval_stream_columns(
        (iter(col) for col in columns), chunk_size=chunk_size
    )

    assert [len(chunk) for chunk in row_chunks] == sizes
    assert [len(chunk) for chunk in col_chunks] == sizes
    assert pack(f"={len(rows)}d", *chain.from_iterable(row_chunks)) == pack(
        f"={len(rows)}d", *compiled.eval_rows(rows)
    )
    assert pack(f"={len(rows)}d", *chain.from_iterable(col_chunks)) == pack(
        f"={len(rows)}d", *compiled.eval_batch(columns)
    )


def test_stream_empty_inputs(compiled: CompiledExpr) -> None:
    assert compiled.eval_stream_rows([]) == []
    assert compiled.eval_stream_columns([[], []]) == []


def test_const_stream_rows_count_explicit_points_and_columns_imply_one() -> None:
    compiled = integer(7).compile([])

    assert compiled.eval_stream_rows([]) == []
    assert compiled.eval_stream_rows([[], [], []], chunk_size=2) == [[7.0, 7.0], [7.0]]
    assert compiled.eval_stream_columns([]) == [[7.0]]


@pytest.mark.parametrize("method", ["eval_stream_rows", "eval_stream_columns"])
def test_stream_rejects_nonpositive_chunk_size(
    compiled: CompiledExpr, method: str
) -> None:
    with pytest.raises(ValueError, match="invalid zero value"):
        getattr(compiled, method)([], chunk_size=0)
    with pytest.raises(OverflowError):
        getattr(compiled, method)([], chunk_size=-1)


@pytest.mark.parametrize("bad_row", [(0.0,), (0.0, 1.0, 2.0)])
def test_stream_rejects_bad_row_width_after_first_chunk(
    compiled: CompiledExpr, bad_row: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError, match="each row must contain 2 values"):
        compiled.eval_stream_rows([(0.0, 1.0), bad_row], chunk_size=1)


@pytest.mark.parametrize("columns", [[], [[0.0], [1.0], [2.0]]])
def test_stream_rejects_wrong_column_count(
    compiled: CompiledExpr, columns: list[list[float]]
) -> None:
    with pytest.raises(ValueError, match="expects 2 columns"):
        compiled.eval_stream_columns(columns, chunk_size=1)


@pytest.mark.parametrize("columns", [[[0.0], [1.0, 2.0]], [[0.0, 1.0], [2.0]]])
def test_stream_rejects_ragged_columns_after_first_chunk(
    compiled: CompiledExpr, columns: list[list[float]]
) -> None:
    with pytest.raises(ValueError, match="equal-length columns"):
        compiled.eval_stream_columns(columns, chunk_size=1)


def test_exact_fallback_streams_without_binary64_scratch_slots() -> None:
    compiled = E("1 / (1 + x^2)").compile(["x"])
    rows = [[2.0], [3.0], [4.0]]
    columns = [[2.0, 3.0, 4.0]]

    assert compiled.uses_fallback
    assert compiled.scratch_slots() is None
    row_chunks = compiled.eval_stream_rows(rows, chunk_size=2)
    col_chunks = compiled.eval_stream_columns(columns, chunk_size=2)
    assert pack("=3d", *chain.from_iterable(row_chunks)) == pack(
        "=3d", *compiled.eval_rows(rows)
    )
    assert pack("=3d", *chain.from_iterable(col_chunks)) == pack(
        "=3d", *compiled.eval_batch(columns)
    )


def test_large_independent_sum_uses_constant_scratch_slots() -> None:
    expression = E(" + ".join(f"sin({k}*x)" for k in range(1, 16_001)))
    compiled = expression.compile(["x"])
    rows = [(0.0625,), (-17.25,), (1e-12,)]

    assert not compiled.uses_fallback
    assert compiled.instruction_count > 32_768
    assert compiled.scratch_slots() == 1
    chunks = compiled.eval_stream_rows(rows, chunk_size=1)
    assert pack("=3d", *chain.from_iterable(chunks)) == pack(
        "=3d", *compiled.eval_rows(rows)
    )


def test_cache_aware_recommendations_and_default_streaming(compiled: CompiledExpr) -> None:
    chunk = compiled.recommended_stream_chunk_size()
    width = compiled.recommended_point_block_width()
    assert chunk >= 64
    assert width in (1, 4, 8, 16)
    rows = [(i / 100.0, 1.0 - i / 50.0) for i in range(50)]
    chunks = compiled.eval_stream_rows(rows)
    assert pack(f"={len(rows)}d", *chain.from_iterable(chunks)) == pack(
        f"={len(rows)}d", *compiled.eval_rows(rows)
    )
