"""Native SYMR codecs, local-rank workloads, and MPI object-API orchestration."""

import struct
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from queue import Queue
from threading import Barrier
from typing import Any, cast

import pytest
from symrs import E, Expr, Symbol, batch_integrate, cos, logic, sin, verify
from symrs import distributed as dist
from symrs.hep import BoundaryCache, BoundarySeed, LaurentSeries
from symrs.numerics import NumericalIntegrator


def _flip(frame):
    return frame[:-1] + bytes([frame[-1] ^ 1])


class _World:
    def __init__(self, size, corrupt_result_rank=None, corrupt_assignment_rank=None):
        self.size = size
        self.barrier = Barrier(size, timeout=5)
        self.mail = {}
        self.broadcast = None
        self.results = [None] * size
        self.corrupt_result_rank = corrupt_result_rank
        self.corrupt_assignment_rank = corrupt_assignment_rank

    def ranks(self, run):
        with ThreadPoolExecutor(max_workers=self.size) as pool:
            futures = [pool.submit(run, _Rank(self, i)) for i in range(self.size)]
            return [future.result(timeout=10) for future in futures]


class _Rank:
    def __init__(self, world, rank):
        self.world = world
        self.rank = rank

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.world.size

    def send(self, value, *, dest, tag):
        if dest == self.world.corrupt_assignment_rank:
            value = _flip(value)
        self.world.mail.setdefault((self.rank, dest, tag), Queue()).put(value)

    def recv(self, *, source, tag):
        return self.world.mail.setdefault((source, self.rank, tag), Queue()).get(
            timeout=5
        )

    def bcast(self, value, *, root):
        if self.rank == root:
            self.world.broadcast = value
        self.world.barrier.wait()
        value = self.world.broadcast
        self.world.barrier.wait()
        return value

    def gather(self, value, *, root):
        if self.rank == self.world.corrupt_result_rank:
            value = _flip(value[0]), value[1]
        self.world.results[self.rank] = value
        self.world.barrier.wait()
        values = list(self.world.results) if self.rank == root else None
        self.world.barrier.wait()
        return values


def test_frame_matches_casd_layout_and_checks_untrusted_bytes():
    payload = b"\x00\xffpayload"
    frame = dist.encode_frame(0x513, payload)
    assert frame[:12] == struct.pack("<4sHHI", b"SYMR", 1, 0x513, len(payload))
    assert frame[20:] == payload
    assert dist.decode_frame(frame) == (0x513, payload)
    assert dist.decode_frame(frame, expected_kind=0x513) == (0x513, payload)
    assert dist.decode_frame(dist.encode_frame(7, b"")) == (7, b"")
    with pytest.raises(ValueError, match="kind"):
        dist.decode_frame(frame, expected_kind=0x514)
    with pytest.raises(ValueError, match="checksum"):
        dist.decode_frame(_flip(frame))
    with pytest.raises(ValueError, match="truncated"):
        dist.decode_frame(frame[:-1])
    with pytest.raises(ValueError, match="trailing"):
        dist.decode_frame(frame + b"\x00")


def test_frame_enforces_maximum_payload():
    limit = dist.wire_max_payload()
    assert limit == 64 * 1024 * 1024
    with pytest.raises(ValueError, match="exceeds"):
        dist.encode_frame(1, bytes(limit + 1))


def test_typed_batches_preserve_float_bits_and_utf8():
    bits = [0x8000000000000000, 0x7FF800000000002A, 0x7FF0000000000000]
    packed = struct.pack("<3Q", *bits)
    floats = list(struct.unpack("<3d", packed))
    float_frame = dist.encode_f64_batch(floats)
    assert struct.pack("<3d", *dist.decode_f64_batch(float_frame)) == packed
    assert dist.decode_f64_batch(dist.encode_f64_batch([])) == []

    strings = ["", "νₑ → μ⁻", "a\x00b"]
    string_frame = dist.encode_string_batch(strings)
    assert dist.decode_string_batch(string_frame) == strings
    assert dist.decode_string_batch(dist.encode_string_batch([])) == []
    with pytest.raises(ValueError, match="kind"):
        dist.decode_string_batch(float_frame)
    kind, _ = dist.decode_frame(string_frame)
    with pytest.raises(ValueError, match="utf-8"):
        dist.decode_string_batch(
            dist.encode_frame(kind, struct.pack("<II", 1, 1) + b"\xff")
        )


def test_expr_batch_round_trips_exact_values_and_guards():
    x = Symbol("変数")
    guarded = x / x
    huge = -(1 << 180) + 1
    rational = Fraction(huge, (1 << 149) + 1)
    nested = sin(x + rational) ** 2
    expressions = [nested, guarded, huge, rational, nested]

    frame = dist.encode_expr_batch(iter(expressions))
    decoded = dist.decode_expr_batch(frame)
    assert decoded == [nested, guarded, Expr(huge), Expr(rational), nested]
    assert guarded.conditions
    assert decoded[1].conditions == guarded.conditions
    assert dist.encode_expr_batch(decoded) == frame
    assert dist.decode_expr_batch(dist.encode_expr_batch([])) == []


def test_expr_batch_rejects_bad_envelopes_and_payloads():
    valid_frame = dist.encode_expr_batch([Symbol("x")])
    kind, _ = dist.decode_frame(valid_frame)

    with pytest.raises(ValueError, match="kind"):
        dist.decode_expr_batch(dist.encode_f64_batch([1.0]))
    with pytest.raises(ValueError, match="checksum"):
        dist.decode_expr_batch(_flip(valid_frame))
    with pytest.raises(ValueError, match="version"):
        dist.decode_expr_batch(valid_frame[:4] + b"\xff\xff" + valid_frame[6:])
    with pytest.raises(ValueError):
        dist.decode_expr_batch(dist.encode_frame(kind, b""))
    with pytest.raises(TypeError):
        dist.encode_expr_batch(cast(Any, ["x"]))


@pytest.mark.parametrize("ranks,chunk_size", [(1, 2), (2, 1), (5, 2)])
def test_distributed_symbolic_batches_preserve_input_order(ranks, chunk_size):
    x = Symbol("x")
    y = Symbol("y")
    options = {"ranks": ranks, "chunk_size": chunk_size}

    assert dist.distributed_diff_batch(iter([y, x**3, sin(x)]), "x", **options) == [
        0,
        3 * x**2,
        cos(x),
    ]
    assert dist.distributed_expand_batch([x + 1, (x + 1) ** 2, (x + y) * (x - y)], **options) == [
        x + 1,
        x**2 + 2 * x + 1,
        x**2 - y**2,
    ]
    assert dist.distributed_simplify_batch([cos(-x), sin(-y), x + y], **options) == [
        cos(x),
        -sin(y),
        x + y,
    ]
    guarded = (x / x) * (x**2 - 1)
    factored = dist.distributed_factor_batch([guarded, x**2 + 2 * x + 1, 17], **options)
    assert factored[0].without_conditions() == (x - 1) * (x + 1)
    assert factored[0].conditions == guarded.conditions
    assert factored[1:] == [(x + 1) ** 2, 17]


def test_distributed_batches_accept_empty_inputs():
    x = Symbol("x")
    assert dist.distributed_diff_batch([], x) == []
    assert dist.distributed_expand_batch([]) == []
    assert dist.distributed_simplify_batch([]) == []
    assert dist.distributed_factor_batch([]) == []
    assert dist.distributed_eval_grid(x, [x], []) == []
    assert dist.distributed_integrate_batch([], x) == []
    assert dist.distributed_presburger_batch([]) == []
    assert dist.distributed_smt_batch([]) == []
    assert dist.distributed_tutte_batch([]) == []


@pytest.mark.parametrize("ranks", [1, 3])
def test_distributed_integration_retains_order_and_unknown_results(ranks: int) -> None:
    x = Symbol("x")
    integrands = [x**2, 1, E("f(x)"), E("2 + f(x)"), 2 * x + 1]
    serial = batch_integrate(integrands, x)
    assert [item.status for item in serial] == [
        "elementary", "elementary", "unsupported", "unsupported", "elementary",
    ]

    actual = dist.distributed_integrate_batch(iter(integrands), "x", ranks=ranks, chunk_size=1)

    assert actual == [item.antiderivative for item in serial]
    assert actual[:3] == [x**3 / 3, x, None]
    assert actual[4] == x**2 + x


def test_distributed_smt_batch_preserves_order_and_unknown() -> None:
    # Explicit opt-in formula-node cap yields Unknown deterministically (defaults are unbounded).
    limits = verify.SmtLimits(max_formula_nodes=2)
    unknown = verify.Eq("x**2", 2) & verify.Eq("y**2", 2)
    sat = verify.Eq("x**2", 2)
    unsat = verify.Lt("x**2", 0)
    formulas = [unsat, sat, unknown, verify.Eq("x**2", 4)]

    solver = verify.SmtSolver(limits=limits)
    expected = [solver.solve(item).status for item in formulas]
    actual = dist.distributed_smt_batch(iter(formulas), ranks=3, chunk_size=1, limits=limits)

    assert actual == expected == ["unsat", "sat", "unknown", "sat"]
    assert dist.distributed_smt_portfolio(unknown, limits=limits) is None


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_distributed_smt_portfolio_returns_certified_decision_and_backend(ranks: int) -> None:
    assert dist.distributed_smt_portfolio(verify.Eq("x**2", 2), ranks=ranks) == ("sat", "cad")
    assert dist.distributed_smt_portfolio(verify.Lt("x**2", 0), ranks=ranks) == ("unsat", "cad")


def test_distributed_presburger_batch_decides_closed_formulas_in_order() -> None:
    formula = logic.qe.PresburgerFormula
    linear = logic.qe.LinearTerm
    x = linear.variable("x")
    formulas = [
        formula.forall("x", formula.divides(2, x)),
        formula.exists("x", formula.eq(linear(0, {"x": 3}), linear(6))),
        formula.exists("x", formula.eq(linear(0, {"x": 3}), linear(1))),
        formula.forall("x", formula.le(x, linear(1, {"x": 1}))),
    ]

    expected = [logic.qe.decide_presburger(item) for item in formulas]
    actual = dist.distributed_presburger_batch(iter(formulas), ranks=3, chunk_size=1)

    assert actual == expected == [False, True, False, True]


def test_distributed_presburger_batch_propagates_open_formula_error() -> None:
    formula = logic.qe.PresburgerFormula
    open_formula = formula.divides(2, logic.qe.LinearTerm.variable("x"))

    with pytest.raises(ValueError, match="Presburger decision"):
        dist.distributed_presburger_batch([formula.truth(True), open_formula], chunk_size=1)


def test_distributed_tutte_batch_retains_loops_and_parallel_edges() -> None:
    edge_lists = [
        [(0, 1), (1, 2), (2, 0)],
        [],
        [(0, 0), (0, 1), (1, 0)],
        [(0, 1), (2, 3)],
    ]
    x, y = Symbol("x"), Symbol("y")

    results = dist.distributed_tutte_batch(
        (iter(edges) for edges in edge_lists), ranks=3, chunk_size=1
    )

    assert [result.to_expr() for result in results] == [x**2 + x + y, 1, x * y + y**2, x**2]


def test_distributed_reasoning_and_integration_validate_runtime_arguments() -> None:
    with pytest.raises(ValueError, match="ranks must be positive"):
        dist.distributed_smt_portfolio(verify.SmtFormula.truth(True), ranks=0)
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        dist.distributed_integrate_batch([], "x", chunk_size=0)


def test_distributed_eval_grid_respects_declared_variable_and_point_order():
    x = Symbol("x")
    y = Symbol("y")
    points = ((a, b) for a, b in [(1.0, 3.0), (-1.0, 0.0), (0.25, 4.0), (3.0, -7.0)])

    assert dist.distributed_eval_grid(x + 10 * y, ["y", x], points, ranks=3, chunk_size=1) == [
        13.0,
        -10.0,
        6.5,
        23.0,
    ]
    assert dist.distributed_eval_grid(Fraction(3, 2), [], [[], []]) == [1.5, 1.5]


def test_distributed_eval_grid_preserves_binary64_bits_across_ranks():
    x = Symbol("x")
    packed = struct.pack("<3Q", 0x8000000000000000, 0x7FF800000000002A, 0x7FF0000000000000)
    points = ((value,) for value in struct.unpack("<3d", packed))

    evaluated = dist.distributed_eval_grid(x, [x], points, ranks=3, chunk_size=1)
    assert struct.pack("<3d", *evaluated) == packed


def test_distributed_workloads_report_configuration_and_worker_errors():
    x = Symbol("x")
    with pytest.raises(ValueError, match="ranks must be positive"):
        dist.distributed_diff_batch([x], x, ranks=0)
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        dist.distributed_eval_grid(x, [x], [[0.0]], chunk_size=0)
    with pytest.raises(ValueError):
        dist.distributed_factor_batch([x**2 - 1, sin(x)], chunk_size=1)
    with pytest.raises(ValueError, match="declared more than once"):
        dist.distributed_eval_grid(x, [x, x], [[0.0, 1.0]])
    with pytest.raises(ValueError, match="does not declare symbol"):
        dist.distributed_eval_grid(x, [], [[]])
    with pytest.raises(ValueError, match="domain conditions"):
        dist.distributed_eval_grid(x / x, [x], [[1.0]])
    with pytest.raises(ValueError, match="expects 1 values but received 0"):
        dist.distributed_eval_grid(x, [x], [[1.0], []], chunk_size=1)


def test_native_grid_and_boundary_cache_snapshots_round_trip():
    grid_bytes = NumericalIntegrator.continuous(2, 4).with_seed(19).export_grid()
    grid_frame = dist.encode_vegas_grid(grid_bytes)
    grid = NumericalIntegrator.import_grid(dist.decode_vegas_grid(grid_frame))
    assert grid.export_grid() == grid_bytes

    cache = BoundaryCache()
    cache.insert("bubble", BoundarySeed(0.5j, [LaurentSeries(0, [1.5 + 2j])]))
    cache_bytes = cache.to_bytes()
    cache_frame = dist.encode_boundary_cache(cache_bytes)
    assert (
        BoundaryCache.from_bytes(dist.decode_boundary_cache(cache_frame)).to_bytes()
        == cache_bytes
    )
    with pytest.raises(ValueError, match="kind"):
        dist.decode_vegas_grid(cache_frame)


@pytest.mark.parametrize("size", [1, 2, 4])
@pytest.mark.parametrize("count", [0, 3, 11])
def test_mpi_map_ordered_static_stripes_and_empty_assignments(size, count):
    world = _World(size)
    root = size - 1
    items = list(range(count))

    def run(comm):
        rank = comm.Get_rank()
        return dist.mpi_map_ordered(
            comm,
            iter(items) if rank == root else None,
            lambda item: [rank, item * item],
            root=root,
        )

    result = world.ranks(run)
    assert result[:root] == [None] * root
    assert result[root] == [[item % size, item * item] for item in items]


def test_mpi_map_ordered_custom_typed_codec():
    def run(comm):
        return dist.mpi_map_ordered(
            comm,
            [1.0, -0.0, 2.5] if comm.Get_rank() == 0 else None,
            lambda value: value * 2,
            serialize=dist.encode_f64_batch,
            deserialize=dist.decode_f64_batch,
            frame_kind=1897,
        )

    first, second = _World(2).ranks(run)
    assert struct.pack("<3d", *first) == struct.pack("<3d", 2.0, -0.0, 5.0)
    assert second is None


@pytest.mark.parametrize("stage", ["assignment", "result"])
def test_mpi_map_reports_corruption_to_all_ranks(stage):
    world = _World(4, **{f"corrupt_{stage}_rank": 1})

    def run(comm):
        with pytest.raises(
            dist.MpiMapError, match="rank 1: ValueError: SYMR checksum mismatch"
        ):
            dist.mpi_map_ordered(comm, range(9), lambda item: item)

    world.ranks(run)


def test_mpi_map_worker_exception_does_not_strand_peers():
    def worker(item):
        if item == 1:
            raise ArithmeticError("failed task")
        return item

    def run(comm):
        with pytest.raises(
            dist.MpiMapError, match="rank 1: ArithmeticError: failed task"
        ):
            dist.mpi_map_ordered(comm, range(5), worker)

    _World(2).ranks(run)


def test_mpi_map_root_codec_error_does_not_strand_peers():
    def run(comm):
        with pytest.raises(
            dist.MpiMapError, match="assigning work on rank 0: TypeError"
        ):
            dist.mpi_map_ordered(comm, [object()], lambda item: item)

    _World(4).ranks(run)


def test_mpi_send_recv_and_bcast_envelopes():
    def run(comm):
        if comm.Get_rank() == 1:
            dist.mpi_send_frame(comm, 7, b"task", dest=0, tag=3)
        else:
            assert dist.mpi_recv_frame(comm, source=1, tag=3, expected_kind=7) == (
                7,
                b"task",
            )
        return dist.mpi_bcast_frame(
            comm, 9, b"response" if comm.Get_rank() == 1 else None, root=1
        )

    assert _World(2).ranks(run) == [(9, b"response")] * 2


def test_mpi_bcast_reports_missing_root_payload_to_all_ranks():
    def run(comm):
        with pytest.raises(ValueError, match="root rank must provide payload_bytes"):
            dist.mpi_bcast_frame(comm, 9, root=1)

    _World(2).ranks(run)
