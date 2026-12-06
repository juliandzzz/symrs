"""Run local-rank workloads and exchange framed messages over trusted MPI.

The native codecs and workloads do not require MPI or mpi4py. Workloads use
Rust threads as ranks within the current process.
The MPI communication helpers use the mpi4py object API (`send`, `recv`,
`bcast`, `gather`), which may unpickle objects; use them only with trusted
peers. A SYMR checksum detects corruption, not malicious tampering.
Examples
--------
>>> from symrs.distributed import encode_string_batch, decode_string_batch
>>> decode_string_batch(encode_string_batch(["worker 0", "worker 1"]))
['worker 0', 'worker 1']

>>> from symrs import Symbol
>>> from symrs.distributed import distributed_diff_batch
>>> x = Symbol("x")
>>> distributed_diff_batch([x**2], x) == [2 * x]
True
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol, TypeVar

from ._symrs import (
    decode_expr_batch,
    decode_f64_batch,
    decode_frame,
    decode_string_batch,
    distributed_diff_batch,
    distributed_eval_grid,
    distributed_expand_batch,
    distributed_factor_batch,
    distributed_integrate_batch,
    distributed_presburger_batch,
    distributed_simplify_batch,
    distributed_smt_batch,
    distributed_smt_portfolio,
    distributed_tutte_batch,
    encode_expr_batch,
    encode_f64_batch,
    encode_frame,
    encode_string_batch,
    wire_max_payload,
)

__all__ = [
    "MpiMapError",
    "decode_boundary_cache",
    "decode_expr_batch",
    "decode_f64_batch",
    "decode_frame",
    "decode_string_batch",
    "decode_vegas_grid",
    "distributed_diff_batch",
    "distributed_eval_grid",
    "distributed_expand_batch",
    "distributed_factor_batch",
    "distributed_integrate_batch",
    "distributed_presburger_batch",
    "distributed_simplify_batch",
    "distributed_smt_batch",
    "distributed_smt_portfolio",
    "distributed_tutte_batch",
    "encode_boundary_cache",
    "encode_expr_batch",
    "encode_f64_batch",
    "encode_frame",
    "encode_string_batch",
    "encode_vegas_grid",
    "mpi_bcast_frame",
    "mpi_map_ordered",
    "mpi_recv_frame",
    "mpi_send_frame",
    "wire_max_payload",
]

_VEGAS_GRID_KIND = 0x502
_BOUNDARY_CACHE_KIND = 0x503
_MAP_KIND = 0x510

_T = TypeVar("_T")
_R = TypeVar("_R")


class _SendComm(Protocol):
    def send(self, obj: Any, dest: int, tag: int = 0) -> Any: ...


class _RecvComm(Protocol):
    def recv(self, source: int, tag: int = 0) -> Any: ...


class _BcastComm(Protocol):
    def Get_rank(self) -> int: ...
    def bcast(self, obj: Any, root: int = 0) -> Any: ...


class _MapComm(_SendComm, _RecvComm, _BcastComm, Protocol):
    def Get_size(self) -> int: ...
    def gather(self, sendobj: Any, root: int = 0) -> Any: ...


class MpiMapError(RuntimeError):
    """Signal an assignment, worker, or result failure in `mpi_map_ordered()`."""


def encode_vegas_grid(grid_bytes: bytes) -> bytes:
    """Wrap an exported VEGAS grid snapshot in a checksummed SYMR frame.

    Parameters
    ----------
    grid_bytes : bytes
        Snapshot from ``NumericalIntegrator.export_grid()``.

    Returns
    -------
    bytes
        SYMR frame tagged as a VEGAS grid.

    Examples
    --------
    >>> from symrs.distributed import decode_frame, encode_vegas_grid
    >>> from symrs.numerics import NumericalIntegrator
    >>> grid = NumericalIntegrator.continuous(1, 4).export_grid()
    >>> decode_frame(encode_vegas_grid(grid))[1] == grid
    True
    """
    return encode_frame(_VEGAS_GRID_KIND, grid_bytes)


def decode_vegas_grid(frame_bytes: bytes) -> bytes:
    """Validate a VEGAS grid frame and extract its snapshot bytes.

    Parameters
    ----------
    frame_bytes : bytes
        Checksummed frame produced by `encode_vegas_grid()`.

    Returns
    -------
    bytes
        Snapshot to pass to ``NumericalIntegrator.import_grid()``.

    Examples
    --------
    >>> from symrs.distributed import decode_vegas_grid, encode_vegas_grid
    >>> from symrs.numerics import NumericalIntegrator
    >>> grid = NumericalIntegrator.continuous(1, 4).export_grid()
    >>> snapshot = decode_vegas_grid(encode_vegas_grid(grid))
    >>> NumericalIntegrator.import_grid(snapshot).export_grid() == grid
    True
    """
    return decode_frame(frame_bytes, _VEGAS_GRID_KIND)[1]


def encode_boundary_cache(cache_bytes: bytes) -> bytes:
    """Wrap an exported HEP boundary cache in a checksummed SYMR frame.

    Parameters
    ----------
    cache_bytes : bytes
        Snapshot from ``BoundaryCache.to_bytes()``.

    Returns
    -------
    bytes
        SYMR frame tagged as a boundary cache.

    Examples
    --------
    >>> from symrs.distributed import decode_frame, encode_boundary_cache
    >>> from symrs.hep import BoundaryCache
    >>> cache = BoundaryCache().to_bytes()
    >>> decode_frame(encode_boundary_cache(cache))[1] == cache
    True
    """
    return encode_frame(_BOUNDARY_CACHE_KIND, cache_bytes)


def decode_boundary_cache(frame_bytes: bytes) -> bytes:
    """Validate a boundary cache frame and extract its snapshot bytes.

    Parameters
    ----------
    frame_bytes : bytes
        Checksummed frame produced by `encode_boundary_cache()`.

    Returns
    -------
    bytes
        Snapshot to pass to ``BoundaryCache.from_bytes()``.

    Examples
    --------
    >>> from symrs.distributed import decode_boundary_cache, encode_boundary_cache
    >>> from symrs.hep import BoundaryCache
    >>> cache = BoundaryCache().to_bytes()
    >>> snapshot = decode_boundary_cache(encode_boundary_cache(cache))
    >>> BoundaryCache.from_bytes(snapshot).to_bytes() == cache
    True
    """
    return decode_frame(frame_bytes, _BOUNDARY_CACHE_KIND)[1]


def mpi_send_frame(comm: _SendComm, kind: int, payload_bytes: bytes, dest: int, tag: int = 0) -> None:
    """Encode and send one SYMR frame to a destination rank.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm or compatible object
        Communicator supporting the blocking object ``send`` method.
    kind : int
        Unsigned 16-bit identifier for the payload type.
    payload_bytes : bytes
        Opaque frame body, at most the limit returned by `wire_max_payload()`.
    dest : int
        Destination rank.
    tag : int, optional
        MPI message tag; match it in the corresponding `mpi_recv_frame()`.
    """
    comm.send(encode_frame(kind, payload_bytes), dest=dest, tag=tag)


def mpi_recv_frame(comm: _RecvComm, source: int, tag: int = 0, *, expected_kind: int | None = None) -> tuple[int, bytes]:
    """Receive and validate one SYMR frame from a source rank.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm or compatible object
        Communicator supporting the blocking object ``recv`` method.
    source : int
        Source rank, or the communicator's wildcard source value.
    tag : int, optional
        MPI message tag matching the send, or a wildcard tag value.
    expected_kind : int or None, optional
        If supplied, reject frames with a different payload type identifier.

    Returns
    -------
    tuple of (int, bytes)
        The frame kind and its verified, uninterpreted payload.
    """
    return decode_frame(comm.recv(source=source, tag=tag), expected_kind)


def mpi_bcast_frame(comm: _BcastComm, kind: int, payload_bytes: bytes | None = None, *, root: int = 0) -> tuple[int, bytes]:
    """Broadcast and validate one SYMR frame on all ranks.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm or compatible object
        Communicator supporting ``Get_rank`` and object ``bcast``.
    kind : int
        Unsigned 16-bit frame kind; all ranks must use the same value.
    payload_bytes : bytes or None, optional
        Payload supplied by the root rank; ignored on other ranks.
    root : int, optional
        Rank providing the payload; all ranks must use the same root.

    Returns
    -------
    tuple of (int, bytes)
        The validated frame kind and payload on every rank, including root.

    Raises
    ------
    ValueError
        If root omits its payload or cannot encode the frame, all ranks fail.
    """
    packet = None
    if comm.Get_rank() == root:
        if payload_bytes is None:
            packet = None, "root rank must provide payload_bytes"
        else:
            try:
                packet = encode_frame(kind, payload_bytes), None
            except (ValueError, TypeError, OverflowError) as error:
                packet = None, str(error)
    frame, error = comm.bcast(packet, root=root)
    if error is not None:
        raise ValueError(f"cannot broadcast SYMR frame: {error}")
    return decode_frame(frame, kind)


def mpi_map_ordered(
    comm: _MapComm,
    items: Iterable[_T] | None,
    worker_fn: Callable[[_T], _R],
    *,
    frame_kind: int = _MAP_KIND,
    serialize: Callable[[list[Any]], bytes] | None = None,
    deserialize: Callable[[bytes], Sequence[Any]] | None = None,
    root: int = 0,
    tag: int = 0,
) -> list[_R] | None:
    """Map rank-strided batches and return the results in input order on root.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm or compatible object
        Communicator supporting ``Get_rank``, ``Get_size``, and the object
        ``send``, ``recv``, ``bcast``, and ``gather`` methods.
    items : iterable or None
        Input items, read only on root. Item at index ``i`` goes to rank
        ``i % comm.Get_size()``.
    worker_fn : callable
        Local function accepting one input item and returning one result.
    frame_kind : int, optional
        Unsigned 16-bit kind for assignment and result frames.
    serialize : callable or None, optional
        Convert a list of items or results to bytes; default is UTF-8 JSON.
    deserialize : callable or None, optional
        Convert serialized bytes back to a sequence of values.
        The default decoder reads UTF-8 JSON.
    root : int, optional
        Rank that supplies inputs and returns the ordered results.
    tag : int, optional
        MPI message tag for sending and receiving assignments.

    Returns
    -------
    list or None
        Ordered results on root; ``None`` on all other ranks.

    Raises
    ------
    MpiMapError
        On all ranks if assignment, worker execution, decoding, or result
        assembly fails. Transport failures are governed by the communicator.

    Notes
    -----
    All ranks must call with matching communication options and compatible
    codecs. Each rank's assignment and result must fit in one SYMR frame.
    """
    rank, size = comm.Get_rank(), comm.Get_size()
    if not 0 <= root < size:
        raise ValueError("root must be a rank in the communicator")
    serialize = _encode_json if serialize is None else serialize
    deserialize = json.loads if deserialize is None else deserialize

    frames = lengths = setup_error = None
    if rank == root:
        try:
            frames, lengths = _encode_assignments(
                items, size, rank, frame_kind, serialize
            )
        except MpiMapError as error:
            setup_error = str(error)

    setup_error = comm.bcast(setup_error, root=root)
    if setup_error is not None:
        raise MpiMapError(setup_error)

    if rank == root:
        assert frames is not None and lengths is not None
        for dest, frame in enumerate(frames):
            if dest != root:
                comm.send(frame, dest=dest, tag=tag)
        assignment = frames[root]
    else:
        assignment = comm.recv(source=root, tag=tag)

    try:
        report = (
            _run_assignment(
                assignment, rank, frame_kind, worker_fn, serialize, deserialize
            ),
            None,
        )
    except MpiMapError as error:
        report = None, str(error)

    reports = comm.gather(report, root=root)
    ordered = failure = None
    if rank == root:
        assert lengths is not None
        try:
            ordered = _restore_order(reports, lengths, frame_kind, deserialize)
        except MpiMapError as error:
            failure = str(error)

    failure = comm.bcast(failure, root=root)
    if failure is not None:
        raise MpiMapError(failure)
    return ordered


def _encode_assignments(
    items: Iterable[Any] | None,
    size: int,
    rank: int,
    frame_kind: int,
    serialize: Callable[[list[Any]], bytes],
) -> tuple[list[bytes], list[int]]:
    try:
        batches: list[list[Any]] = [[] for _ in range(size)]
        if items is None:
            raise TypeError("root rank must provide items")
        for index, item in enumerate(items):
            batches[index % size].append(item)
        frames = [encode_frame(frame_kind, serialize(batch)) for batch in batches]
        return frames, [len(batch) for batch in batches]
    except Exception as error:
        raise MpiMapError(_map_failure("assigning work", rank, error)) from error


def _run_assignment(
    assignment: bytes,
    rank: int,
    frame_kind: int,
    worker_fn: Callable[[Any], Any],
    serialize: Callable[[list[Any]], bytes],
    deserialize: Callable[[bytes], Sequence[Any]],
) -> bytes:
    try:
        _, payload = decode_frame(assignment, frame_kind)
        results = [worker_fn(item) for item in deserialize(payload)]
        return encode_frame(frame_kind, serialize(results))
    except Exception as error:
        raise MpiMapError(_map_failure("running work", rank, error)) from error


def _restore_order(
    reports: Sequence[tuple[bytes | None, str | None]],
    lengths: Sequence[int],
    frame_kind: int,
    deserialize: Callable[[bytes], Sequence[Any]],
) -> list[Any]:
    ordered: list[Any] = [None] * sum(lengths)
    for rank, ((frame, failure), count) in enumerate(zip(reports, lengths)):
        if failure is not None:
            raise MpiMapError(failure)
        try:
            if frame is None:
                raise ValueError("missing result frame")
            _, payload = decode_frame(frame, frame_kind)
            batch = list(deserialize(payload))
            if len(batch) != count:
                raise ValueError(f"expected {count} results, received {len(batch)}")
            ordered[rank :: len(lengths)] = batch
        except Exception as error:
            raise MpiMapError(_map_failure("restoring results", rank, error)) from error
    return ordered


def _map_failure(stage: str, rank: int, error: Exception) -> str:
    return f"{stage} on rank {rank}: {type(error).__name__}: {error}"


def _encode_json(values: Sequence[Any]) -> bytes:
    return json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
