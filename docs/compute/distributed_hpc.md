# Distributed HPC

Distribute independent expression transforms, evaluation points, solver queries, and modular images over the same ordered Rust scheduler. Use local ranks to try a workload without MPI; switch the `Communicator` to run the Rust workload over TCP or native MPI. In Python, `symrs.distributed` runs symbolic, integration and reasoning workloads in-process and can exchange checksummed frames with existing mpi4py code.

## Quick Start

Pack two small result columns as binary frames and read them back. This works locally with no MPI dependency; the same codecs can prepare data for a message or file.

```pycon
>>> from struct import pack
>>> from symrs import distributed as dist
>>> labels = dist.encode_string_batch(["forward", "backward", "νμ"])
>>> values = dist.encode_f64_batch([1.25, -0.0, 0.125])
>>> restored = dist.decode_f64_batch(values)
>>> list(zip(dist.decode_string_batch(labels), restored, strict=True))
[('forward', 1.25), ('backward', -0.0), ('νμ', 0.125)]
>>> pack("<d", restored[1]) == pack("<d", -0.0)
True
```

![Coordinator and workers linked by framed transport, alongside one-to-four-thread Rayon scaling](../assets/figures/distributed_hpc.svg){ .domain-figure }

*Frames carry data between ranks in the architecture on the left; the measurements on the right show thread scaling within a process, not speedup across a network.*

## Core Workflows

### Differentiate a batch and evaluate a grid

```pycon
>>> from symrs import Symbol, distributed as dist
>>> x = Symbol("x")
>>> expressions = [x**3, x**2 + 1]
>>> dist.decode_expr_batch(dist.encode_expr_batch(expressions)) == expressions
True
>>> dist.distributed_diff_batch(expressions, x, ranks=2, chunk_size=1) == [3*x**2, 2*x]
True
>>> dist.distributed_eval_grid(x**2 + 1, [x], [[2.0], [0.0], [-3.0]])
[5.0, 1.0, 10.0]
```

The batch functions create local ranks for the call and release the GIL for Rust execution. `ranks` and `chunk_size` must be positive. `chunk_size` counts items per assignment, not threads; use chunks large enough to amortize communication and activate node-local Rayon. Use `ranks=1` for the same operation without inter-rank transfers. For multi-process Python jobs, use the separate `mpi_*` API with a communicator you supply.

### Integrate a batch or compare solver strategies

```pycon
>>> from symrs import Symbol, distributed as dist
>>> x = Symbol("x")
>>> dist.distributed_integrate_batch([2*x, 1], x) == [x**2, x]
True
```

For independent real-arithmetic queries use `distributed_smt_batch`. For one hard query,
`distributed_smt_portfolio` tries CAD and NLSAT. A conclusive strategy wins by priority,
not wall-clock completion order; no decision does not mean unsatisfiable.

### Label an application message

Use a numeric kind to distinguish your message from others. Decoding validates the frame and can enforce the kind, but the application still owns the meaning of the payload.

```pycon
>>> from symrs import distributed as dist
>>> frame = dist.encode_frame(0x501, b"worker finished")
>>> kind, payload = dist.decode_frame(frame, expected_kind=0x501)
>>> kind == 0x501, payload.decode("utf-8")
(True, 'worker finished')
```

### Move a trained sampling grid

Train and update the grid before exporting it. When checking the restored grid, use the same explicit seed on both sides so you compare grids rather than their running random streams.

```pycon
>>> from math import exp
>>> from symrs import distributed as dist
>>> from symrs.numerics import NumericalIntegrator
>>> grid = NumericalIntegrator.continuous(2, bins=16).with_seed(7)
>>> samples = grid.sample(2_048)
>>> _ = grid.add_training_samples(samples, (exp(-3 * sum(s.c)) for s in samples))
>>> grid.update()
>>> frame = dist.encode_vegas_grid(grid.export_grid())
>>> restored = NumericalIntegrator.import_grid(dist.decode_vegas_grid(frame))
>>> expected = [(s.c, s.weight) for s in grid.sample(8, seed=11)]
>>> [(s.c, s.weight) for s in restored.sample(8, seed=11)] == expected
True
```

A grid snapshot carries the sampling map, not the iteration history needed to resume a distributed VEGAS run.

### Exchange cached boundary data

A [HEP boundary cache](../physics/hep.md) stores starting values for later numerical evaluations. Frame its native snapshot without converting the Laurent coefficients, then let `BoundaryCache` reconstruct the cache on the receiving side.

```pycon
>>> from symrs import distributed as dist
>>> from symrs.hep import BoundaryCache, BoundarySeed, LaurentSeries
>>> cache = BoundaryCache()
>>> seed = BoundarySeed(0.5j, [LaurentSeries(-1, [1 + 0j, 1.5 + 2j])])
>>> cache.insert("reference", seed.with_abs_error(1e-12))
>>> frame = dist.encode_boundary_cache(cache.to_bytes())
>>> restored = BoundaryCache.from_bytes(dist.decode_boundary_cache(frame))
>>> "reference" in restored, restored.to_bytes() == cache.to_bytes()
(True, True)
```

## API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `symrs.distributed.encode_frame`, `symrs.distributed.decode_frame` | Frame arbitrary payload bytes with a kind and a checksum. |
| `encode_expr_batch`, `decode_expr_batch` | Exchange exact expressions including domain conditions using the same typed frame as Rust. |
| `distributed_diff_batch`, `distributed_expand_batch`, `distributed_simplify_batch`, `distributed_factor_batch` | Run ordered exact operations over a local cluster. |
| `distributed_eval_grid` | Compile one expression per rank and evaluate independent coordinate rows in their original order. |
| `distributed_integrate_batch` | Compute ordered rule-based primitives, including partial results. |
| `distributed_smt_batch`, `distributed_smt_portfolio` | Decide independent queries or race exact strategies for one query. |
| `distributed_presburger_batch`, `distributed_tutte_batch` | Decide closed integer formulas or compute exact graph polynomials. |
| `symrs.distributed.encode_f64_batch`, `symrs.distributed.decode_f64_batch` | Exchange a column of floating-point results, preserving their bit patterns. |
| `symrs.distributed.encode_string_batch`, `symrs.distributed.decode_string_batch` | Exchange a list of UTF-8 strings. |
| `symrs.distributed.encode_vegas_grid`, `symrs.distributed.decode_vegas_grid` | Frame or unwrap a sampling-grid snapshot. |
| `symrs.distributed.encode_boundary_cache`, `symrs.distributed.decode_boundary_cache` | Frame or unwrap a HEP boundary-cache snapshot. |
| `symrs.distributed.mpi_send_frame`, `symrs.distributed.mpi_recv_frame`, `symrs.distributed.mpi_bcast_frame` | Move frames over an existing mpi4py-compatible communicator. |
| `symrs.distributed.mpi_map_ordered` | Distribute a list over MPI and recover results in input order on the root. |

## Guarantees, Internals & Verification

### Mathematical Model & Guarantees

??? info "Ranks, transports, and ordering"

    - Rust ranks are numbered `0..size()`. Each rank issues operations serially; all ranks enter collectives in the same order and with the same roots. A receive can match a source and/or logical `u32` tag (`None` is a wildcard); nonmatching messages are retained. Gather/allgather and all-to-all return values in source rank order. Scatter takes one root-owned value per destination.
    - On local and TCP endpoints, broadcast and barrier use logarithmic-depth trees, allgather exchanges data between peers, and `allreduce_f64_sum` uses a tree to add equal-length vectors. MPI endpoints instead use the native MPI collectives, including variable-count exchanges and `MPI_SUM`. Floating-point addition is not associative: do **not** rely on a sequential rank-order sum or require bitwise agreement across backends, rank counts or MPI implementations. Use `reduce_with` over an exact associative operation when this distinction matters.
    - Variable-size native MPI calls use `Count`-sized counts and displacements; an aggregate buffer that cannot be represented is rejected collectively, even if its individual messages fit. Each MPI program must participate with the same collective sequence and roots.
    - `LocalCluster::run` needs a positive rank count, runs one scoped thread per rank, and returns callback results in rank order. `TcpCommunicator` makes a full mesh with one connection per pair and a background reader per peer. All ranks need the same ordered list of distinct, specific socket addresses with nonzero ports. The handshake checks rank and topology during a 30-second startup window; it does not authenticate peers. Bound in-flight traffic: unmatched messages can queue in memory.
    - The default Cargo build does not depend on `libmpi`. Enable `mpi` with an Open MPI or MPICH development installation. `MpiCommunicator::world(&universe)` collectively duplicates `MPI_COMM_WORLD`. Keep the endpoint on the MPI calling thread and request at least `Threading::Funneled` when using worker threads. Remote sends use blocking MPI standard mode: do not assume buffering will make mutual send-before-receive safe.
    - For Rust `distributed_map_ordered`, rank zero supplies the items and chooses the schedule. Static mode gives rank $r$ the contiguous interval starting at $r\lfloor n/p\rfloor + \min(r,n\bmod p)$ for $n$ items and $p$ ranks; rank zero also computes its share. Dynamic mode assigns the next chunk to an available worker; at more than one rank, rank zero only dispatches. A one-rank run computes locally in either mode. The default is dynamic with at most 32 items per chunk.
    - `distributed_rayon_map` uses that same assignment protocol for per-item callbacks. Each rank runs its chunk serially below `ScheduleOptions::with_rayon_threshold(...)` (default 8), otherwise with Rayon. No scheduler communication runs in a Rayon callback. For deterministic pure callbacks, rank count and thread count do not affect the ordered output.
    - `distributed_map_reduce` folds each contiguous rank partition locally and merges partial accumulators in a logarithmic-depth tree. This partitioning preserves input order for associative operations that are not commutative. An identity is required for empty partitions. `distributed_race_first` checks for winners at round boundaries; all ranks agree on the lowest successful input index and no later round starts. An already-running candidate is not interrupted.
    - Each Rust chunk callback returns exactly one result per item, in chunk order, and must not use the communicator. Rank-zero chunks bypass the item and result codecs. Only rank zero returns `Some(results)`; completion order does not change result order. Reserve logical tags `0xffff_d000..=u32::MAX` for the library’s collectives and schedulers. On a callback or codec error, the scheduler stops assigning work, drains in-flight chunks, and reports failure to all ranks if transport remains intact. Neither transport failure nor a rank that stops participating has automatic recovery.
    - Python `mpi_map_ordered` is a different scheduler: item index $i$ goes to rank $i\bmod p$, and the selected root participates. Each rank receives one assignment frame and contributes one result frame, including empty batches. The root restores input order and checks result counts. Assignment, worker, and restore failures surface as `MpiMapError` across ranks when communication succeeds. The underlying mpi4py object API can unpickle messages: use trusted peers even when the frame payload uses the default UTF-8 JSON codec.

??? info "Wire format and checkpoints"

    - A `SYMR` frame starts with a 20-byte header: magic `SYMR`, version `u16` (`1`), kind `u16`, body length `u32`, and an FNV-1a `u64` checksum over the first 12 bytes and body. Integers and binary64 fields are little-endian. The maximum body is 64 MiB; the Rust transport allows 64 MiB plus 20 bytes per message. Both assignment and result frames must fit; item counts alone do not bound byte size.
    - Decode rejects wrong magic, unsupported version, wrong kind when requested, oversized declarations, truncation, trailing bytes, and checksum mismatch. `WireReader::finish` also rejects unconsumed record fields. The checksum detects corruption, not tampering; TCP has its own checksummed framing around the transported bytes but no encryption or peer authentication.
    - The sealed `wire::WireCodec` trait supplies `T::CODEC`; named constructors in `wire::codecs` wrap built-in values in versioned, typed frames: `BigInt`, `BigRational`, `Symbol`, the full `Expr` tree and conditions, `Polynomial` with its ring, `UniPolynomial`, `u64`, `f64` and `String`. `BTreeMap<K, V>` encodes keys in strictly increasing order. Exact coefficients do not pass through floating point or expression text. `vec_codec`, `option_codec`, `pair_codec` and `result_codec` compose supported types. `Symbol` identity is its full UTF-8 name; an external `SymbolRegistry` is not embedded. Version 1 limits nesting to 128 edges, a shared budget of 1,000,000 collection slots/expression nodes, and each integer magnitude to 64 KiB, in addition to the 64 MiB total payload limit. Encoders reject out-of-budget values; decoders reject malformed or out-of-budget frames.
    - `CheckpointStore` publishes one framed record by writing and syncing a temporary sibling, then renaming it over the target and syncing the parent directory on Unix. A directory-sync error can occur after replacement is visible. Loading examines only the published file and fails on missing or corrupt data; abandoned temporary siblings are not recovery candidates. The size cap also covers the record’s four-byte inner length prefix. This is a single-file primitive, not a distributed snapshot or rollback mechanism.

??? info "Workload contracts"

    - **Symbolic:** `distributed_expr_map` takes a pure, fallible `Expr` operation. The built-in maps differentiate with respect to the root variable, expand, simplify, or factor rational polynomials. For `distributed_eval_grid`, the root supplies the expression and variable order, and each rank compiles an `OptimizedProgram` once before the grid is scheduled. A point has one binary64 coordinate per declared variable.
    - **Reasoning:** `distributed_smt_batch` returns statuses, not models: unknown is not unsatisfiable. Supply identical `SmtLimits` on every rank. `distributed_presburger_batch` decides closed Presburger formulas; `distributed_sequent_batch` decides sequents, without returning proof trees. `distributed_tutte_batch` computes exact graph Tutte polynomials. To try several SMT backends on **one** formula, use `distributed_smt_portfolio`: `None` means no strategy certified a decision, not that the formula is unsatisfiable. Solver resource ceilings still apply.
    - **Integer CRT:** `distributed_zp64_crt_batch` returns the canonical residue vector and product modulus of the usable prime images, without guessing a signed integer or attempting rational reconstruction.
    - **VEGAS:** `distributed_vegas_integrate` integrates over $[0,1]^d$ with a globally adapted importance map from the VEGAS+ numerics subsystem. It uses independent importance samples, **not** VEGAS+ stratum allocation. All ranks supply the same pure, thread-safe, unweighted integrand; rank zero supplies configuration and the optional checkpoint. Use positive dimensions, bins, and iterations, at least two global samples per iteration, and finite nonnegative damping. Nonfinite weighted values fail the run. The root merges training in rank order and broadcasts the updated grid; the estimate and error are statistical, not certified enclosures.
    - **VEGAS resume:** A checkpoint saves the grid and iteration estimates after each completed iteration. Request a total target at or above the saved count, keeping shape, samples per iteration, damping, seed, and rank count unchanged. The caller must keep the integrand unchanged; the checkpoint does not identify it. With the same executable and rank count, streams and reductions do not depend on Rayon scheduling. Changing rank count changes the streams.
    - **Modular reconstruction:** `distributed_zp64_reconstruct` evaluates distinct prime fields and skips `Ok(None)` images. Usable images must have equal lengths and canonical residues $0\le r<p$. Ranks fold the images coordinatewise by CRT and merge the partial results up a tree; rank zero applies Wang reconstruction to the resulting vector. For the product modulus $M$, the reduced result $a/b$ satisfies $b>0$, $2a^2<M$, and $2b^2<M$. This bounded lift is unique for the given images, but does not certify the underlying problem.
    - **Sparse rational solve:** `distributed_modular_linear_solve` takes zero-based triplets for a square system sized by the right-hand side; duplicate triplets add. It skips primes annihilating denominators or making the matrix rank deficient. It only returns a reconstructed solution after an exact rational $Ax=b$ check; congruence alone is not enough.
    - **HEP flow:** `distributed_flow_evaluate` sends a root-supplied `BoundarySeed` and maps independent complex destinations. Every rank supplies an `IntegralEvaluator` for the same differential system and numerical settings; thread counts may differ. The root receives ordered Laurent expansions and absolute error estimates in master-basis order, not exact values or certified enclosures.
    - **Rule-based integration:** `distributed_integrate_batch` maps `(Expr, Symbol)` pairs with the same `IntegrateOptions` on every rank. It runs the standard integrator with static RUBI fallback on a no-rule or cycle stop. The driver disables tracing and post-hoc verification; a `Partial` or `Unsolved` outcome is not a transport or workload error. Remote inputs and outputs use bounded binary expression frames; no expression text is parsed.
    - **Gröbner sweeps:** each list of generators defines an independent ideal over the rationals. The result is a list of reduced lexicographic bases, ordered by input ideal; basis polynomials follow the sequential engine’s deterministic ordering and default finite limits.
    - **Laporta IBP:** every rank provides the same generated `IbpSystem`. Rank zero supplies the targets and rational kinematic substitutions. Independent direct reductions retain exact master coefficients; they do not interpolate between points.
    - **Sparse derivatives and optimization:** evaluate sparse Jacobians or Hessians over ordered points without sending dense matrices. In multi-start NLP the tree selects the lowest finite objective among eligible candidates, with the original start index as tie-breaker. This compares converged feasible solutions, not a certificate of global optimality.

### Module & API Reference

#### Python API

??? info "Detailed Python signatures and result types"

    [`symrs.distributed`](../../python/symrs/distributed.py) reexports the [native wire bindings](../../crates/python/src/compute/distributed.rs). Codecs require neither MPI nor mpi4py. The `mpi_*` functions take an existing mpi4py-compatible communicator (such as `mpi4py.MPI.COMM_WORLD`), not a SymRS transport object.

    ###### Classes

    The error is defined in `symrs.distributed`. The two snapshot owners below are imported from their own domains.

    | Class | Constructors | Properties & Methods |
    | --- | --- | --- |
    | `MpiMapError` | Raised by `mpi_map_ordered(...)` | Inherits from `RuntimeError`; reports the failed stage and rank. |
    | [`symrs.numerics.NumericalIntegrator`](../compute/compiled_evaluation.md) | `NumericalIntegrator.continuous(dims, bins=64)`, `NumericalIntegrator.discrete(bins)`, `NumericalIntegrator.unit()`, `NumericalIntegrator.import_grid(data)` | `.export_grid()` returns native snapshot bytes. To train and sample the grid, use `.with_seed(seed)`, `.sample(n_samples, seed=None)`, `.add_training_samples(samples, values)`, and `.update(damping=1.5)`. |
    | [`symrs.hep.BoundaryCache`](../physics/hep.md) | `BoundaryCache()`, `BoundaryCache.from_bytes(data)`, `BoundaryCache.load(path)` | `.to_bytes()`, `.save(path)`, `.insert(key, seed)`, `.get(key)`, `.insert_mp(key, seed)`, `.get_mp(key)`; supports `len(cache)`, `bool(cache)`, and `key in cache`. |

    ###### Module Functions

    | Function | Purpose |
    | --- | --- |
    | `encode_frame(kind, payload_bytes)` | Wrap opaque bytes in a frame with a `u16` kind. |
    | `decode_frame(frame_bytes, expected_kind=None)` | Validate the frame and return `(kind, payload_bytes)`; malformed frames raise `ValueError`. |
    | `wire_max_payload()` | Return the maximum frame body length in bytes, excluding the header. |
    | `encode_f64_batch(values)`, `decode_f64_batch(frame_bytes)` | Round-trip a binary64 column, preserving signed zeros and NaN bits. |
    | `encode_string_batch(values)`, `decode_string_batch(frame_bytes)` | Round-trip a counted sequence of UTF-8 strings. |
    | `encode_expr_batch(exprs)`, `decode_expr_batch(frame_bytes)` | Round-trip an ordered expression batch as the Rust `vec_codec::<Expr>()` frame. |
    | `distributed_diff_batch(exprs, var, *, ranks=2, chunk_size=16)` | Differentiate each input with respect to `var`; return a list of expressions. |
    | `distributed_expand_batch`, `distributed_simplify_batch`, `distributed_factor_batch` | Each accepts `(exprs, *, ranks=2, chunk_size=16)` and returns a list in input order. |
    | `distributed_eval_grid(expr, variables, points, *, ranks=2, chunk_size=64)` | Evaluate using the declared coordinate order; return a list of binary64 values. |
    | `distributed_integrate_batch(exprs, var, *, ranks=2, chunk_size=16)` | Return each solved or partial primitive, or `None` for an unsolved item. |
    | `distributed_smt_batch(formulas, *, ranks=2, chunk_size=16)` | Return ordered `sat`, `unsat` or `unknown` statuses, not models. |
    | `distributed_smt_portfolio(formula, *, ranks=2)` | Return `(status, backend)`, preferring `cad` to `nlsat` when both certify a decision; return `None` if neither does. |
    | `distributed_presburger_batch(formulas, *, ranks=2, chunk_size=16)` | Decide closed integer formulas in input order. |
    | `distributed_tutte_batch(edge_lists, *, ranks=2, chunk_size=16)` | Return an exact `Polynomial` in `Q[x,y]` for each edge list of nonnegative integer vertex pairs. Parallel edges and loops count; an empty list yields one. |
    | `encode_vegas_grid(grid_bytes)`, `decode_vegas_grid(frame_bytes)` | Wrap or unwrap native `.export_grid()` bytes; pass the decoded bytes to `NumericalIntegrator.import_grid(data)`. This is not a distributed VEGAS checkpoint. |
    | `encode_boundary_cache(cache_bytes)`, `decode_boundary_cache(frame_bytes)` | Wrap or unwrap native `.to_bytes()` output; pass the decoded bytes to `BoundaryCache.from_bytes(data)`. |
    | `mpi_send_frame(comm, kind, payload_bytes, dest, tag=0)` | Encode and send one frame to `dest`. |
    | `mpi_recv_frame(comm, source, tag=0, *, expected_kind=None)` | Receive and verify one frame; return `(kind, payload_bytes)`. |
    | `mpi_bcast_frame(comm, kind, payload_bytes=None, *, root=0)` | Broadcast and verify one frame; only `root` supplies bytes. All ranks return `(kind, payload_bytes)`. |
    | `mpi_map_ordered(comm, items, worker_fn, *, frame_kind=0x510, serialize=None, deserialize=None, root=0, tag=0)` | Call collectively with matching options and pass `None` for `items` on non-root ranks. Return a list on `root` and `None` elsewhere. Custom codecs map lists to and from bytes; the default is UTF-8 JSON. |

#### Rust API

Use the [Rust `symrs-distributed` crate](../../crates/compute/distributed/) for the transport endpoints, ordered scheduler, node-local Rayon workloads, and atomic checkpoint store.

??? info "Rust types and entry points"

    The [prelude](../../crates/compute/distributed/src/prelude.rs) exports the common communicator, local/TCP endpoints, `Codec`, `WireCodec`, scheduling and reduction types, `CheckpointStore`, `DistError` and `Result`. `LocalCommunicator` and the feature-gated `MpiCommunicator` are available under [`transport`](../../crates/compute/distributed/src/transport/mod.rs). Rust callers choose the communicator; Python symbolic batches use `LocalCluster`.

    ##### Types & Methods

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`Communicator`](../../crates/compute/distributed/src/transport/protocol/mod.rs) | Implemented by the rank endpoints below | `.rank()`, `.size()`, `.send_bytes(dest, tag, payload)`, `.recv_bytes(source, tag)`, `.broadcast_bytes(root, payload)`, `.gather_bytes(root, local)`, `.allgather_bytes(local)`, `.scatter_bytes(root, values)`, `.alltoall_bytes(values)`, `.allreduce_f64_sum(local)`, `.barrier()` |
    | [`LocalCluster`](../../crates/compute/distributed/src/transport/local.rs) | `LocalCluster::run(num_ranks, run_rank)` starts scoped ranks. | The callback takes `&LocalCommunicator`; `run` collects results in rank order. |
    | `LocalCommunicator` | Borrowed in `LocalCluster::run(...)` | Implements `Communicator` on a scoped local rank. |
    | [`TcpClusterConfig`](../../crates/compute/distributed/src/transport/tcp.rs) | `TcpClusterConfig::new(rank, addresses)`, `TcpClusterConfig::from_env()` | The environment constructor reads `SYMRS_DIST_ADDRS` (comma-separated), `SYMRS_DIST_RANK`, and `SYMRS_DIST_SIZE`. Only missing rank or size variables fall back to `SLURM_PROCID` or `SLURM_NTASKS`, respectively. |
    | `TcpCommunicator` | `TcpCommunicator::connect(config)`, `TcpCommunicator::connect_with_listener(config, listener)` | Implements `Communicator` over a TCP mesh. The second constructor takes a listener already bound to this rank’s configured address. |
    | [`MpiCommunicator<'mpi>`](../../crates/compute/distributed/src/transport/mpi/mod.rs) | `MpiCommunicator::world(universe)` borrows the MPI `Universe`. | Implements `Communicator` on a duplicate of `MPI_COMM_WORLD`; requires the `mpi` feature. |
    | [`CheckpointStore`](../../crates/compute/distributed/src/checkpoint.rs) | `CheckpointStore::new(path)` | `.save(bytes)` publishes a record; `.load()` validates and returns it; `.exists()` checks for a published path; `.remove()` succeeds if the file is already absent. |
    | [`WireWriter`](../../crates/compute/distributed/src/wire/mod.rs) | `WireWriter::new(kind)` | `.put_u8(value)`, `.put_u32(value)`, `.put_u64(value)`, `.put_f64(value)`, `.put_bytes(bytes)`; `.finish()` consumes the writer and returns the frame. |
    | `WireReader<'a>` | `WireReader::new(kind, frame)` validates and borrows the frame. | `.get_u8()`, `.get_u32()`, `.get_u64()`, `.get_f64()`, `.get_bytes()`; `.finish()` consumes the reader and checks that no fields remain. |
    | [`ScheduleMode`](../../crates/compute/distributed/src/scheduler/mod.rs) | `ScheduleMode::Static`, `ScheduleMode::Dynamic` | Assignment policy chosen by rank zero. |
    | `ScheduleOptions` | `ScheduleOptions::new(mode, chunk_size)` with `NonZeroUsize`, or `ScheduleOptions::default()` | `.with_rayon_threshold(count)` sets the minimum local parallel chunk size. |
    | `Codec<T>` | `Codec::new(encode, decode)` with function pointers `fn(&T) -> Result<Vec<u8>>` and `fn(&[u8]) -> Result<T>` | `.encode(&value)`, `.decode(bytes)`; pass a codec to either scheduler for each item or result type. |
    | [`DistributedVegasConfig`](../../crates/compute/distributed/src/workloads/vegas.rs) | `DistributedVegasConfig::new(dimensions, bins, iterations, samples_per_iteration, damping, seed)` | — |
    | [`DistributedIntegral`](../../crates/compute/distributed/src/workloads/integrate.rs) | Returned by `distributed_integrate_batch(...)` | `.outcome()` returns `&IntegrateOutcome`; `.stop()` returns `Option<IntegrateStop>`. |
    | `CommError` | Returned by transports and collectives | Match transport or collective failures, including `InvalidRank`, `PeerClosed`, and `ReductionLengthMismatch`. |
    | `WireError` | Returned by wire operations | Match format failures such as `Kind`, `Truncated`, and `Checksum`. |
    | `DistError` | Returned by checkpoint, scheduler, and workload operations | Match `Comm`, `Wire`, `Io`, `Workload`, or `Peer`; the crate’s `Result<T>` uses `DistError`. |

    ##### Free Functions

    | Function | Module & Purpose |
    | --- | --- |
    | `encode_frame(kind, payload)` | `wire`: encode opaque bytes as an owned frame. |
    | `decode_frame(frame, expected_kind)` | `wire`: check the frame and return the kind and a borrowed payload. Pass `None` to accept any kind. The body cap for both functions is `wire::MAX_PAYLOAD`. |
    | `broadcast_value`, `scatter_values`, `gather_values`, `allgather_values`, `alltoall_values` | [`collectives`](../../crates/compute/distributed/src/collectives/mod.rs): exchange Rust values using `&Codec<T>`; enforce the same root and rank ordering as their byte counterparts. |
    | `reduce_with`, `allreduce_with` | `collectives`: combine one value from each rank in an ordered tree. The fallible combine operation must be associative, but need not commute. Results are root-only or available on every rank, respectively. |
    | `distributed_map_reduce`, `distributed_race_first` | `scheduler`: reduce mapped inputs without gathering the outputs, or agree on the earliest witness and stop scheduling later rounds. |
    | `distributed_map_ordered(comm, items, item_codec, run_chunk_local, result_codec, options)` | `scheduler`: run chunk callbacks and return ordered outputs on rank zero. |
    | `distributed_rayon_map(comm, items, item_codec, run_item, result_codec, options)` | `scheduler`: map items on any communicator using a thresholded local Rayon iterator. |
    | `distributed_expr_map`, `distributed_{diff,expand,simplify,factor}_batch`, `distributed_eval_grid` | [`workloads::symbolic`](../../crates/compute/distributed/src/workloads/symbolic.rs): exact transforms and compiled numerical evaluation. |
    | `distributed_{smt,presburger,sequent,tutte}_batch` | [`workloads::reasoning`](../../crates/compute/distributed/src/workloads/reasoning/mod.rs): batch SMT, integer decision, sequent decision, and graph polynomials. |
    | `distributed_smt_portfolio` | `workloads::reasoning`: race strategies for a single root-owned formula and return a certified backend and decision, if one was found. |
    | `distributed_zp64_crt_batch(comm, primes, evaluate, options)` | `workloads::modular`: recover integer residues and their common modulus. |
    | `distributed_vegas_integrate(comm, config, integrand, checkpoint)` | `workloads::vegas`: adapt the importance map and optionally resume iterations. Pass `None` for `config` and `checkpoint` on workers. |
    | `distributed_zp64_reconstruct(comm, primes, evaluate, options)` | [`workloads::modular`](../../crates/compute/distributed/src/workloads/modular/mod.rs): lift custom prime-field images. Pass an empty `primes` slice on workers. |
    | `distributed_modular_linear_solve(comm, triplets, rhs, primes, options)` | `workloads::modular`: solve and certify a sparse rational system. Pass empty input slices on workers. |
    | `distributed_flow_evaluate(comm, evaluator, root_seed, destinations, schedule)` | [`workloads::hep_flow`](../../crates/compute/distributed/src/workloads/hep_flow.rs): evaluate destinations from one seed; return ordered `FlowEvaluation` pairs on rank zero. |
    | `distributed_integrate_batch(comm, items, options, schedule)` | `workloads::integrate`: return ordered `DistributedIntegral` results on rank zero. |
    | `distributed_groebner_batch(comm, ideals, schedule)` | `workloads::symbolic`: reduce independent polynomial ideals over the rationals. |
    | `distributed_ibp_sweep(comm, system, targets, kinematics, schedule)` | `workloads::hep_ibp`: return exact, specialized IBP reductions. |
    | `distributed_sparse_jacobian_grid`, `distributed_sparse_hessian_grid` | `workloads::sparse_ad`: evaluate ordered sparse derivative grids. |
    | `distributed_nlp_multistart` | `workloads::sparse_ad`: choose the best feasible converged start via map–reduce. |

### Rust Usage

??? info "Rust examples"

    #### Reduce exact integer squares without gathering the squares

    Add `num-bigint` and `symrs-distributed` to a Rust binary. With $n=100$ the expected result is $\sum_{k=1}^{n}k^2=n(n+1)(2n+1)/6=338350$. Rank zero supplies the integers; every rank returns a partial sum up the tree.

    ```rust
    use num_bigint::BigInt;
    use symrs_distributed::prelude::*;
    use symrs_distributed::scheduler::distributed_map_reduce;

    fn main() -> Result<()> {
        let items: Vec<_> = (1..=100).map(BigInt::from).collect();
        let ranks = LocalCluster::run(4, |comm| {
            let local = if comm.rank() == 0 { items.as_slice() } else { &[] };
            distributed_map_reduce(comm, local, BigInt::CODEC, |x| Ok(x * x),
                Reduction::new(BigInt::CODEC, BigInt::default, |a, b| Ok(a + b)),
                &ScheduleOptions::default())
        });
        for (rank, result) in ranks.into_iter().enumerate() {
            assert_eq!(result?, (rank == 0).then(|| BigInt::from(338_350)));
        }
        Ok(())
    }
    ```

    #### Checkpoint a typed record

    Use `CheckpointStore` to publish an application record atomically. It treats the record as opaque; `WireReader` checks the application’s kind and field layout separately. Run this in a fresh directory; it writes `result.checkpoint` there.

    ```rust
    use symrs_distributed::{
        CheckpointStore, Result,
        wire::{WireReader, WireWriter},
    };

    fn main() -> Result<()> {
        const RESULT_KIND: u16 = 0x600;
        let store = CheckpointStore::new("result.checkpoint");

        let mut record = WireWriter::new(RESULT_KIND);
        record.put_u64(2_048)?;
        record.put_f64(0.125)?;
        store.save(&record.finish())?;

        let frame = store.load()?;
        let mut record = WireReader::new(RESULT_KIND, &frame)?;
        assert_eq!(record.get_u64()?, 2_048);
        assert_eq!(record.get_f64()?, 0.125);
        record.finish()?;
        Ok(())
    }
    ```

### Verification, Benchmarks & Demos

The [Rust kernel benchmark report](../BENCHMARKS.md) gives the thread counts and workload sizes behind the figure’s node-local measurements.

Run from the repository root with the Python native extension built in the source package:

```sh
cargo test -p symrs-distributed
PYTHONPATH=python .venv/bin/python -m pytest -q python/tests/test_distributed.py
```

| Test source | What it checks |
| --- | --- |
| [distributed_cluster.rs](../../crates/compute/distributed/tests/distributed_cluster.rs) | Local/TCP collective agreement, ordered static and dynamic maps, scheduler reuse after failures, wire rejection, and ignoring unpublished checkpoint writes. |
| [codecs.rs](../../crates/compute/distributed/tests/codecs.rs), [symbolic.rs](../../crates/compute/distributed/tests/symbolic.rs) | Exact wire identity, corrupt and oversized records, ordered expression transforms and compiled grids. |
| [typed_collectives.rs](../../crates/compute/distributed/tests/typed_collectives.rs), [skeletons.rs](../../crates/compute/distributed/tests/skeletons.rs) | Typed exchanges, noncommutative rank ordering, collective failure agreement, map-reduce and cooperative race termination. |
| [reasoning.rs](../../crates/compute/distributed/tests/reasoning.rs) | Compare distributed decisions and Tutte polynomials against their sequential engines. |
| [distributed_modular.rs](../../crates/compute/distributed/tests/distributed_modular.rs) | A known sparse rational solution is recovered exactly at one and four ranks. A congruent but wrong lift fails the exact equation check on every rank. |
| [distributed_vegas.rs](../../crates/compute/distributed/tests/distributed_vegas.rs) | Analytic polynomial and exponential integrals on one and four ranks, adaptation, failures for invalid integrands, and equality of resumed and uninterrupted runs. |
| [sparse_ad.rs](../../crates/compute/distributed/tests/sparse_ad.rs), [hep_ibp.rs](../../crates/compute/distributed/tests/hep_ibp.rs) | Compare distributed sparse derivatives, multi-start selection and exact pointwise IBP reductions to their domain engines. |
| [tcp_workloads.rs](../../crates/compute/distributed/tests/tcp_workloads.rs) | Equal-mass bubble and massless sunrise flow against analytic references and bitwise local/TCP agreement; exact equality of integration outcomes and stop reasons against the local batch. |
| [test_distributed.py](../../python/tests/test_distributed.py) | Wire layout and bounds, typed and native snapshot round trips, ordering and failure propagation using an in-process mpi4py-compatible test communicator. It does not launch MPI. |

These analytic and exact comparisons are the distributed regression oracles. There is no separate distributed oracle runner, Cargo benchmark target, or Python MPI demo in the repository. The native [MPI smoke example](../../crates/compute/distributed/examples/mpi_smoke.rs) checks logical tags, collectives, and ordered Rayon scheduling on at least two ranks:

```sh
cargo build -p symrs-distributed --features mpi --example mpi_smoke
mpiexec -n 4 target/debug/examples/mpi_smoke
```

[Documentation Index](../README.md)