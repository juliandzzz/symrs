# symrs-distributed

Run independent CAS workloads on multiple ranks, with Rayon for compute within
each rank. The default build needs no MPI installation: use `LocalCluster` for
in-process tests or `TcpCommunicator` for separate processes on a trusted network.
The optional `mpi` feature adds a native backend for clusters with system MPI.

## Try it locally

```rust
use symrs_distributed::prelude::*;

let totals = LocalCluster::run(4, |comm| {
    comm.allreduce_f64_sum(&[comm.rank() as f64]).unwrap()
});
assert_eq!(totals, vec![vec![6.0]; 4]);
```

Run `cargo test -p symrs-distributed` to exercise local ranks, independent TCP
sockets, checkpoint resume, and the workloads.

## Run on a cluster

All ranks must enter collectives and workloads in the same order. Only rank zero
provides root-owned data and receives final workload results. Keep communication
on the rank’s main thread; Rayon callbacks do the computation and must not call
back into the communicator. Set `RAYON_NUM_THREADS` to match the CPU allocation
per rank rather than the number of cores on the node.

### TCP without MPI

In your application, construct the communication endpoint with
`TcpCommunicator::connect(TcpClusterConfig::from_env()?)?`. Set `SYMRS_DIST_ADDRS`
on every rank to the same comma-separated list of numeric `IP:port` endpoints,
in rank order. Each endpoint must be bindable on its rank’s node and reachable
from all other nodes. Outside a launcher, set `SYMRS_DIST_RANK` (zero-based) and
`SYMRS_DIST_SIZE` for each process; under Slurm they default to `SLURM_PROCID` and
`SLURM_NTASKS`.

For example, in a Slurm allocation with one rank per node, replace the example
addresses with those of the allocated nodes in task order:

```sh
export SYMRS_DIST_ADDRS=192.0.2.10:7500,192.0.2.11:7500
export RAYON_NUM_THREADS=8
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=8 ./my-symrs-job
```

TCP opens one connection per pair of ranks. It is not authenticated or encrypted:
use an isolated job network. The checksum detects corruption, not tampering.

### Open MPI, MPICH, or a site-provided MPI

Build with the site’s MPI development tools and `libclang` available. Initialize
with `mpi::initialize_with_threading(mpi::Threading::Funneled)` (or stronger),
check the provided thread level, and create `transport::MpiCommunicator::world`
on the thread that initialized MPI. Each rank must participate in this call;
it duplicates `MPI_COMM_WORLD` to isolate the library’s messages. Use the same
MPI implementation at build and launch time.

```sh
cargo build -p symrs-examples --features mpi --example mpi_smoke
RAYON_NUM_THREADS=2 mpirun --oversubscribe -np 4 target/debug/examples/mpi_smoke
# In a Slurm allocation, if the site exposes Open MPI via its PMIx plugin:
RAYON_NUM_THREADS=2 srun --mpi=pmix -n 4 -c 2 target/debug/examples/mpi_smoke
```

## Choose the right level

1. **Transport** (`transport`): move bytes with point-to-point calls or broadcast, scatter, gather, allgather, all-to-all, barrier and binary64 sum. Local/TCP endpoints use tree broadcast, barrier and reduction; MPI endpoints call native MPI collectives. A floating-point sum can round differently from a sequential fold or on a different MPI implementation.
2. **Typed collectives** (`collectives`): pass a `Codec<T>` to `broadcast_value`, `scatter_values`, `gather_values`, `allgather_values` or `alltoall_values`. `reduce_with` and `allreduce_with` merge adjacent rank intervals in a tree of logarithmic depth. They preserve rank order, so an exact associative operation need not be commutative.
3. **Schedulers** (`scheduler`): map independent items, combine local folds with `distributed_map_reduce`, or use `distributed_race_first` to agree on the earliest successful candidate and skip later rounds. Only item computation runs on Rayon.
4. **CAS workloads** (`workloads`): use a ready-made symbolic, numerical, modular, reasoning or physics operation as described below.

## Workloads and reproducibility

| Workload | What the ranks do | What rank zero returns |
| --- | --- | --- |
| `symbolic::distributed_expr_map`, `distributed_{diff,expand,simplify,factor}_batch` | Apply an exact expression transform per item. | Ordered expressions, including any domain conditions. |
| `symbolic::distributed_eval_grid` | Compile one `OptimizedProgram` per rank and evaluate points with the declared coordinate order. | Ordered binary64 values. |
| `symbolic::distributed_groebner_batch` | Solve an independent polynomial ideal per item over the rationals. | Reduced lexicographic bases in input order. |
| `reasoning::distributed_{smt,presburger,sequent,tutte}_batch` | Solve SMT queries, decide closed Presburger formulas or sequents, or compute graph polynomials. | Ordered decisions/statuses or exact Tutte polynomials. |
| `reasoning::distributed_smt_portfolio` | Race SMT strategies on one root-owned formula, in synchronized rounds. | All ranks obtain the first conclusive backend in input order, or no decision. |
| `modular::distributed_zp64_crt_batch` | Evaluate fixed-width residue vectors at distinct primes; an evaluator can skip unusable images. | Canonical integer residues and the product of the usable primes. |
| `distributed_vegas_integrate` | Draw independent importance samples on the unit hypercube and merge bin training before adapting the next grid. | Integral estimate and uncertainty; can resume with `CheckpointStore`. |
| `distributed_modular_linear_solve` | Solve a sparse rational system modulo independent primes; skip unusable images. | CRT/Wang reconstruction certified by exact substitution into the original system. |
| `distributed_zp64_reconstruct` | Evaluate a caller-provided vector of finite-field residues at each prime. | Bounded rational reconstruction of the residues, without a certificate for the caller’s problem. |
| `distributed_blackbox_reconstruct` | Evaluate ordered point batches in the current prime field; return `None` at poles. | Multivariate rational functions checked on fresh fields, not an exact identity proof. |
| `distributed_sparse_rational_solve` | Compile the broadcast system once per prime and solve full-column-rank specializations. | A rational-function solution certified by exact substitution. |
| `distributed_compact_poly_gcd`, `distributed_compact_poly_gcd_batch` | Distribute modular images of one pair or independent input pairs. The `_with_limits` variants broadcast rank zero’s `GcdLimits`. | Certified integer GCD or ordered batch of GCDs. |
| `distributed_flow_evaluate` | Evaluate caller-supplied, identical differential systems from one broadcast `BoundarySeed`, optionally selected from a `BoundaryCache`. | Ordered Laurent expansions and absolute error estimates. |
| `hep_ibp::distributed_ibp_sweep` | Reduce a common IBP system at independent exact kinematic points. | Ordered master integrals and rational-function reductions. |
| `sparse_ad::distributed_sparse_jacobian_grid`, `distributed_sparse_hessian_grid` | Evaluate a derivative plan on independent coordinate rows. | One sparse pattern and the ordered numerical values for each point. |
| `sparse_ad::distributed_nlp_multistart` | Solve from independent starting points and tree-reduce the candidates. | Best eligible solution, breaking objective ties by input order. |
| `distributed_integrate_batch` | Run the standard rule integrator on binary `(Expr, Symbol)` inputs. | Ordered exact outcomes and stop reasons; no rule traces or verification reports. |

These drivers live in `workloads::{symbolic, reasoning, modular, hep_flow, hep_ibp, sparse_ad, integrate, vegas}`.
Use `scheduler::distributed_rayon_map` for a new independent item operation,
or `scheduler::distributed_map_ordered` for custom chunk processing. The item
scheduler uses `par_iter` when a chunk reaches the local Rayon threshold (8 by
default; set it with `ScheduleOptions::with_rayon_threshold`). Static scheduling
assigns balanced contiguous partitions including rank zero; dynamic scheduling
hands the next chunk to the first available worker and reserves rank zero for
dispatch when there are multiple ranks. Both restore input order independently
of completion order. Select chunk sizes that fit the wire limit and amortize
message overhead. Remote integration inputs and results use bounded canonical
binary expression frames, not a text serializer.

VEGAS is reproducible for a fixed rank count, seed, and numerical environment,
not bitwise across different rank counts. A checkpoint records the last fully
completed iteration and can be reopened with the same rank count, integrand,
and sampling configuration. Checkpoint publication is atomic on filesystems
with atomic same-directory rename; only rank zero writes it. A lost rank may
leave peers blocked. Use the launcher to terminate the failed job and restart
it from a checkpoint; the scheduler does not reschedule failed ranks.

## Typed expressions and Python

The `prelude` provides the communicator, local/TCP endpoints, checkpoint store,
scheduling and reduction types, `DistError`, `Result`, `Codec` and `WireCodec`.
Use `T::CODEC` for a canonical typed frame. Built-ins include `BigInt`,
`BigRational`, `Symbol`, `Expr` (including conditions), `Polynomial`,
`RationalFunction`, `CompactPoly`, `CompactGcdImage`, `GcdLimits`,
`UniPolynomial`, `u64`, `f64`, `String`, and their `Vec`, `Option`, ordered map, pair and `Result`
compositions. `wire::codecs` also provides named constructors. For example,
`Vec::<Expr>::CODEC.encode(&expressions)?` creates a complete
frame; `.decode(bytes)?` checks the type, frame, lengths and depth before
returning values. Canonical values have additional per-value budgets (depth 128,
one million aggregate slots/nodes, 64 KiB per integer magnitude). Symbol names
are included; rank-local registry configuration is not.

Python uses the same expression-batch format and exposes local ranks without MPI:

```python
from symrs import Symbol, distributed as dist

x = Symbol("x")
assert dist.decode_expr_batch(dist.encode_expr_batch([x**3])) == [x**3]
assert dist.distributed_diff_batch([x**3], x, ranks=2) == [3*x**2]
assert dist.distributed_eval_grid(x**2, [x], [[3.0], [2.0]]) == [9.0, 4.0]
```

`distributed_expand_batch`, `distributed_simplify_batch` and
`distributed_factor_batch` use the same local scheduler. `distributed_integrate_batch`
returns solved or partial primitives (`None` when unsolved). For solver and graph
sweeps, use `distributed_smt_batch`, `distributed_smt_portfolio`,
`distributed_presburger_batch` and `distributed_tutte_batch`. All release the
GIL for the Rust work. See the
[Distributed HPC guide](../../../docs/compute/distributed_hpc.md) for signatures,
solver limits, transport guarantees and mpi4py interoperability.

## Raw bytes and `mpi4py`

`wire::WireWriter` and `wire::WireReader` use a little-endian `SYMR` frame:
4-byte magic, `u16` version (`1`), `u16` application kind, `u32` body length,
`u64` FNV-1a checksum, and at most 64 MiB of body. The hash covers the first
12 header bytes followed by the body. `put_bytes` prefixes a byte string with a
`u32` length; `f64` values use IEEE-754 bits.

For Rust/Python point-to-point interoperation with **the `MpiCommunicator`**
backend, Python must also participate in the `MPI_COMM_WORLD` duplication, use
raw `MPI.UINT8_T` buffers, and append the little-endian logical `u32` tag at the
end of the payload. Physical MPI tag `0` is used on the duplicated communicator.
Do not use pickle-based `comm.send` or `comm.recv` with that endpoint. Reserve
logical tags `0xffff_d000` and above for the library’s own protocols.

```python
import struct
from mpi4py import MPI

def symr_frame(kind, body):
    header = struct.pack("<4sHHI", b"SYMR", 1, kind, len(body))
    checksum = 0xcbf29ce484222325
    for byte in header + body:
        checksum = ((checksum ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    return header + struct.pack("<Q", checksum) + body

# Match MpiCommunicator::world at the same collective position on all ranks.
endpoint = MPI.COMM_WORLD.Dup()
frame = symr_frame(7, struct.pack("<d", 3.5))
endpoint.Send([frame + struct.pack("<I", 42), MPI.UINT8_T], dest=1, tag=0)
```

The Rust peer receives `(source, 42, frame)` via `recv_bytes`. This example is
a point-to-point exchange, not a Python implementation of the workload or
collective protocols. To receive on the Python peer, probe for physical tag `0`,
allocate the reported byte count, and split off the last four bytes.

For repository development and architectural boundaries, see [AGENTS.md](../../../AGENTS.md).
