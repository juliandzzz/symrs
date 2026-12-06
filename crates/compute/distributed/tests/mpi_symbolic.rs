#![cfg(feature = "mpi")]

use std::num::NonZeroUsize;

use mpi::environment::Threading;
use symrs_algebra::Polynomial;
use symrs_core::{Expr, Symbol};
use symrs_distributed::scheduler::{ScheduleMode, ScheduleOptions};
use symrs_distributed::transport::{Communicator, MpiCommunicator};
use symrs_distributed::workloads::symbolic::{distributed_eval_grid, distributed_groebner_batch};

/// Run the test binary under `mpirun -np N` to exercise cross-process dispatch.
#[test]
fn compiled_grid_and_polynomial_bases_preserve_order_on_mpi_ranks() {
    let (universe, provided) = mpi::initialize_with_threading(Threading::Funneled).unwrap();
    assert!(provided >= Threading::Funneled);
    let comm = MpiCommunicator::world(&universe);
    let x = Symbol::new("x");
    let expr = Expr::pow(Expr::symbol(&x), 2).unwrap();
    let points: Vec<_> = (0..100).rev().map(|x| vec![f64::from(x)]).collect();
    for mode in [ScheduleMode::Static, ScheduleMode::Dynamic] {
        let options = ScheduleOptions::new(mode, NonZeroUsize::new(8).unwrap());
        let inputs = if comm.rank() == 0 { &points[..] } else { &[] };
        let got = distributed_eval_grid(&comm, &expr, std::slice::from_ref(&x), inputs, &options)
            .unwrap();
        assert_eq!(
            got,
            (comm.rank() == 0).then(|| points.iter().map(|p| p[0] * p[0]).collect())
        );
    }
    let poly = Polynomial::from_expr(&Expr::symbol(&x)).unwrap();
    let ideals = [
        vec![],
        vec![poly.clone()],
        vec![poly.clone(), Polynomial::one()],
    ];
    let root = comm.rank() == 0;
    let bases = distributed_groebner_batch(
        &comm,
        if root { &ideals[..] } else { &[] },
        &ScheduleOptions::default(),
    )
    .unwrap();
    assert_eq!(
        bases,
        root.then(|| vec![vec![], vec![poly], vec![Polynomial::one()]])
    );
}
