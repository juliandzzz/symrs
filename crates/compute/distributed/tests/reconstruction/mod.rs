//! Shared numerical contracts for local, TCP and MPI communicators.

use std::collections::BTreeMap;
use std::sync::Mutex;

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::{BlackBoxReconstructLimits, RationalFunction, SparseRationalFunctionMatrix};
use symrs_core::Symbol;
use symrs_distributed::Communicator;
use symrs_distributed::scheduler::ScheduleOptions;
use symrs_distributed::workloads::modular::{
    distributed_blackbox_reconstruct, distributed_sparse_rational_solve,
};

pub fn check_blackbox(
    comm: &impl Communicator,
    options: &ScheduleOptions,
    n: usize,
    degree: u32,
) -> BTreeMap<u64, usize> {
    let root = comm.rank() == 0;
    let variables: Vec<_> = (0..n).rev().map(|i| Symbol::new(format!("x{i}"))).collect();
    let counts = Mutex::new(BTreeMap::new());
    let limits = BlackBoxReconstructLimits::new(16, degree + 1).with_max_terms(4);
    let result = distributed_blackbox_reconstruct(
        comm,
        if root { &variables } else { &[] },
        if root { 2 } else { 0 },
        if root {
            limits
        } else {
            limits.with_max_primes(0)
        },
        |f, x| {
            *counts
                .lock()
                .unwrap()
                .entry(f.characteristic())
                .or_default() += 1;
            let wide = f.pow(2, 108);
            let Some(c) = f.div(f.add(wide, 3), f.add(wide, 17)) else {
                return Ok(None);
            };
            let mixed = x.iter().copied().fold(1, |a, b| f.mul(a, b));
            let numerator = f.add(f.add(f.pow(x[0], u64::from(degree)), mixed), c);
            Ok(f.div(numerator, f.add(x[1], x[n - 1]))
                .map(|q| vec![q, f.sub(mixed, x[1])]))
        },
        options,
    )
    .unwrap();
    let expected = root.then(|| {
        let x: Vec<_> = variables
            .into_iter()
            .map(RationalFunction::variable)
            .collect();
        let wide = BigInt::from(1) << 108u32;
        let c = RationalFunction::from_rational(BigRational::new(&wide + 3, &wide + 17));
        let mixed = x
            .iter()
            .fold(RationalFunction::one(), |a, b| a.mul(b).unwrap());
        let num = x[0]
            .pow(degree)
            .unwrap()
            .add(&mixed)
            .unwrap()
            .add(&c)
            .unwrap();
        let den = x[1].add(&x[n - 1]).unwrap();
        vec![num.div(&den).unwrap(), mixed.sub(&x[1]).unwrap()]
    });
    assert_eq!(result, expected);
    counts.into_inner().unwrap()
}

pub fn check_sparse(comm: &impl Communicator, options: &ScheduleOptions, n: usize) {
    let input = (comm.rank() == 0).then(|| sparse_system(n));
    let result = distributed_sparse_rational_solve(
        comm,
        input
            .as_ref()
            .map(|(matrix, rhs, _)| (matrix, rhs.as_slice(), BlackBoxReconstructLimits::new(8, 3))),
        options,
    )
    .unwrap();
    if let Some((matrix, rhs, expected)) = input {
        let solution = result.unwrap();
        assert_eq!(solution, expected);
        let mut product = vec![RationalFunction::zero(); n];
        for (i, j, value) in matrix.iter_nonzero() {
            product[i] = product[i].add(&value.mul(&solution[j]).unwrap()).unwrap();
        }
        assert_eq!(product, rhs);
    } else {
        assert!(result.is_none());
    }
}

fn sparse_system(
    n: usize,
) -> (
    SparseRationalFunctionMatrix,
    Vec<RationalFunction>,
    Vec<RationalFunction>,
) {
    let x = ["a", "b", "c", "d"].map(|s| RationalFunction::variable(Symbol::new(s)));
    let denominator = x[0].add(&x[3]).unwrap();
    let mut entries = Vec::new();
    let mut rhs = Vec::new();
    let mut expected = Vec::new();
    for i in 0..n {
        let diagonal = &x[i % 4];
        let next = &x[(i + 1) % 4];
        entries.push((i, i, diagonal.reciprocal().unwrap()));
        let mut numerator = diagonal.clone();
        if i + 1 < n {
            entries.push((i, i + 1, next.div(diagonal).unwrap()));
            numerator = numerator.add(&next.pow(2).unwrap()).unwrap();
        }
        rhs.push(numerator.div(&diagonal.mul(&denominator).unwrap()).unwrap());
        expected.push(diagonal.div(&denominator).unwrap());
    }
    (
        SparseRationalFunctionMatrix::from_triplets(n, n, entries).unwrap(),
        rhs,
        expected,
    )
}
