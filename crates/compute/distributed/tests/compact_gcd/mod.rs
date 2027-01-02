//! The same exact-result contract on local, TCP and MPI communicators.

use num_bigint::BigInt;
use symrs_algebra::modular::{PrimePool, large_primes};
use symrs_algebra::{CompactPoly, PackedMonomial, SmallInt};
use symrs_core::Symbol;
use symrs_distributed::Communicator;
use symrs_distributed::scheduler::ScheduleOptions;
use symrs_distributed::workloads::modular::{
    distributed_compact_poly_gcd, distributed_compact_poly_gcd_batch,
};

pub fn check_workloads(comm: &impl Communicator, options: &ScheduleOptions) {
    let root = comm.rank() == 0;
    let (pair, expected) = fixture(201, 4);
    let pairs = [
        (CompactPoly::default(), pair.1.clone()),
        (CompactPoly::default(), CompactPoly::default()),
        pair.clone(),
        (pair.0.clone(), pair.0.neg()),
    ];
    let batch =
        distributed_compact_poly_gcd_batch(comm, if root { &pairs } else { &[] }, options).unwrap();
    assert_eq!(
        batch,
        root.then(|| vec![
            pair.1.clone(),
            CompactPoly::default(),
            expected.clone(),
            pair.0.neg()
        ]),
    );

    // Four large primes are needed; 2 annihilates the leading coefficient.
    let primes: Vec<_> = std::iter::once(2).chain(large_primes(4)).collect();
    let pool = PrimePool::new(&primes).unwrap();
    let gcd = distributed_compact_poly_gcd(comm, root.then_some((&pair, &pool)), options).unwrap();
    assert_eq!(gcd, root.then_some(expected));
}

/// Inputs are -6 (x + 2^(bits-n)) g and 9 (y + 2^(bits-n)) g, with primitive g = (2x + 3y + 1)^n + 2^bits.
pub fn fixture(bits: usize, n: u32) -> ((CompactPoly, CompactPoly), CompactPoly) {
    let polynomial = |terms: Vec<([u32; 2], SmallInt)>| {
        CompactPoly::from_sorted_terms(
            vec![Symbol::new("x"), Symbol::new("y")],
            terms
                .into_iter()
                .map(|(e, c)| (PackedMonomial::new(&e), c))
                .collect(),
        )
        .unwrap()
    };
    let g = polynomial(vec![
        ([1, 0], 2.into()),
        ([0, 1], 3.into()),
        ([0, 0], 1.into()),
    ])
    .pow(n)
    .unwrap()
    .add(&polynomial(vec![(
        [0, 0],
        (BigInt::from(1) << bits).into(),
    )]));
    let cofactor_shift: SmallInt = (BigInt::from(1) << (bits - n as usize)).into();
    let a = polynomial(vec![([1, 0], 1.into()), ([0, 0], cofactor_shift.clone())]);
    let b = polynomial(vec![([0, 1], 1.into()), ([0, 0], cofactor_shift)]);
    let left = a.mul(&g).unwrap().scale(&(-6).into());
    let right = b.mul(&g).unwrap().scale(&9.into());
    ((left, right), g.scale(&3.into()))
}
