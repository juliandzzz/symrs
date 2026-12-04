use symrs::substitute;

use super::*;

#[test]
fn composed_parallelism_matches_per_rank_gemms_residuals_and_ring() {
    let sharded = training_run(true)
        .costs()
        .unwrap()
        .rank_microbatch(0)
        .unwrap();
    let replicated = training_run(false)
        .costs()
        .unwrap()
        .rank_microbatch(0)
        .unwrap();

    // Per block and rank, QKV/QKᵀ/PV/O/FF-in/FF-out cost 192+64+64+64+128+128 FLOPs.
    // Their forward read sizes are 40+16+24+16+32+32; writes are 24+16+8+16+16+16.
    // Thus streamed GEMM traffic is 160 reads / 96 writes, or 352 / 160 in backward.
    assert_eq!(sharded.forward.flops, Expr::integer(1312));
    assert_eq!(replicated.forward.flops, Expr::integer(1344));
    assert_eq!(sharded.backward.flops, Expr::integer(2560));
    assert_eq!(replicated.backward.flops, sharded.backward.flops);
    assert_eq!(sharded.forward.hbm_read_bytes, Expr::integer(768));
    assert_eq!(sharded.forward.hbm_write_bytes, Expr::integer(448));
    assert_eq!(sharded.backward.hbm_read_bytes, Expr::integer(1472));
    assert_eq!(sharded.backward.hbm_write_bytes, Expr::integer(768));
    assert_eq!(replicated.forward.hbm_read_bytes, Expr::integer(896));
    assert_eq!(replicated.forward.hbm_write_bytes, Expr::integer(512));

    assert_ring(&sharded.tensor_per_phase, [0, 4, 4, 8, 128]);
    assert_ring(&replicated.tensor_per_phase, [4, 0, 0, 8, 128]);
    assert_pipeline(&sharded.pipeline_forward, [1, 0, 16, 0]);
    assert_pipeline(&sharded.pipeline_backward, [0, 1, 0, 16]);
    assert_pipeline(&replicated.pipeline_forward, [1, 0, 32, 0]);
}

#[test]
fn interior_endpoints_and_global_step_count_each_send_and_receive_once() {
    let mut run = training_run(true);
    run.layers = Expr::integer(6);
    run.pipeline_parallel = degree(3);
    let costs = run.costs().unwrap();
    let interior = costs.rank_microbatch(1).unwrap();
    assert_pipeline(&interior.pipeline_forward, [1, 1, 16, 16]);
    assert_pipeline(&interior.pipeline_backward, [1, 1, 16, 16]);
    let last = costs.rank_microbatch(2).unwrap();
    assert_pipeline(&last.pipeline_forward, [0, 1, 0, 16]);
    assert_pipeline(&last.pipeline_backward, [1, 0, 16, 0]);

    let step = costs.global_step();
    assert_eq!(step.forward.flops, Expr::integer(23_616));
    assert_eq!(step.backward.hbm_write_bytes, Expr::integer(13_824));
    assert_ring(&step.tensor_per_phase, [0, 72, 72, 144, 2304]);
    assert_pipeline(&step.pipeline_forward, [12, 12, 192, 192]);
    assert_pipeline(&step.pipeline_backward, [12, 12, 192, 192]);
    assert!(matches!(
        costs.rank_microbatch(3),
        Err(RooflineError::StageOutOfRange {
            stage: 3,
            stages: 3
        })
    ));
}

#[test]
fn four_rank_ring_uses_three_rounds_per_half_collective() {
    let mut run = training_run(false);
    run.layers = Expr::integer(1);
    run.heads = Expr::integer(4);
    run.tensor_parallel = degree(4);
    run.pipeline_parallel = degree(1);
    let rank = run.costs().unwrap().rank_microbatch(0).unwrap();
    assert_ring(&rank.tensor_per_phase, [2, 0, 0, 12, 96]);
    assert_pipeline(&rank.pipeline_forward, [0; 4]);
    run.sequence_parallel = true;
    let rank = run.costs().unwrap().rank_microbatch(0).unwrap();
    assert_ring(&rank.tensor_per_phase, [0, 2, 2, 12, 96]);
}

#[test]
fn singleton_mesh_elides_identity_collectives_and_has_no_bubble() {
    let mut run = training_run(true);
    run.tensor_parallel = degree(1);
    run.pipeline_parallel = degree(1);
    let costs = run.costs().unwrap();
    let rank = costs.rank_microbatch(0).unwrap();
    assert_ring(&rank.tensor_per_phase, [0; 5]);
    assert_pipeline(&rank.pipeline_forward, [0; 4]);
    assert_pipeline(&rank.pipeline_backward, [0; 4]);
    let roofline = costs.ideal_overlap(&rates(1, 1024, 1)).unwrap();
    assert_eq!(roofline.forward.network, Expr::integer(0));
    assert_eq!(roofline.bubble_fraction, Expr::integer(0));
    assert_eq!(roofline.step_seconds, Expr::integer(46_464));
}

#[test]
fn overlap_takes_the_largest_service_in_each_phase_not_the_sum() {
    let costs = training_run(true).costs().unwrap();
    for (rates, seconds) in [
        (rates(1, 1024, 1024), 15_488),
        (rates(1024, 1, 1024), 13_824),
        (rates(1024, 1024, 1), 1152),
    ] {
        let roofline = costs.ideal_overlap(&rates).unwrap();
        assert_eq!(roofline.step_seconds, Expr::integer(seconds));
        assert_eq!(roofline.bubble_fraction, Expr::rational(1, 4).unwrap());
    }
}

#[test]
fn symbolic_roofline_specializes_exactly_with_different_phase_bottlenecks() {
    let hidden = Expr::symbol("H");
    let microbatches = Expr::symbol("M");
    let bandwidth = Expr::symbol("B_net");
    let mut run = training_run(true);
    run.hidden = hidden.clone();
    run.microbatches = microbatches.clone();
    let rates = Rates {
        network: bandwidth.clone(),
        ..rates(1, 2, 1)
    };
    let roofline = run.costs().unwrap().ideal_overlap(&rates).unwrap();
    let values = [
        (hidden, Expr::integer(4)),
        (microbatches, Expr::integer(3)),
        (bandwidth, Expr::rational(7, 64).unwrap()),
    ];
    let specialize = |expr: &Expr| substitute(expr, &values.iter().cloned().collect()).unwrap();
    assert_eq!(
        specialize(&roofline.forward.compute).as_rational(),
        Some(&BigRational::from_integer(1312.into()))
    );
    assert_eq!(
        specialize(&roofline.forward.network).as_rational(),
        Some(&BigRational::new(9216.into(), 7.into()))
    );
    // Network dominates forward; compute dominates backward.
    assert_eq!(
        specialize(&roofline.step_seconds).as_rational(),
        Some(&BigRational::new(108_544.into(), 7.into()))
    );
    assert_eq!(
        specialize(&roofline.bubble_fraction).as_rational(),
        Some(&BigRational::new(1.into(), 4.into()))
    );
}

#[test]
fn uneven_partitions_and_nonpositive_or_fractional_counts_are_rejected() {
    for (run, field) in [
        (
            TrainingRun {
                layers: Expr::integer(3),
                ..training_run(false)
            },
            "layers",
        ),
        (
            TrainingRun {
                hidden: Expr::integer(3),
                ..training_run(false)
            },
            "hidden",
        ),
        (
            TrainingRun {
                heads: Expr::integer(1),
                ..training_run(false)
            },
            "heads",
        ),
        (
            TrainingRun {
                feed_forward: Expr::integer(7),
                ..training_run(false)
            },
            "feed_forward",
        ),
        (
            TrainingRun {
                sequence: Expr::integer(3),
                ..training_run(true)
            },
            "sequence",
        ),
    ] {
        assert!(
            matches!(run.costs(), Err(RooflineError::Indivisible { dimension, .. }) if dimension == field)
        );
    }
    let mut run = training_run(false);
    run.sequence = Expr::integer(3);
    assert!(run.costs().is_ok());
    run.microbatches = Expr::rational(1, 2).unwrap();
    assert!(matches!(
        run.costs(),
        Err(RooflineError::InvalidScalar {
            field: "microbatches",
            ..
        })
    ));
    run.microbatches = Expr::integer(0);
    assert!(matches!(
        run.costs(),
        Err(RooflineError::InvalidScalar {
            field: "microbatches",
            ..
        })
    ));
    run.microbatches = Expr::integer(1);
    run.bytes_per_element = Expr::integer(-1);
    assert!(matches!(
        run.costs(),
        Err(RooflineError::InvalidScalar {
            field: "bytes_per_element",
            ..
        })
    ));
    run.bytes_per_element = Expr::rational(1, 2).unwrap();
    let costs = run.costs().unwrap();
    assert!(matches!(
        costs.ideal_overlap(&rates(1, 1, 0)),
        Err(RooflineError::InvalidScalar {
            field: "network",
            ..
        })
    ));
}

fn training_run(sequence_parallel: bool) -> TrainingRun {
    TrainingRun {
        layers: Expr::integer(4),
        hidden: Expr::integer(4),
        feed_forward: Expr::integer(8),
        heads: Expr::integer(2),
        sequence: Expr::integer(4),
        microbatch_size: Expr::integer(1),
        microbatches: Expr::integer(3),
        bytes_per_element: Expr::integer(2),
        tensor_parallel: degree(2),
        pipeline_parallel: degree(2),
        sequence_parallel,
    }
}

fn rates(compute: u32, hbm: u32, network: u32) -> Rates {
    Rates {
        compute: Expr::integer(compute),
        hbm: Expr::integer(hbm),
        network: Expr::integer(network),
    }
}

fn degree(value: u64) -> NonZeroU64 {
    NonZeroU64::new(value).unwrap()
}

fn assert_ring(traffic: &RingTraffic, expected: [u32; 5]) {
    assert_eq!(
        [
            &traffic.all_reduce_calls,
            &traffic.all_gather_calls,
            &traffic.reduce_scatter_calls,
            &traffic.rounds,
            &traffic.bytes_per_direction
        ],
        expected.map(Expr::integer).each_ref(),
    );
}

fn assert_pipeline(traffic: &PipelineTraffic, expected: [u32; 4]) {
    assert_eq!(
        [
            &traffic.sends,
            &traffic.receives,
            &traffic.sent_bytes,
            &traffic.received_bytes
        ],
        expected.map(Expr::integer).each_ref(),
    );
}
