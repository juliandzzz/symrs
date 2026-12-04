use super::*;

#[test]
fn prime_field_encoders_and_moment_syndrome_agree_with_exact_values() {
    let field = PrimeField::new(7).unwrap();
    let code = ReedSolomonCode::new(field, 3, &[3, 0, 6, 2, 4, 1, 5]).unwrap();
    let word = code.encode(&[4, 2, 3]).unwrap();
    assert_eq!(word, [2, 4, 5, 6, 4, 2, 5]);
    assert_eq!(code.encode_systematic(&word[..3]).unwrap(), word);
    assert_eq!(code.syndrome(&word).unwrap(), [0; 4]);
    assert!(code.contains(&word).unwrap());
    assert!(code.contains(&word[..6]).is_err());
    assert_eq!(code.minimum_distance(), 5);
    assert_eq!(code.correction_radius(), 2);
    let mut received = word.clone();
    received[0] = field.add(received[0], 5);
    received[1] = field.add(received[1], 2);
    // For all F_7 evaluation points, the denominator is the derivative of X^7 - X, i.e. -1.
    assert_eq!(code.syndrome(&received).unwrap(), [0, 6, 4, 5]);
    assert!(!code.contains(&received).unwrap());
    let certificate = code.decode(&received).unwrap();
    assert_eq!(certificate.codeword(), word);
    assert_eq!(
        certificate.corrections(),
        [
            SymbolCorrection {
                position: 0,
                magnitude: 5
            },
            SymbolCorrection {
                position: 1,
                magnitude: 2
            },
        ]
    );
    assert!(code.verify_correction(&received, &certificate).unwrap());
    assert!(!code.verify_correction(&word, &certificate).unwrap());
    let mut altered = certificate.clone();
    altered.corrections[1].magnitude = 3;
    assert!(!code.verify_correction(&received, &altered).unwrap());
}

#[test]
fn prime_field_corrects_every_error_pattern_up_to_radius_two() {
    let field = PrimeField::new(7).unwrap();
    let code = ReedSolomonCode::new(field, 2, &[1, 6, 0, 4, 3, 2]).unwrap();
    let word = code.encode(&[2, 5]).unwrap();
    let check = |errors: &[(usize, u64)]| {
        let mut received = word.clone();
        for &(position, magnitude) in errors {
            received[position] = field.add(received[position], magnitude);
        }
        let certificate = code.decode(&received).unwrap();
        assert_eq!(certificate.codeword(), word);
        let actual: Vec<_> = certificate
            .corrections()
            .iter()
            .map(|correction| (correction.position(), *correction.magnitude()))
            .collect();
        assert_eq!(actual, errors);
        assert!(code.verify_correction(&received, &certificate).unwrap());
    };
    check(&[]);
    for i in 0..word.len() {
        for a in 1..7 {
            check(&[(i, a)]);
            for j in i + 1..word.len() {
                for b in 1..7 {
                    check(&[(i, a), (j, b)]);
                }
            }
        }
    }
}

#[test]
fn decoder_matches_a_nearest_codeword_oracle_on_every_small_received_word() {
    let code = ReedSolomonCode::new(PrimeField::new(5).unwrap(), 1, &[4, 0, 1, 2, 3]).unwrap();
    for i in 0..5_u64.pow(5) {
        let mut value = i;
        let received: [u64; 5] = std::array::from_fn(|_| {
            let digit = value % 5;
            value /= 5;
            digit
        });
        if let Some(nearest) =
            (0..5).find(|symbol| received.iter().filter(|x| *x == symbol).count() >= 3)
        {
            let certificate = code.decode(&received).unwrap();
            assert_eq!(certificate.codeword(), [nearest; 5]);
            assert!(code.verify_correction(&received, &certificate).unwrap());
        } else {
            assert_eq!(
                code.decode(&received),
                Err(ReedSolomonError::Uncorrectable { radius: 2 })
            );
        }
    }
}

#[test]
fn extension_field_corrects_multiple_errors_including_a_root_at_zero() {
    let field = FiniteExtField::new(2, &[1, 1, 0, 1]).unwrap();
    let points: Vec<_> = (0..8)
        .map(|i| field.element(&[i & 1, (i >> 1) & 1, i >> 2]).unwrap())
        .collect();
    let code = ReedSolomonCode::new(field.clone(), 3, &points).unwrap();
    let word = code
        .encode(&[points[3].clone(), points[4].clone(), points[7].clone()])
        .unwrap();
    assert_eq!(code.encode_systematic(&word[..3]).unwrap(), word);
    assert!(
        code.syndrome(&word)
            .unwrap()
            .iter()
            .all(ExtFieldElem::is_zero)
    );
    // Each unordered pair and several non-prime-field magnitudes, with odd redundancy.
    for i in 0..points.len() {
        for j in i + 1..points.len() {
            for (a, b) in [(2, 2), (2, 4), (7, 3)] {
                let mut received = word.clone();
                received[i] = received[i].add(&points[a]).unwrap();
                received[j] = received[j].add(&points[b]).unwrap();
                let certificate = code.decode(&received).unwrap();
                assert_eq!(certificate.codeword(), word);
                assert_eq!(
                    certificate.corrections(),
                    [
                        SymbolCorrection {
                            position: i,
                            magnitude: points[a].clone()
                        },
                        SymbolCorrection {
                            position: j,
                            magnitude: points[b].clone()
                        },
                    ]
                );
                assert!(code.verify_correction(&received, &certificate).unwrap());
            }
        }
    }
    let other = FiniteExtField::new(2, &[1, 0, 1, 1]).unwrap();
    let mut wrong_word = word;
    wrong_word[0] = other.one();
    assert_eq!(
        code.decode(&wrong_word),
        Err(ReedSolomonError::ForeignField { index: 0 })
    );
}

#[test]
fn full_rate_and_single_check_codes_have_zero_correction_radius() {
    let field = PrimeField::new(3).unwrap();
    let full = ReedSolomonCode::new(field, 3, &[2, 0, 1]).unwrap();
    let word = full.encode_systematic(&[1, 0, 2]).unwrap();
    assert_eq!(word, [1, 0, 2]);
    let certificate = full.decode(&word).unwrap();
    assert_eq!(certificate.codeword(), word);
    assert!(certificate.corrections().is_empty());
    assert!(full.verify_correction(&word, &certificate).unwrap());
    assert!(full.syndrome(&word).unwrap().is_empty());
    let single_check = ReedSolomonCode::new(field, 2, &[2, 0, 1]).unwrap();
    assert_eq!(single_check.minimum_distance(), 2);
    assert_eq!(
        single_check.decode(&[1, 0, 0]),
        Err(ReedSolomonError::Uncorrectable { radius: 0 })
    );
}

#[test]
fn input_boundaries_reject_invalid_lengths_points_and_symbols() {
    let field = PrimeField::new(3).unwrap();
    assert!(matches!(
        ReedSolomonCode::new(field, 1, &[]),
        Err(ReedSolomonError::UnsupportedLength { length: 0 })
    ));
    let over_limit = MAX_REED_SOLOMON_LENGTH + 1;
    assert!(
        matches!(ReedSolomonCode::new(field, 1, &vec![0; over_limit]), Err(ReedSolomonError::UnsupportedLength { length }) if length == over_limit)
    );
    assert!(matches!(
        ReedSolomonCode::new(field, 2, &[0]),
        Err(ReedSolomonError::InvalidDimension {
            dimension: 2,
            length: 1
        })
    ));
    assert!(matches!(
        ReedSolomonCode::new(field, 3, &[1, 0, 1]),
        Err(ReedSolomonError::DuplicatePoint {
            first: 0,
            second: 2
        })
    ));
    assert!(matches!(
        ReedSolomonCode::new(field, 1, &[2, 3]),
        Err(ReedSolomonError::NonCanonicalSymbol {
            index: 1,
            characteristic: 3
        })
    ));
    let code = ReedSolomonCode::new(field, 1, &[0, 1, 2]).unwrap();
    assert_eq!(
        code.encode(&[]),
        Err(ReedSolomonError::VectorLength {
            expected: 1,
            actual: 0
        })
    );
    assert_eq!(
        code.encode_systematic(&[3]),
        Err(ReedSolomonError::NonCanonicalSymbol {
            index: 0,
            characteristic: 3
        })
    );
    assert_eq!(
        code.syndrome(&[0, 3, 0]),
        Err(ReedSolomonError::NonCanonicalSymbol {
            index: 1,
            characteristic: 3
        })
    );
}

#[test]
fn parallel_evaluation_and_decoding_preserve_exact_results_and_error_order() {
    let field = PrimeField::new(1009).unwrap();
    let points: Vec<_> = (0..800).rev().collect();
    let message: Vec<_> = (0..400).map(|i| (i * i + 12) % 1009).collect();
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let code = ReedSolomonCode::new(field, message.len(), &points).unwrap();
                let word = code.encode(&message).unwrap();
                assert_eq!(
                    code.encode_systematic(&word[..message.len()]).unwrap(),
                    word
                );
                let mut received = word.clone();
                let errors = (19..800).step_by(4);
                let expected_count = errors.clone().count();
                for i in errors {
                    received[i] = field.add(received[i], u64::try_from(i + 1).unwrap());
                }
                let certificate = code.decode(&received).unwrap();
                assert_eq!(certificate.codeword(), word);
                assert_eq!(certificate.corrections().len(), expected_count);
                assert!(code.verify_correction(&received, &certificate).unwrap());
                certificate
            })
    };
    assert_eq!(run(1), run(4));
}
