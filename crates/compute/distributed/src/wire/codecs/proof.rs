//! Both transports enforce exactly the verified canonical witness JSON contract.

use symrs::io::binary::{StreamDecoder, StreamEncoder, StreamError};
use symrs::io::json::JsonError;
use symrs_verify::certificates::{CertificateError, ProofWitness};

use super::scalar::read_text;
use super::value::{Decoder, Depth, Encoder, Kind, Sealed, ValueResult, WireCodec};
use crate::wire::{Codec, WireError};

/// Standalone `SYMR` frame (kind 0x612), also usable inside typed containers.
pub const fn proof_witness_codec() -> Codec<ProofWitness> {
    WireCodec::CODEC
}

/// Verified witnesses share the stream's name and JSON subtree dictionaries.
pub trait ProofStreamEncoder {
    fn encode_proof(&mut self, value: &ProofWitness) -> Result<Vec<u8>, StreamError>;
}

/// A rejected proof leaves the stream at the preceding accepted frame.
pub trait ProofStreamDecoder {
    fn decode_proof(&mut self, bytes: &[u8]) -> Result<ProofWitness, StreamError>;
}

impl ProofStreamEncoder for StreamEncoder {
    fn encode_proof(&mut self, value: &ProofWitness) -> Result<Vec<u8>, StreamError> {
        self.encode_json(&value.to_json().map_err(proof_error)?)
    }
}

impl ProofStreamDecoder for StreamDecoder {
    fn decode_proof(&mut self, bytes: &[u8]) -> Result<ProofWitness, StreamError> {
        self.decode_json_with(bytes, parse)
    }
}

impl Sealed for ProofWitness {}

impl WireCodec for ProofWitness {
    const KIND: Kind = Kind::ProofWitness;
    const MIN_BYTES: usize = 4;

    fn write(&self, out: &mut Encoder, _depth: Depth) -> ValueResult<()> {
        let text = self.to_json().map_err(proof_error).map_err(wire_error)?;
        out.wire.put_bytes(text.as_bytes())
    }

    fn read(input: &mut Decoder<'_>, _depth: Depth) -> ValueResult<Self> {
        parse(read_text(input)?).map_err(wire_error)
    }
}

fn parse(text: &str) -> Result<ProofWitness, StreamError> {
    let witness = ProofWitness::from_json(text).map_err(proof_error)?;
    if witness.to_json().map_err(proof_error)? != text {
        return Err(StreamError::Invalid("noncanonical proof witness"));
    }
    Ok(witness)
}

fn proof_error(error: CertificateError) -> StreamError {
    match error {
        CertificateError::Cancelled(e) | CertificateError::Json(JsonError::Cancelled(e)) => {
            StreamError::Cancelled(e)
        }
        _ => StreamError::Invalid("invalid proof witness"),
    }
}

fn wire_error(error: StreamError) -> WireError {
    match error {
        StreamError::Cancelled(e) => WireError::Cancelled(e),
        _ => WireError::InvalidValue("invalid proof witness"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{codecs::vec_codec, decode_frame, encode_frame};
    const WITNESS: &str = r#"{"kind":"ball","payload":{"bounds":[[0,1],[1,1]],"inputs":[],"polynomial":[]},"variables":[],"version":1}"#;

    #[test]
    fn standalone_and_nested_proofs_require_canonical_verified_json() {
        let proof = ProofWitness::from_json(WITNESS).unwrap();
        let codec = proof_witness_codec();
        let bytes = codec.encode(&proof).unwrap();
        let (_, payload) = decode_frame(&bytes, Some(0x612)).unwrap();
        assert_eq!(&payload[4..], WITNESS.as_bytes());
        assert_eq!(codec.decode(&bytes).unwrap(), proof);
        let nested = vec_codec::<ProofWitness>();
        let batch = vec![proof.clone(), proof];
        assert_eq!(
            nested.decode(&nested.encode(&batch).unwrap()).unwrap(),
            batch
        );
        for bad in [format!(" {WITNESS}"), WITNESS.replace("[0,1]", "[1,1]")] {
            let mut body = (bad.len() as u32).to_le_bytes().to_vec();
            body.extend_from_slice(bad.as_bytes());
            assert!(codec.decode(&encode_frame(0x612, &body).unwrap()).is_err());
        }
    }

    #[test]
    fn rejected_replay_does_not_commit_subtrees() {
        let mut enc = StreamEncoder::new();
        let mut dec = StreamDecoder::new();
        let bad = StreamEncoder::new()
            .encode_json(&WITNESS.replace("[0,1]", "[1,1]"))
            .unwrap();
        assert!(dec.decode_proof(&bad).is_err());
        assert_eq!(dec.stats(), enc.stats());
        let proof = ProofWitness::from_json(WITNESS).unwrap();
        let first = enc.encode_proof(&proof).unwrap();
        assert_eq!(dec.decode_proof(&first).unwrap(), proof);
        let other = ProofWitness::from_json(&WITNESS.replace("[1,1]", "[2,1]")).unwrap();
        let delta = enc.encode_proof(&other).unwrap();
        assert!(delta.len() < first.len());
        assert_eq!(dec.decode_proof(&delta).unwrap(), other);
        let repeat = enc.encode_proof(&proof).unwrap();
        assert!(repeat.len() <= 26);
        eprintln!(
            "SYMS ball proof first={} changed_bound={} repeat={} bytes",
            first.len(),
            delta.len(),
            repeat.len()
        );
        assert_eq!(dec.decode_proof(&repeat).unwrap(), proof);
        assert_eq!(dec.stats(), enc.stats());
    }

    #[test]
    fn mixed_dag_batch_bandwidth_includes_first_frame_and_all_headers() {
        use crate::wire::codecs::expr_codec;
        use symrs_core::Expr;

        let mut subtree = Expr::symbol("temperature");
        for _ in 0..7 {
            subtree = Expr::apply("residual", [subtree.clone(), subtree]);
        }
        let mut enc = StreamEncoder::new();
        let mut dec = StreamDecoder::new();
        let (mut stateless, mut cold, mut stateful) = (0, 0, 0);
        for i in 1..=128 {
            let expr = Expr::apply("sample", [subtree.clone(), Expr::integer(i)]);
            let legacy = expr_codec().encode(&expr).unwrap();
            let frame = enc.encode_expr(&expr).unwrap();
            stateless += legacy.len();
            cold += StreamEncoder::new().encode_expr(&expr).unwrap().len();
            stateful += frame.len();
            assert_eq!(dec.decode_expr(&frame).unwrap(), expr);
            if matches!(i, 8 | 32 | 128) {
                eprintln!(
                    "DAG frames={i} SYMR={stateless} fresh_SYMS={cold} stateful_SYMS={stateful} bytes"
                );
                assert!(stateful * 2 < cold && cold < stateless);
            }
        }
        let poly = symrs_algebra::Polynomial::from_expr(&Expr::symbol("temperature")).unwrap();
        let symbols = enc.stats().symbols;
        let blob = enc.encode_polynomial(&poly).unwrap();
        assert_eq!(enc.stats().symbols, symbols);
        assert_eq!(dec.decode_polynomial(&blob).unwrap(), poly);
        let proof=ProofWitness::from_json(r#"{"kind":"ball","payload":{"bounds":[[0,1],[1,1]],"inputs":[[[0,1],[1,1]]],"polynomial":[{"c":[1,1],"e":[[0,1]]}]},"variables":["temperature"],"version":1}"#).unwrap();
        let blob = enc.encode_proof(&proof).unwrap();
        let received = std::thread::spawn(move || dec.decode_proof(&blob).unwrap())
            .join()
            .unwrap();
        assert_eq!(received, proof);
    }
}
