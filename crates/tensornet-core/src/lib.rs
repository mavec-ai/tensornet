#![forbid(unsafe_code)]
//! Core types shared across TensorNet crates.
//!
//! This crate is pure data + validation: no I/O, no networking, no clock.
//! Everything signed by the protocol is encoded with [`codec`] (postcard,
//! schema-versioned) so signatures and digests are deterministic.

pub mod codec;
pub mod error;
pub mod ids;
pub mod model;
pub mod protocol;
pub mod receipt;
pub mod tier;

pub use error::CoreError;
pub use ids::{Digest, NodeId, RequestId};
pub use model::{DeviceKind, DeviceProfile, ModelProfile};
pub use protocol::{ChatMessage, GenerateRequest, validate_messages};
pub use receipt::{RECEIPT_SCHEMA_V1, ReceiptBody};
pub use tier::Tier;

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_receipt() -> ReceiptBody {
        ReceiptBody {
            schema: RECEIPT_SCHEMA_V1,
            request_id: RequestId::parse("req-sample").expect("valid request id"),
            chunk: 0,
            layer_lo: 0,
            layer_hi: 12,
            model_digest: [1u8; 32],
            engine_digest: [2u8; 32],
            input_digest: [3u8; 32],
            output_digest: [4u8; 32],
            accepted_tokens: 5,
            nonce: [9u8; 16],
            issued_unix_ms: 1_700_000_000_000,
        }
    }

    #[test]
    fn request_id_validation() {
        assert!(RequestId::parse("req-1").is_ok());
        assert!(RequestId::parse("").is_err());
        assert!(RequestId::parse("x".repeat(129)).is_err());
        assert!(RequestId::parse("tidak-ascii-é").is_err());
        let generated = RequestId::new_random();
        assert!(RequestId::parse(generated.as_str()).is_ok());
    }

    #[test]
    fn receipt_codec_roundtrip_is_deterministic() {
        let body = sample_receipt();
        let first = codec::encode(&body).expect("encode");
        let second = codec::encode(&body).expect("encode");
        assert_eq!(first, second, "encoding must be deterministic");
        let decoded: ReceiptBody = codec::decode(&first).expect("decode");
        assert_eq!(decoded, body);
    }

    #[test]
    fn codec_rejects_trailing_and_truncated_bytes() {
        let body = sample_receipt();
        let mut bytes = codec::encode(&body).expect("encode");
        let last = bytes.pop().expect("non-empty encoding");
        assert!(
            codec::decode::<ReceiptBody>(&bytes).is_err(),
            "truncated payload must fail"
        );
        bytes.push(last);
        bytes.push(0);
        match codec::decode::<ReceiptBody>(&bytes) {
            Err(CoreError::TrailingBytes(1)) => {}
            other => panic!("expected TrailingBytes(1), got {other:?}"),
        }
    }

    #[test]
    fn model_memory_math() {
        let model = ModelProfile {
            id: "m".to_owned(),
            digest: [0u8; 32],
            layers: 12,
            weights_mb: 128,
            kv_kb_per_token: 4,
        };
        assert_eq!(model.required_memory_mb(0), 128);
        assert_eq!(model.required_memory_mb(256), 129);
        assert_eq!(model.required_memory_mb(1024), 132);
    }

    #[test]
    fn device_usable_memory_saturates() {
        let device = DeviceProfile {
            kind: DeviceKind::AppleSilicon,
            memory_mb: 8192,
            reserve_mb: 2048,
        };
        assert_eq!(device.usable_memory_mb(), 6144);
        let cramped = DeviceProfile {
            kind: DeviceKind::Cpu,
            memory_mb: 1024,
            reserve_mb: 4096,
        };
        assert_eq!(cramped.usable_memory_mb(), 0);
    }

    #[test]
    fn message_validation_covers_edge_cases() {
        assert!(validate_messages(&[ChatMessage::new("user", "hi")]).is_ok());
        assert!(validate_messages(&[]).is_err());
        assert!(validate_messages(&[ChatMessage::new("", "hi")]).is_err());
        assert!(validate_messages(&[ChatMessage::new("user", "  ")]).is_err());
        assert!(validate_messages(&[ChatMessage::new("üser", "hi")]).is_err());
        assert!(validate_messages(&[ChatMessage::new("x".repeat(65), "hi")]).is_err());
        match validate_messages(&[
            ChatMessage::new("user", "ok"),
            ChatMessage::new("assistant", " "),
        ]) {
            Err(CoreError::InvalidMessages(message)) => {
                assert!(message.contains("messages[1].content"));
            }
            other => panic!("expected invalid messages, got {other:?}"),
        }
    }

    #[test]
    fn tier_labels_are_stable() {
        assert_eq!(Tier::Public.as_str(), "public");
        assert_eq!(Tier::Verified.as_str(), "verified");
        assert_eq!(Tier::Confidential.as_str(), "confidential");
        assert_eq!(Tier::Private.as_str(), "private");
    }
}
