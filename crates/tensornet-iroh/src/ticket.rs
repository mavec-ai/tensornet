//! Copyable peer tickets for bootstrapping direct/relay connections and
//! revocation tokens for publishing signed self-revocations.
//!
//! A peer ticket is `tensornet-peer-v1:` followed by lowercase hex of the
//! postcard encoding of an iroh `EndpointAddr` (endpoint id + direct IP/relay
//! addresses). A revocation token is `tensornet-revoke-v1:` followed by
//! lowercase hex of `postcard(SignedRevocation)`.

use iroh::EndpointAddr;
use tensornet_core::codec;
use tensornet_net::SignedRevocation;

use crate::IrohError;

/// Prefix of a TensorNet peer ticket.
pub const PEER_TICKET_PREFIX: &str = "tensornet-peer-v1:";
/// Maximum accepted ticket length in ASCII bytes.
pub const MAX_PEER_TICKET_BYTES: usize = 8 * 1024;
/// Prefix of a TensorNet revocation token.
pub const REVOCATION_TOKEN_PREFIX: &str = "tensornet-revoke-v1:";
/// Maximum accepted revocation token length in ASCII bytes.
pub const MAX_REVOCATION_TOKEN_BYTES: usize = 4 * 1024;

/// Encodes an `EndpointAddr` as a copyable peer ticket.
///
/// # Errors
///
/// Returns [`IrohError::Protocol`] if serialization fails or
/// [`IrohError::InvalidPeer`] if the ticket would exceed
/// [`MAX_PEER_TICKET_BYTES`].
pub fn encode_peer_ticket(addr: &EndpointAddr) -> Result<String, IrohError> {
    let bytes = postcard::to_allocvec(addr)
        .map_err(|err| IrohError::Protocol(format!("could not encode peer address: {err}")))?;
    let hex = hex::encode(bytes);
    if PEER_TICKET_PREFIX.len() + hex.len() > MAX_PEER_TICKET_BYTES {
        return Err(IrohError::InvalidPeer(format!(
            "peer ticket exceeds {MAX_PEER_TICKET_BYTES} bytes"
        )));
    }
    Ok(format!("{PEER_TICKET_PREFIX}{hex}"))
}

/// Decodes a peer ticket produced by [`encode_peer_ticket`].
///
/// Rejects wrong prefixes, non-hex input, trailing bytes, oversized input, and
/// invalid endpoint ids/addresses.
///
/// # Errors
///
/// Returns [`IrohError::InvalidPeer`] for malformed tickets.
pub fn decode_peer_ticket(ticket: &str) -> Result<EndpointAddr, IrohError> {
    let ticket = ticket.trim();
    if ticket.len() > MAX_PEER_TICKET_BYTES {
        return Err(IrohError::InvalidPeer(format!(
            "peer ticket exceeds {MAX_PEER_TICKET_BYTES} bytes"
        )));
    }
    let Some(encoded) = ticket.strip_prefix(PEER_TICKET_PREFIX) else {
        return Err(IrohError::InvalidPeer(format!(
            "peer ticket must start with {PEER_TICKET_PREFIX:?}"
        )));
    };
    if encoded.is_empty() || !encoded.len().is_multiple_of(2) {
        return Err(IrohError::InvalidPeer(
            "peer ticket has invalid hex length".to_owned(),
        ));
    }
    let bytes = hex::decode(encoded)
        .map_err(|err| IrohError::InvalidPeer(format!("peer ticket has invalid hex: {err}")))?;
    codec::decode::<EndpointAddr>(&bytes)
        .map_err(|err| IrohError::InvalidPeer(format!("invalid peer ticket payload: {err}")))
}

/// Encodes a signed revocation as a copyable `tensornet-revoke-v1:` token.
///
/// Validates structure and signature length; time and signature verification
/// happen at use sites (`SignedRevocation::verify_at`).
///
/// # Errors
///
/// Returns [`IrohError::Revocation`] for invalid revocation structure or an
/// oversized token, or [`IrohError::Protocol`] if serialization fails.
pub fn encode_revocation_token(revocation: &SignedRevocation) -> Result<String, IrohError> {
    revocation
        .revocation
        .validate()
        .map_err(|err| IrohError::Revocation(err.to_string()))?;
    if revocation.signature.len() != 64 {
        return Err(IrohError::Revocation(format!(
            "revocation signature must be 64 bytes, got {}",
            revocation.signature.len()
        )));
    }
    let bytes = codec::encode(revocation)
        .map_err(|err| IrohError::Protocol(format!("could not encode revocation: {err}")))?;
    let hex = hex::encode(bytes);
    if REVOCATION_TOKEN_PREFIX.len() + hex.len() > MAX_REVOCATION_TOKEN_BYTES {
        return Err(IrohError::Revocation(format!(
            "revocation token exceeds {MAX_REVOCATION_TOKEN_BYTES} bytes"
        )));
    }
    Ok(format!("{REVOCATION_TOKEN_PREFIX}{hex}"))
}

/// Decodes a revocation token produced by [`encode_revocation_token`].
///
/// Rejects wrong prefixes, non-hex/odd-length input, trailing bytes, oversized
/// input, invalid revocation structure, and non-64-byte signatures. Signature
/// and time verification are performed by the caller at current time.
///
/// # Errors
///
/// Returns [`IrohError::Revocation`] for malformed tokens.
pub fn decode_revocation_token(token: &str) -> Result<SignedRevocation, IrohError> {
    let token = token.trim();
    if token.len() > MAX_REVOCATION_TOKEN_BYTES {
        return Err(IrohError::Revocation(format!(
            "revocation token exceeds {MAX_REVOCATION_TOKEN_BYTES} bytes"
        )));
    }
    let Some(encoded) = token.strip_prefix(REVOCATION_TOKEN_PREFIX) else {
        return Err(IrohError::Revocation(format!(
            "revocation token must start with {REVOCATION_TOKEN_PREFIX:?}"
        )));
    };
    if encoded.is_empty() || !encoded.len().is_multiple_of(2) {
        return Err(IrohError::Revocation(
            "revocation token has invalid hex length".to_owned(),
        ));
    }
    let bytes = hex::decode(encoded)
        .map_err(|err| IrohError::Revocation(format!("revocation token has invalid hex: {err}")))?;
    let revocation: SignedRevocation = codec::decode(&bytes)
        .map_err(|err| IrohError::Revocation(format!("invalid revocation token payload: {err}")))?;
    revocation
        .revocation
        .validate()
        .map_err(|err| IrohError::Revocation(err.to_string()))?;
    if revocation.signature.len() != 64 {
        return Err(IrohError::Revocation(format!(
            "revocation signature must be 64 bytes, got {}",
            revocation.signature.len()
        )));
    }
    Ok(revocation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iroh::{RelayUrl, SecretKey};
    use tensornet_crypto::Identity;
    use tensornet_net::{REVOCATION_SCHEMA_V1, Revocation, RevocationReason};

    fn signed_revocation(seed: u8, issued: u64) -> SignedRevocation {
        let identity = Identity::from_seed([seed; 32]);
        SignedRevocation::sign(
            &identity,
            Revocation {
                schema: REVOCATION_SCHEMA_V1,
                node_id: identity.node_id(),
                issued_unix_ms: issued,
                reason: RevocationReason::Retired,
            },
        )
        .expect("sign revocation")
    }

    fn endpoint_id(seed: u8) -> iroh::EndpointId {
        SecretKey::from_bytes(&[seed; 32]).public()
    }

    #[test]
    fn tickets_roundtrip_direct_and_relay_addresses() {
        let direct = EndpointAddr::new(endpoint_id(7))
            .with_ip_addr("127.0.0.1:33445".parse().expect("socket addr"));
        let ticket = encode_peer_ticket(&direct).expect("encode");
        assert!(ticket.starts_with(PEER_TICKET_PREFIX));
        assert_eq!(decode_peer_ticket(&ticket).expect("decode"), direct);

        let relay: RelayUrl = "https://relay.example.com".parse().expect("relay url");
        let mixed = EndpointAddr::new(endpoint_id(8))
            .with_relay_url(relay)
            .with_ip_addr("192.0.2.10:4433".parse().expect("socket addr"));
        let ticket = encode_peer_ticket(&mixed).expect("encode");
        assert_eq!(decode_peer_ticket(&ticket).expect("decode"), mixed);

        let bare = EndpointAddr::new(endpoint_id(9));
        let ticket = encode_peer_ticket(&bare).expect("encode");
        assert_eq!(decode_peer_ticket(&ticket).expect("decode"), bare);
    }

    #[test]
    fn rejects_malformed_tickets() {
        let valid = encode_peer_ticket(&EndpointAddr::new(endpoint_id(7))).expect("encode");
        assert!(decode_peer_ticket("").is_err());
        assert!(decode_peer_ticket("tensornet-peer-v2:00").is_err());
        assert!(decode_peer_ticket(PEER_TICKET_PREFIX).is_err());
        assert!(decode_peer_ticket(&format!("{PEER_TICKET_PREFIX}abc")).is_err());
        assert!(decode_peer_ticket(&format!("{PEER_TICKET_PREFIX}zz")).is_err());

        // Trailing bytes after a valid postcard payload.
        let hex_part = valid.strip_prefix(PEER_TICKET_PREFIX).expect("prefix");
        let mut bytes = hex::decode(hex_part).expect("hex");
        bytes.push(0);
        let with_trailing = format!("{PEER_TICKET_PREFIX}{}", hex::encode(bytes));
        assert!(decode_peer_ticket(&with_trailing).is_err());

        let huge = format!(
            "{PEER_TICKET_PREFIX}{}",
            "00".repeat(MAX_PEER_TICKET_BYTES / 2 + 1)
        );
        assert!(decode_peer_ticket(&huge).is_err());
        let whitespace = format!("  {valid}\n");
        assert!(decode_peer_ticket(&whitespace).is_ok());
    }

    #[test]
    fn revocation_tokens_roundtrip_and_verify() {
        let now = 1_800_000_000_000;
        let revocation = signed_revocation(7, now);
        let token = encode_revocation_token(&revocation).expect("encode token");
        assert!(token.starts_with(REVOCATION_TOKEN_PREFIX));
        let decoded = decode_revocation_token(&token).expect("decode token");
        assert_eq!(decoded, revocation);
        decoded.verify_at(now).expect("verifies at issue");
        let whitespace = format!("  {token}\n");
        assert_eq!(
            decode_revocation_token(&whitespace).expect("trimmed"),
            revocation
        );
    }

    #[test]
    fn rejects_malformed_revocation_tokens() {
        let revocation = signed_revocation(7, 1_800_000_000_000);
        let valid = encode_revocation_token(&revocation).expect("encode token");
        assert!(decode_revocation_token("").is_err());
        assert!(decode_revocation_token("tensornet-revoke-v2:00").is_err());
        assert!(decode_revocation_token(REVOCATION_TOKEN_PREFIX).is_err());
        assert!(decode_revocation_token(&format!("{REVOCATION_TOKEN_PREFIX}abc")).is_err());
        assert!(decode_revocation_token(&format!("{REVOCATION_TOKEN_PREFIX}zz")).is_err());

        let hex_part = valid.strip_prefix(REVOCATION_TOKEN_PREFIX).expect("prefix");
        let mut bytes = hex::decode(hex_part).expect("hex");
        bytes.push(0);
        let trailing = format!("{REVOCATION_TOKEN_PREFIX}{}", hex::encode(&bytes));
        assert!(decode_revocation_token(&trailing).is_err());

        let huge = format!(
            "{REVOCATION_TOKEN_PREFIX}{}",
            "00".repeat(MAX_REVOCATION_TOKEN_BYTES / 2 + 1)
        );
        assert!(decode_revocation_token(&huge).is_err());

        // Structural failures: wrong schema and short signature.
        let mut bad_schema = revocation.clone();
        bad_schema.revocation.schema = 2;
        let bad_schema_token = format!(
            "{REVOCATION_TOKEN_PREFIX}{}",
            hex::encode(codec::encode(&bad_schema).expect("encode"))
        );
        assert!(decode_revocation_token(&bad_schema_token).is_err());
        assert!(encode_revocation_token(&bad_schema).is_err());

        let mut short_sig = revocation;
        short_sig.signature.pop();
        let short_sig_token = format!(
            "{REVOCATION_TOKEN_PREFIX}{}",
            hex::encode(codec::encode(&short_sig).expect("encode"))
        );
        assert!(decode_revocation_token(&short_sig_token).is_err());
        assert!(encode_revocation_token(&short_sig).is_err());
    }
}
