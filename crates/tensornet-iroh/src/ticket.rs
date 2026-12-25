//! Copyable peer tickets for bootstrapping direct/relay connections.
//!
//! A ticket is `tensornet-peer-v1:` followed by lowercase hex of the postcard
//! encoding of an iroh `EndpointAddr` (endpoint id + direct IP/relay addresses).

use iroh::EndpointAddr;
use tensornet_core::codec;

use crate::IrohError;

/// Prefix of a TensorNet peer ticket.
pub const PEER_TICKET_PREFIX: &str = "tensornet-peer-v1:";
/// Maximum accepted ticket length in ASCII bytes.
pub const MAX_PEER_TICKET_BYTES: usize = 8 * 1024;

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

#[cfg(test)]
mod tests {
    use super::*;
    use iroh::{RelayUrl, SecretKey};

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
}
