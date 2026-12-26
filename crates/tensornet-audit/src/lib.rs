#![forbid(unsafe_code)]
//! Audit records and deterministic replay verification for TensorNet (M6-A).
//!
//! The crate defines bounded, versioned audit evidence for one completion and
//! a deterministic verifier for the engines that can be replayed exactly:
//! `MockEngine` whole completions and deterministic reference-model
//! (`shard-ref-tiny`) whole/ring completions including speculative traces and
//! KV rollbacks. Quantized/llama.cpp tolerance replay is out of scope.
//!
//! Records are coordinator-produced evidence; there is no audit wire RPC in
//! M6-A. Embedders decoding untrusted bytes must bound input size before
//! deserialization, and callers should budget verification off the hot path
//! because a maximal legitimate record costs work comparable to a generation.

pub mod record;
pub mod replay;
pub mod store;

pub use record::*;
pub use replay::*;
pub use store::*;

#[cfg(test)]
mod store_tests;

#[cfg(test)]
mod tests;
