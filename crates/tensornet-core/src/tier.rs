use serde::{Deserialize, Serialize};

/// Service tier requested by a client.
///
/// `Public` carries no privacy claim. The remaining variants are the policy
/// axes the protocol reserves for later milestones; they are not accepted by
/// the M2 mock gateway.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Tier {
    Public,
    Verified,
    Confidential,
    Private,
}

impl Tier {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Verified => "verified",
            Self::Confidential => "confidential",
            Self::Private => "private",
        }
    }
}
