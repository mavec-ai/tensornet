//! Opaque cloneable handle to a shared directory cache.

use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use tensornet_net::DirectoryCache;

/// Opaque cloneable handle to a shared directory cache.
///
/// Returned by [`crate::IrohNode::directory_cache_handle`] so an in-process
/// [`crate::IrohClient::bind_with_cache_and_state`] can share directory
/// freshness/revocation state with the node. No public constructor is exposed;
/// handles are created by node/server/client setup.
#[derive(Clone)]
pub struct DirectoryCacheHandle {
    inner: Arc<Mutex<DirectoryCache>>,
}

impl fmt::Debug for DirectoryCacheHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("DirectoryCacheHandle(..)")
    }
}

impl DirectoryCacheHandle {
    pub(crate) fn from_arc(inner: Arc<Mutex<DirectoryCache>>) -> Self {
        Self { inner }
    }

    pub(crate) fn new(cache: DirectoryCache) -> Self {
        Self::from_arc(Arc::new(Mutex::new(cache)))
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, DirectoryCache> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}
