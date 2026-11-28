//! Ed25519 authenticity and integrity verification for [`TrustMode`].
//!
//! Supports detached `.sig` sidecars (64 B raw or 128-char hex over `SHA-256(payload)`), inline
//! `.kratu` comment envelopes (`// kalpa-sig-v1: <hex>\n<payload>`), and binary/MIR bundle
//! envelopes (`KLPSIG1\0` + 64 B signature + payload), keeping runtime features identical across
//! [`TrustMode::Normal`] and [`TrustMode::Signed`].
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy::prelude::{Resource, World};
use parking_lot::Mutex;

use crate::types::{ModLoadError, TrustMode};

/// Leading comment-header prefix for inline signed `.kratu` source envelopes.
pub const KRATU_SIG_ENVELOPE_PREFIX: &str = "// kalpa-sig-v1: ";

/// Magic 8-byte prefix for signed binary/MIR bundle envelopes (`magic || sig[64] || payload`).
pub const BINARY_SIG_ENVELOPE_MAGIC: &[u8; 8] = b"KLPSIG1\0";

/// Total byte size of a binary bundle envelope header (`8 B magic + 64 B Ed25519 signature`).
pub const BINARY_SIG_ENVELOPE_HEADER_LEN: usize = 8 + 64;

/// Shared cache of detached `.sig` sidecar bytes keyed by asset path.
#[derive(Resource, Clone, Default, Debug)]
pub(crate) struct DetachedSigMap(Arc<Mutex<HashMap<String, Vec<u8>>>>);

impl DetachedSigMap {
    /// Stores or clears detached `.sig` bytes for `asset_path`.
    pub(crate) fn set(&self, asset_path: &str, sig: Option<Vec<u8>>) {
        let mut map = self.0.lock();
        if let Some(bytes) = sig {
            map.insert(asset_path.to_owned(), bytes);
        } else {
            map.remove(asset_path);
        }
    }

    /// Returns cached detached `.sig` bytes for `asset_path`, if present.
    #[cfg(feature = "kratu-jit")]
    pub(crate) fn get(&self, asset_path: &str) -> Option<Vec<u8>> {
        self.0.lock().get(asset_path).cloned()
    }
}

/// Internal resource token proving that a compiled JIT module passed signature verification.
#[cfg(feature = "kratu-jit")]
#[derive(Resource, Default)]
pub(crate) struct VerifiedLoadToken;

/// Runs `f` with a temporary [`VerifiedLoadToken`] resource, removing it cleanly on exit.
#[cfg(feature = "kratu-jit")]
pub(crate) fn with_verified_load_token<R>(world: &mut World, f: impl FnOnce(&mut World) -> R) -> R {
    struct Guard<'w>(&'w mut World);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            self.0.remove_resource::<VerifiedLoadToken>();
        }
    }

    world.insert_resource(VerifiedLoadToken);
    let guard = Guard(world);
    f(guard.0)
}

/// Returns the detached signature sidecar path (`<artifact_path>.sig`).
pub fn sidecar_sig_path(artifact_path: &Path) -> PathBuf {
    let mut os = artifact_path.as_os_str().to_os_string();
    os.push(".sig");
    PathBuf::from(os)
}

/// Splits an inline `.kratu` signature envelope (`// kalpa-sig-v1: <hex>\n<payload>`).
pub fn split_kratu_envelope(source: &str) -> Option<(&str, &str)> {
    let (line, payload) = source
        .strip_prefix(KRATU_SIG_ENVELOPE_PREFIX)?
        .split_once('\n')?;
    Some((line.strip_suffix('\r').unwrap_or(line).trim(), payload))
}

/// Splits a binary bundle envelope (`KLPSIG1\0` + 64-byte signature + payload).
pub fn split_binary_envelope(bytes: &[u8]) -> Option<(&[u8; 64], &[u8])> {
    if bytes.len() < BINARY_SIG_ENVELOPE_HEADER_LEN || &bytes[..8] != BINARY_SIG_ENVELOPE_MAGIC {
        return None;
    }
    let sig: &[u8; 64] = bytes[8..BINARY_SIG_ENVELOPE_HEADER_LEN].try_into().ok()?;
    Some((sig, &bytes[BINARY_SIG_ENVELOPE_HEADER_LEN..]))
}

/// Computes the canonical 32-byte `SHA-256` digest signed for Kalpa artifacts.
#[cfg(feature = "signed-mods")]
pub fn artifact_digest(payload: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(payload).into()
}

/// Signs `payload` by computing `SHA-256(payload)` and signing the 32-byte digest with `signing_key`.
#[cfg(feature = "signed-mods")]
pub fn sign_artifact_bytes(signing_key: &ed25519_dalek::SigningKey, payload: &[u8]) -> [u8; 64] {
    use ed25519_dalek::Signer;
    signing_key.sign(&artifact_digest(payload)).to_bytes()
}

/// Wraps a `.kratu` script in an inline `// kalpa-sig-v1: <hex>\n` signed envelope.
#[cfg(feature = "signed-mods")]
pub fn sign_kratu_envelope(signing_key: &ed25519_dalek::SigningKey, source: &str) -> String {
    let hex = encode_hex_sig(&sign_artifact_bytes(signing_key, source.as_bytes()));
    format!("{KRATU_SIG_ENVELOPE_PREFIX}{hex}\n{source}")
}

/// Wraps raw binary/MIR bundle bytes in a `KLPSIG1\0` signed envelope.
#[cfg(feature = "signed-mods")]
pub fn sign_binary_envelope(signing_key: &ed25519_dalek::SigningKey, payload: &[u8]) -> Vec<u8> {
    let sig = sign_artifact_bytes(signing_key, payload);
    let mut out = Vec::with_capacity(BINARY_SIG_ENVELOPE_HEADER_LEN + payload.len());
    out.extend_from_slice(BINARY_SIG_ENVELOPE_MAGIC);
    out.extend_from_slice(&sig);
    out.extend_from_slice(payload);
    out
}

/// Encodes a 64-byte Ed25519 signature as 128 lowercase hexadecimal characters.
#[cfg(feature = "signed-mods")]
pub fn encode_hex_sig(sig: &[u8; 64]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(128);
    for &b in sig {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(feature = "signed-mods")]
fn decode_hex_sig(hex: &[u8]) -> Option<[u8; 64]> {
    let nibble = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    };
    if hex.len() != 128 {
        return None;
    }
    let mut out = [0u8; 64];
    let (pairs, _) = hex.as_chunks::<2>();
    for (dst, pair) in out.iter_mut().zip(pairs) {
        *dst = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(out)
}

#[cfg(feature = "signed-mods")]
fn verify_detached_bytes(
    pk: &[u8; 32],
    payload: &[u8],
    sig_bytes: &[u8],
) -> Result<(), ModLoadError> {
    let raw_sig = if sig_bytes.len() == 64 {
        sig_bytes
            .try_into()
            .map_err(|_| ModLoadError::InvalidSignature)?
    } else {
        decode_hex_sig(sig_bytes.trim_ascii()).ok_or(ModLoadError::InvalidSignature)?
    };
    verify_digest_signature(pk, payload, &raw_sig)
}

/// Verifies a raw 64-byte Ed25519 signature over `SHA-256(payload)` against `public_key`.
#[cfg(feature = "signed-mods")]
pub fn verify_digest_signature(
    public_key: &[u8; 32],
    payload: &[u8],
    raw_sig: &[u8; 64],
) -> Result<(), ModLoadError> {
    let vk = ed25519_dalek::VerifyingKey::from_bytes(public_key)
        .map_err(|_| ModLoadError::InvalidSignature)?;
    let sig = ed25519_dalek::Signature::from_bytes(raw_sig);
    vk.verify_strict(&artifact_digest(payload), &sig)
        .map_err(|_| ModLoadError::InvalidSignature)
}

/// Verifies a `.kratu` script under `mode` (inline envelope, detached bytes, or `<disk_path>.sig`),
/// returning the verified source slice to compile.
pub fn verify_kratu_source<'a>(
    mode: &TrustMode,
    source: &'a str,
    detached_sig: Option<&[u8]>,
    disk_path: Option<&Path>,
) -> Result<&'a str, ModLoadError> {
    match mode {
        TrustMode::Normal => {
            let _ = (detached_sig, disk_path);
            Ok(split_kratu_envelope(source).map_or(source, |(_, p)| p))
        }
        #[cfg(feature = "signed-mods")]
        TrustMode::Signed(pk) => {
            if let Some((hex_sig, payload)) = split_kratu_envelope(source) {
                let raw =
                    decode_hex_sig(hex_sig.as_bytes()).ok_or(ModLoadError::InvalidSignature)?;
                verify_digest_signature(pk, payload.as_bytes(), &raw)?;
                return Ok(payload);
            }
            if let Some(sig_bytes) = detached_sig {
                verify_detached_bytes(pk, source.as_bytes(), sig_bytes)?;
                return Ok(source);
            }
            if let Some(path) = disk_path {
                let sig = std::fs::read(sidecar_sig_path(path))
                    .map_err(|_| ModLoadError::InvalidSignature)?;
                verify_detached_bytes(pk, source.as_bytes(), &sig)?;
                return Ok(source);
            }
            Err(ModLoadError::InvalidSignature)
        }
    }
}

/// Verifies a binary or MIR bundle under `mode` (`KLPSIG1\0` envelope or detached signature bytes),
/// returning the verified payload slice.
pub fn verify_binary_bundle<'a>(
    mode: &TrustMode,
    bytes: &'a [u8],
    detached_sig: Option<&[u8]>,
) -> Result<&'a [u8], ModLoadError> {
    match mode {
        TrustMode::Normal => {
            let _ = detached_sig;
            Ok(split_binary_envelope(bytes).map_or(bytes, |(_, p)| p))
        }
        #[cfg(feature = "signed-mods")]
        TrustMode::Signed(pk) => {
            if let Some((raw_sig, payload)) = split_binary_envelope(bytes) {
                verify_digest_signature(pk, payload, raw_sig)?;
                return Ok(payload);
            }
            if let Some(sig_bytes) = detached_sig {
                verify_detached_bytes(pk, bytes, sig_bytes)?;
                return Ok(bytes);
            }
            Err(ModLoadError::InvalidSignature)
        }
    }
}

/// Verifies a native `.cdylib` artifact at `path` against its detached `<path>.sig` under `mode`.
pub fn verify_native_library(mode: &TrustMode, path: &Path) -> Result<(), ModLoadError> {
    match mode {
        TrustMode::Normal => {
            let _ = path;
            Ok(())
        }
        #[cfg(feature = "signed-mods")]
        TrustMode::Signed(pk) => {
            if !path.exists() {
                return Err(ModLoadError::Library(format!(
                    "module not found: {}",
                    path.display()
                )));
            }
            let artifact = std::fs::read(path).map_err(|e| ModLoadError::Library(e.to_string()))?;
            let sig = std::fs::read(sidecar_sig_path(path))
                .map_err(|_| ModLoadError::InvalidSignature)?;
            verify_detached_bytes(pk, &artifact, &sig)
        }
    }
}

/// Reads the active [`TrustMode`] from `world`, defaulting to [`TrustMode::Normal`].
pub(crate) fn current_trust_mode(world: &World) -> TrustMode {
    world
        .get_resource::<TrustMode>()
        .cloned()
        .unwrap_or_default()
}
