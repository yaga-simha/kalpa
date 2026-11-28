//! 16-byte-aligned command buffer framing, opcodes (`1..=14`), and zero-alloc [`CmdWriter`].
//!
//! # Why Deferred Command Buffers?
//!
//! During a parallel ECS query (`Slot 2 for_each_chunk`), worker threads cannot directly spawn,
//! despawn, or alter archetypes on the Bevy `World`. Instead, each worker owns a 16-byte-aligned
//! [`CmdBuf`] slab and appends self-contained binary records. After the system finishes, the host
//! replays every worker's slab in order inside `System::apply_deferred`.
//!
//! # Wire Frame Layout (16-Byte Aligned)
//!
//! Every record starts on a **16-byte boundary** with a 16-byte [`CmdHeader`], followed by an
//! opcode-specific payload padded up to the next 16-byte boundary:
//!
//! ```text
//! Offset (mod 16 == 0)
//! +0   ┌────────┬───────┬──────────┬─────────────┬───────────────────────────────┐
//!      │ opcode │ flags │ reserved │ payload_len │ aux (u64)                     │ CmdHeader (16 B)
//! +16  ├────────┴───────┴──────────┴─────────────┴───────────────────────────────┤
//!      │ Opcode-specific fixed prefix (16 B, 32 B, or 48 B)                      │
//!      │ + optional repeated [CmdCompHeader (16 B) | raw_bytes | pad to 16 B]    │ Payload
//! +N   └─────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! ## Key Wire Invariants
//! - **Zero-copy `OwningPtr` replay:** Because every component payload inside `Spawn`, `SpawnBatch`,
//!   `Insert`, and `InsertRes` begins on a 16-byte boundary, Bevy's `EntityWorldMut::insert_by_ids`
//!   reads POD bytes straight from the slab without copying (even for 16-byte-aligned `Transform` /
//!   `Vec4` / `Quat` components).
//! - **Exact-stride `SpawnBatch`:** Inside `SpawnBatch`, each component column packs `count`
//!   elements contiguously at `stride == size_of::<T>()` (never rounded up per item) and pads only
//!   the **end** of the `count * stride` block to 16 bytes.
//! - **Parent-child `TempSlot` trees:** `Spawn` can assign its newly created entity to a 1-based
//!   `temp_slot`. Subsequent commands in the same buffer (`Spawn` children, `Insert`, `AddRelation`,
//!   `Observe`, etc.) reference that entity via [`EntityTarget::Temp`] before real Bevy `Entity`
//!   IDs exist.

use crate::{CmdBuf, EntityBits, HandleId, KalpaResult};

/// Required byte alignment for every command record and component payload block.
const RECORD_ALIGN: usize = 16;

/// Entity reference kind: root / no parent / global target (`0`).
pub const ENTITY_REF_ROOT: u8 = 0;
/// Entity reference kind: existing Bevy [`EntityBits`] (`1`).
pub const ENTITY_REF_EXISTING: u8 = 1;
/// Entity reference kind: 1-based `temp_slot` spawned earlier in the same [`CmdBuf`] (`2`).
pub const ENTITY_REF_TEMP: u8 = 2;

/// Debug gizmo primitive kind: line segment from `p0` to `p1` (`0`).
pub const GIZMO_KIND_LINE: u8 = 0;
/// Debug gizmo primitive kind: wireframe sphere centered at `p0` with `radius` (`1`).
pub const GIZMO_KIND_SPHERE: u8 = 1;
/// Debug gizmo primitive kind: axis-aligned bounding box from `p0`/`p1` (`2`).
pub const GIZMO_KIND_AABB: u8 = 2;

// ============================================================================
// 1. Wire Record Headers & Opcodes
// ============================================================================

/// 16-byte record header at the start of every command (`16 B`, align `8`, zero padding).
///
/// The record's payload always starts at `+16`, guaranteeing 16-byte alignment whenever the
/// record itself starts on a 16-byte boundary.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CmdHeader {
    /// [`CmdOpcode`] discriminant (`1..=14`).
    pub opcode: u8,
    /// Opcode-specific flags (e.g. `ENTITY_REF_*` target kind or `SetState` force bit).
    pub flags: u8,
    /// Reserved for future use (must be `0`).
    pub reserved: u16,
    /// Exact payload byte length excluding any trailing 16-byte record padding.
    pub payload_len: u32,
    /// Opcode-specific auxiliary metadata (`0` when unused).
    pub aux: u64,
}

/// 16-byte component entry header inside `Spawn`, `SpawnBatch`, `Insert`, and `InsertRes`
/// (`16 B`, align `4`, zero padding).
///
/// Placing this 16-byte header immediately before the component bytes guarantees the raw payload
/// starts on a 16-byte boundary.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CmdCompHeader {
    /// Target component or resource [`HandleId`].
    pub comp: HandleId,
    /// Exact byte length of the component payload (`count * stride` for `SpawnBatch`).
    pub byte_len: u32,
    /// Required component alignment in bytes.
    pub align: u32,
    /// Explicit zero padding (`16 B`).
    pub _pad: u32,
}

/// Command buffer opcode discriminants (`1..=14`).
///
/// Exact payload layouts are specified in `CONTRACTS.md §1.6` and echoed in `include/kalpa_abi.h`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CmdOpcode {
    /// Spawn one entity with optional parent/temp-slot and `comp_count` components (`1`).
    Spawn = 1,
    /// Spawn `count` homogeneous entities with contiguous component slices (`stride == size_of::<T>()`) (`2`).
    SpawnBatch = 2,
    /// Despawn an existing or temp-slot entity (`3`).
    Despawn = 3,
    /// Insert `comp_count` components onto an existing or temp-slot entity (`4`).
    Insert = 4,
    /// Remove one component from an existing or temp-slot entity (`5`).
    Remove = 5,
    /// Insert or overwrite a POD resource singleton (`6`).
    InsertRes = 6,
    /// Remove a POD resource singleton (`7`).
    RemoveRes = 7,
    /// Queue a dynamic state transition (`flags = 0` -> `set_if_different`, `1` -> forced) (`8`).
    SetState = 8,
    /// Trigger an immediate global or entity-targeted observer event (`9`).
    Trigger = 9,
    /// Enqueue a POD message into `DynamicMessageQueue` (`10`).
    SendMsg = 10,
    /// Pointer-free attach of a pre-declared `ModuleDesc.observers[observer_idx]` (`11`).
    Observe = 11,
    /// Add a directed relation edge between two entities (`12`).
    AddRelation = 12,
    /// Remove a directed relation edge between two entities (`13`).
    RemoveRelation = 13,
    /// Draw a debug gizmo primitive (stripped in release builds and Rust transpile) (`14`).
    DebugGizmo = 14,
}

impl CmdOpcode {
    /// Converts a raw wire `u8` discriminant back into a [`CmdOpcode`], or `None` if unknown.
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Spawn),
            2 => Some(Self::SpawnBatch),
            3 => Some(Self::Despawn),
            4 => Some(Self::Insert),
            5 => Some(Self::Remove),
            6 => Some(Self::InsertRes),
            7 => Some(Self::RemoveRes),
            8 => Some(Self::SetState),
            9 => Some(Self::Trigger),
            10 => Some(Self::SendMsg),
            11 => Some(Self::Observe),
            12 => Some(Self::AddRelation),
            13 => Some(Self::RemoveRelation),
            14 => Some(Self::DebugGizmo),
            _ => None,
        }
    }
}

impl From<CmdOpcode> for u8 {
    fn from(op: CmdOpcode) -> Self {
        op as u8
    }
}

impl TryFrom<u8> for CmdOpcode {
    type Error = KalpaResult;

    fn try_from(raw: u8) -> Result<Self, Self::Error> {
        Self::from_u8(raw).ok_or(KalpaResult::ERR_INVALID_ARG)
    }
}

// ============================================================================
// 2. Safe Typed Command Builders (`KalpaCmd`)
// ============================================================================

/// Safe entity target reference encoded into `(ENTITY_REF_*, u64)` wire pairs for [`KalpaCmd`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EntityTarget {
    /// Root / no parent / global target ([`ENTITY_REF_ROOT`]).
    Root,
    /// Existing Bevy entity ([`ENTITY_REF_EXISTING`]).
    Existing(EntityBits),
    /// 1-based temporary slot spawned earlier in the same command buffer ([`ENTITY_REF_TEMP`]).
    Temp(u32),
}

impl EntityTarget {
    /// Encodes this target into `(entity_ref_kind, raw_bits)` for wire serialization.
    pub const fn encode(self) -> (u8, u64) {
        match self {
            Self::Root => (ENTITY_REF_ROOT, 0),
            Self::Existing(bits) => (ENTITY_REF_EXISTING, bits.0),
            Self::Temp(slot) => (ENTITY_REF_TEMP, slot as u64),
        }
    }
}

/// Safe single-entity component byte slice descriptor for `Spawn`, `Insert`, and `InsertRes`.
#[derive(Copy, Clone, Debug)]
pub struct CmdComp<'a> {
    /// Component or resource [`HandleId`].
    pub comp: HandleId,
    /// Component alignment in bytes.
    pub align: u32,
    /// Raw POD bytes of the component value.
    pub bytes: &'a [u8],
}

/// Safe contiguous component column descriptor for `SpawnBatch`.
#[derive(Copy, Clone, Debug)]
pub struct CmdBatchComp<'a> {
    /// Component [`HandleId`].
    pub comp: HandleId,
    /// Exact per-element byte size (`size_of::<T>()`).
    pub stride: u32,
    /// Component alignment in bytes.
    pub align: u32,
    /// Contiguous `count * stride` bytes for all entities in the batch.
    pub bytes: &'a [u8],
}

/// Typed, safe command representation serialized into 16-byte-aligned wire records by [`CmdWriter`].
#[derive(Copy, Clone, Debug)]
pub enum KalpaCmd<'a> {
    /// [`CmdOpcode::Spawn`]: create an entity with optional parent, temp slot, and components.
    Spawn {
        /// Optional parent entity reference ([`EntityTarget::Root`] for top-level entities).
        parent: EntityTarget,
        /// `0` = no temp slot; `1..=N` stores the spawned `Entity` in the replay temp table.
        temp_slot: u32,
        /// Components attached to the spawned entity in one archetype placement.
        comps: &'a [CmdComp<'a>],
    },
    /// [`CmdOpcode::SpawnBatch`]: create `count` homogeneous entities from contiguous columns.
    SpawnBatch {
        /// Number of entities to spawn.
        count: u32,
        /// Contiguous component columns (`bytes.len() == count * stride` per column).
        comps: &'a [CmdBatchComp<'a>],
    },
    /// [`CmdOpcode::Despawn`]: destroy an existing or temp-slot entity.
    Despawn {
        /// Target entity (`Existing` or `Temp`).
        target: EntityTarget,
    },
    /// [`CmdOpcode::Insert`]: attach or overwrite one or more components on an entity.
    Insert {
        /// Target entity (`Existing` or `Temp`).
        target: EntityTarget,
        /// Components to insert.
        comps: &'a [CmdComp<'a>],
    },
    /// [`CmdOpcode::Remove`]: remove a single component from an entity.
    Remove {
        /// Target entity (`Existing` or `Temp`).
        target: EntityTarget,
        /// Component handle to remove.
        comp: HandleId,
    },
    /// [`CmdOpcode::InsertRes`]: insert or overwrite a singleton POD resource.
    InsertRes {
        /// Resource handle, alignment, and raw POD bytes.
        comp: CmdComp<'a>,
    },
    /// [`CmdOpcode::RemoveRes`]: remove a singleton POD resource.
    RemoveRes {
        /// Resource handle to remove.
        res: HandleId,
    },
    /// [`CmdOpcode::SetState`]: queue a dynamic state transition for Bevy's `StateTransition`.
    SetState {
        /// State machine handle.
        state: HandleId,
        /// Target variant discriminant.
        next_variant: u32,
        /// `false` -> `set_if_different`; `true` -> forced transition even if already in `next_variant`.
        force: bool,
    },
    /// [`CmdOpcode::Trigger`]: fire an immediate global or entity-targeted observer event.
    Trigger {
        /// Target entity ([`EntityTarget::Root`] for global events; `Existing`/`Temp` for entity events).
        target: EntityTarget,
        /// Event handle.
        event: HandleId,
        /// Serialized POD event payload.
        bytes: &'a [u8],
    },
    /// [`CmdOpcode::SendMsg`]: append a POD message to `DynamicMessageQueue`.
    SendMsg {
        /// Message type handle.
        msg: HandleId,
        /// Serialized POD message payload.
        bytes: &'a [u8],
    },
    /// [`CmdOpcode::Observe`]: attach a pre-declared `ModuleDesc.observers[observer_idx]` to an entity.
    Observe {
        /// Target entity (`Root`, `Existing`, or `Temp`).
        target: EntityTarget,
        /// Index into `ModuleDesc.observers`.
        observer_idx: u32,
    },
    /// [`CmdOpcode::AddRelation`]: add a directed relation edge `source -> target`.
    AddRelation {
        /// Source entity.
        source: EntityTarget,
        /// Target entity.
        target: EntityTarget,
        /// Relation handle.
        rel: HandleId,
    },
    /// [`CmdOpcode::RemoveRelation`]: remove a directed relation edge `source -> target`.
    RemoveRelation {
        /// Source entity.
        source: EntityTarget,
        /// Target entity.
        target: EntityTarget,
        /// Relation handle.
        rel: HandleId,
    },
    /// [`CmdOpcode::DebugGizmo`]: draw a wireframe debug gizmo (stripped in release builds).
    DebugGizmo {
        /// `GIZMO_KIND_*` discriminant.
        kind: u8,
        /// Sphere radius (unused for line/AABB).
        radius: f32,
        /// Start point or center `[x, y, z]`.
        p0: [f32; 3],
        /// End point or half-extents `[x, y, z]`.
        p1: [f32; 3],
        /// Linear RGBA color `[r, g, b, a]`.
        color: [f32; 4],
    },
}

// ============================================================================
// 3. Alignment & Checked Framing Helpers
// ============================================================================

/// Rounds `n` up to the next multiple of 16, returning `None` on arithmetic overflow.
#[inline]
const fn checked_align_up_16(n: usize) -> Option<usize> {
    match n.checked_add(RECORD_ALIGN - 1) {
        Some(sum) => Some(sum & !(RECORD_ALIGN - 1)),
        None => None,
    }
}

/// Rounds `n` up to the next multiple of 16 (caller has already validated bounds via `encoded_len`).
#[inline]
const fn align_up_16(n: usize) -> usize {
    (n + (RECORD_ALIGN - 1)) & !(RECORD_ALIGN - 1)
}

#[inline]
fn is_aligned_16(addr: usize) -> bool {
    addr.is_multiple_of(RECORD_ALIGN)
}

#[inline]
fn checked_u32(val: usize, err: KalpaResult) -> Result<u32, KalpaResult> {
    u32::try_from(val).map_err(|_| err)
}

/// Sums a 16-byte fixed prefix plus one `[CmdCompHeader (16 B) + aligned(bytes)]` block per item.
fn sum_comp_payload(
    mut lengths: impl Iterator<Item = Result<usize, KalpaResult>>,
) -> Result<usize, KalpaResult> {
    lengths.try_fold(16usize, |acc, byte_len| {
        let len = byte_len?;
        let _ = checked_u32(len, KalpaResult::ERR_OUT_OF_MEMORY)?;
        let padded = checked_align_up_16(len).ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?;
        let block = 16usize
            .checked_add(padded)
            .ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?;
        acc.checked_add(block).ok_or(KalpaResult::ERR_OUT_OF_MEMORY)
    })
}

impl KalpaCmd<'_> {
    /// Computes `(payload_len, total_record_bytes)` for this command and validates wire invariants.
    ///
    /// - `payload_len` is stored in [`CmdHeader::payload_len`] (excludes final record padding).
    /// - `total_record_bytes` equals `16 + align_up_16(payload_len)` (always a multiple of `16`).
    pub fn encoded_len(&self) -> Result<(usize, usize), KalpaResult> {
        let payload_len = match self {
            Self::Spawn { comps, .. } | Self::Insert { comps, .. } => {
                let _ = checked_u32(comps.len(), KalpaResult::ERR_INVALID_ARG)?;
                sum_comp_payload(comps.iter().map(|c| Ok(c.bytes.len())))?
            }
            Self::SpawnBatch { count, comps } => {
                let _ = checked_u32(comps.len(), KalpaResult::ERR_INVALID_ARG)?;
                sum_comp_payload(comps.iter().map(|c| {
                    let expected = (*count as usize)
                        .checked_mul(c.stride as usize)
                        .ok_or(KalpaResult::ERR_INVALID_ARG)?;
                    if c.bytes.len() != expected {
                        return Err(KalpaResult::ERR_INVALID_ARG);
                    }
                    Ok(c.bytes.len())
                }))?
            }
            Self::Despawn { .. }
            | Self::Remove { .. }
            | Self::RemoveRes { .. }
            | Self::SetState { .. }
            | Self::Observe { .. } => 16,
            Self::InsertRes {
                comp: CmdComp { bytes, .. },
            }
            | Self::Trigger { bytes, .. }
            | Self::SendMsg { bytes, .. } => {
                let _ = checked_u32(bytes.len(), KalpaResult::ERR_OUT_OF_MEMORY)?;
                16usize
                    .checked_add(bytes.len())
                    .ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?
            }
            Self::AddRelation { .. } | Self::RemoveRelation { .. } => 32,
            Self::DebugGizmo { .. } => 48,
        };

        let _ = checked_u32(payload_len, KalpaResult::ERR_OUT_OF_MEMORY)?;
        let padded = checked_align_up_16(payload_len).ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?;
        let total = 16usize
            .checked_add(padded)
            .ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?;
        Ok((payload_len, total))
    }
}

// ============================================================================
// 4. Scoped Record Encoder & Zero-Alloc `CmdWriter`
// ============================================================================

/// Zero-filled slice scoped to a single 16-byte-aligned command record (`[0..total_bytes]`).
///
/// Scoping every write to the exact record window eliminates `start + offset` arithmetic across
/// opcodes and guarantees out-of-record writes are structurally impossible.
struct RecordSlice<'a>(&'a mut [u8]);

impl<'a> RecordSlice<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        buf.fill(0);
        Self(buf)
    }

    fn header(&mut self, op: CmdOpcode, flags: u8, payload_len: u32) {
        self.0[0] = u8::from(op);
        self.0[1] = flags;
        self.u32(4, payload_len);
    }

    fn u8(&mut self, off: usize, val: u8) {
        self.0[off] = val;
    }

    fn u32(&mut self, off: usize, val: u32) {
        self.0[off..off + 4].copy_from_slice(&val.to_ne_bytes());
    }

    fn u64(&mut self, off: usize, val: u64) {
        self.0[off..off + 8].copy_from_slice(&val.to_ne_bytes());
    }

    fn bytes(&mut self, off: usize, src: &[u8]) {
        self.0[off..off + src.len()].copy_from_slice(src);
    }

    fn f32s(&mut self, off: usize, vals: &[f32]) {
        for (i, v) in vals.iter().enumerate() {
            self.u32(off + i * 4, v.to_bits());
        }
    }

    /// Writes `[CmdCompHeader (16 B), data]` at `off` and returns the next 16-byte-aligned offset.
    fn comp_entry(&mut self, off: usize, comp: HandleId, align: u32, data: &[u8]) -> usize {
        self.u32(off, comp.0);
        self.u32(off + 4, data.len() as u32);
        self.u32(off + 8, align);
        self.bytes(off + 16, data);
        off + 16 + align_up_16(data.len())
    }

    /// Writes a sequence of 16-byte-aligned component entries starting at `off`.
    fn comp_entries<'b>(
        &mut self,
        mut off: usize,
        entries: impl IntoIterator<Item = (HandleId, u32, &'b [u8])>,
    ) {
        for (comp, align, data) in entries {
            off = self.comp_entry(off, comp, align, data);
        }
    }

    /// Encodes the shared 32-byte payload of [`CmdOpcode::AddRelation`] and [`CmdOpcode::RemoveRelation`].
    fn relation(
        &mut self,
        op: CmdOpcode,
        source: EntityTarget,
        target: EntityTarget,
        rel: HandleId,
    ) {
        let ((s_kind, s_bits), (t_kind, t_bits)) = (source.encode(), target.encode());
        self.header(op, 0, 32);
        self.u64(16, s_bits);
        self.u64(24, t_bits);
        self.u32(32, rel.0);
        self.u8(36, s_kind);
        self.u8(37, t_kind);
    }
}

/// Zero-allocation command encoder guaranteeing 16-byte record and component alignment.
///
/// Used by Rust helper DLLs and tests to populate [`CmdBuf`] slabs without manual pointer math;
/// Kratu's Cranelift JIT emits inline stores matching this exact wire format.
pub struct CmdWriter<'a> {
    buf: &'a mut [u8],
    cursor: usize,
    out_cursor: Option<&'a mut usize>,
}

impl<'a> CmdWriter<'a> {
    /// Creates a writer over a 16-byte-aligned byte slice starting at offset `0`.
    ///
    /// Returns [`KalpaResult::ERR_INVALID_ARG`] if `buf.as_ptr()` is not 16-byte aligned.
    pub fn new(buf: &'a mut [u8]) -> Result<Self, KalpaResult> {
        if !is_aligned_16(buf.as_ptr() as usize) {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        Ok(Self {
            buf,
            cursor: 0,
            out_cursor: None,
        })
    }

    /// Creates a writer directly over a host-owned [`CmdBuf`], synchronizing `cmd_buf.cursor`
    /// after every successful write and on [`Drop`].
    ///
    /// # Errors
    /// - [`KalpaResult::ERR_INVALID_ARG`] if `cursor > cap`, `cursor` is not 16-byte aligned, or
    ///   `cap > isize::MAX`.
    /// - [`KalpaResult::ERR_NULL_PTR`] if `cap > 0` and `ptr` is null or not 16-byte aligned.
    ///
    /// # Safety
    /// - If `cmd_buf.cap > 0`, `cmd_buf.ptr` MUST point to `cmd_buf.cap` writable, initialized
    ///   bytes valid for lifetime `'a`.
    /// - No other reference or pointer may alias `cmd_buf` or its backing slab while the returned
    ///   `CmdWriter` is alive.
    pub unsafe fn from_cmd_buf(cmd_buf: &'a mut CmdBuf) -> Result<Self, KalpaResult> {
        if cmd_buf.cursor > cmd_buf.cap
            || !is_aligned_16(cmd_buf.cursor)
            || cmd_buf.cap > isize::MAX as usize
        {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        if cmd_buf.cap == 0 {
            return Ok(Self {
                buf: &mut [],
                cursor: 0,
                out_cursor: Some(&mut cmd_buf.cursor),
            });
        }
        if cmd_buf.ptr.is_null() || !is_aligned_16(cmd_buf.ptr as usize) {
            return Err(KalpaResult::ERR_NULL_PTR);
        }
        // SAFETY: We verified `cmd_buf.cap > 0`, `cmd_buf.cap <= isize::MAX`, and `cmd_buf.ptr` is
        // non-null and 16-byte aligned. The caller guarantees `ptr..ptr+cap` is valid writable
        // memory exclusively accessible for `'a`.
        let slice = unsafe { core::slice::from_raw_parts_mut(cmd_buf.ptr, cmd_buf.cap) };
        let start = cmd_buf.cursor;
        Ok(Self {
            buf: slice,
            cursor: start,
            out_cursor: Some(&mut cmd_buf.cursor),
        })
    }

    /// Current byte offset written into the slab (always 16-byte aligned).
    pub const fn cursor(&self) -> usize {
        self.cursor
    }

    /// Remaining writable bytes in the underlying slab.
    pub const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.cursor)
    }

    /// Returns the encoded prefix written so far (`&buf[..cursor]`).
    pub fn written(&self) -> &[u8] {
        &self.buf[..self.cursor]
    }

    /// Encodes `cmd` transactionally at the next 16-byte-aligned offset.
    ///
    /// If validation fails or the slab lacks space ([`KalpaResult::ERR_OUT_OF_MEMORY`]), neither
    /// the buffer nor `cursor` is modified — the caller can grow the slab via Slot 6 and retry.
    pub fn write(&mut self, cmd: KalpaCmd<'_>) -> Result<(), KalpaResult> {
        let (payload_len, total_bytes) = cmd.encoded_len()?;
        if total_bytes > self.remaining() {
            return Err(KalpaResult::ERR_OUT_OF_MEMORY);
        }
        let payload_len_u32 = payload_len as u32;
        let start = self.cursor;
        let end = start + total_bytes;
        let mut rec = RecordSlice::new(&mut self.buf[start..end]);

        match cmd {
            KalpaCmd::Spawn {
                parent,
                temp_slot,
                comps,
            } => {
                let (p_kind, p_ref) = parent.encode();
                rec.header(CmdOpcode::Spawn, p_kind, payload_len_u32);
                rec.u64(16, p_ref);
                rec.u32(24, temp_slot);
                rec.u32(28, comps.len() as u32);
                rec.comp_entries(32, comps.iter().map(|c| (c.comp, c.align, c.bytes)));
            }
            KalpaCmd::SpawnBatch { count, comps } => {
                rec.header(CmdOpcode::SpawnBatch, 0, payload_len_u32);
                rec.u32(16, count);
                rec.u32(20, comps.len() as u32);
                rec.comp_entries(32, comps.iter().map(|c| (c.comp, c.align, c.bytes)));
            }
            KalpaCmd::Despawn { target } => {
                let (kind, bits) = target.encode();
                rec.header(CmdOpcode::Despawn, kind, 16);
                rec.u64(16, bits);
            }
            KalpaCmd::Insert { target, comps } => {
                let (kind, bits) = target.encode();
                rec.header(CmdOpcode::Insert, kind, payload_len_u32);
                rec.u64(16, bits);
                rec.u32(24, comps.len() as u32);
                rec.comp_entries(32, comps.iter().map(|c| (c.comp, c.align, c.bytes)));
            }
            KalpaCmd::Remove { target, comp } => {
                let (kind, bits) = target.encode();
                rec.header(CmdOpcode::Remove, kind, 16);
                rec.u64(16, bits);
                rec.u32(24, comp.0);
            }
            KalpaCmd::InsertRes { comp } => {
                rec.header(CmdOpcode::InsertRes, 0, payload_len_u32);
                rec.comp_entry(16, comp.comp, comp.align, comp.bytes);
            }
            KalpaCmd::RemoveRes { res } => {
                rec.header(CmdOpcode::RemoveRes, 0, 16);
                rec.u32(16, res.0);
            }
            KalpaCmd::SetState {
                state,
                next_variant,
                force,
            } => {
                rec.header(CmdOpcode::SetState, u8::from(force), 16);
                rec.u32(16, state.0);
                rec.u32(20, next_variant);
            }
            KalpaCmd::Trigger {
                target,
                event,
                bytes,
            } => {
                let (kind, bits) = target.encode();
                rec.header(CmdOpcode::Trigger, kind, payload_len_u32);
                rec.u64(16, bits);
                rec.u32(24, event.0);
                rec.u32(28, bytes.len() as u32);
                rec.bytes(32, bytes);
            }
            KalpaCmd::SendMsg { msg, bytes } => {
                rec.header(CmdOpcode::SendMsg, 0, payload_len_u32);
                rec.u32(16, msg.0);
                rec.u32(20, bytes.len() as u32);
                rec.bytes(32, bytes);
            }
            KalpaCmd::Observe {
                target,
                observer_idx,
            } => {
                let (kind, bits) = target.encode();
                rec.header(CmdOpcode::Observe, 0, 16);
                rec.u64(16, bits);
                rec.u32(24, observer_idx);
                rec.u8(28, kind);
            }
            KalpaCmd::AddRelation {
                source,
                target,
                rel,
            } => rec.relation(CmdOpcode::AddRelation, source, target, rel),
            KalpaCmd::RemoveRelation {
                source,
                target,
                rel,
            } => rec.relation(CmdOpcode::RemoveRelation, source, target, rel),
            KalpaCmd::DebugGizmo {
                kind,
                radius,
                p0,
                p1,
                color,
            } => {
                rec.header(CmdOpcode::DebugGizmo, 0, 48);
                rec.u8(16, kind);
                rec.u32(20, radius.to_bits());
                rec.f32s(24, &p0);
                rec.f32s(36, &p1);
                rec.f32s(48, &color);
            }
        }

        self.cursor = end;
        self.sync_cursor();
        Ok(())
    }

    #[inline]
    fn sync_cursor(&mut self) {
        if let Some(out) = self.out_cursor.as_deref_mut() {
            *out = self.cursor;
        }
    }
}

impl Drop for CmdWriter<'_> {
    fn drop(&mut self) {
        self.sync_cursor();
    }
}

// ============================================================================
// 5. Compile-Time Header Layout Assertions
// ============================================================================

assert_abi_layouts!(
    CmdHeader     : (16, 8) [opcode = 0, flags = 1, reserved = 2, payload_len = 4, aux = 8],
    CmdCompHeader : (16, 4) [comp = 0, byte_len = 4, align = 8, _pad = 12],
);
