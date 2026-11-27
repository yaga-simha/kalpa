//! 16-byte-aligned command buffer framing, opcodes, and zero-alloc `CmdWriter`.

use core::mem::{align_of, offset_of, size_of};

use crate::{CmdBuf, EntityBits, HandleId, KalpaResult};

/// Entity reference kind: root / no parent / global target.
pub const ENTITY_REF_ROOT: u8 = 0;
/// Entity reference kind: existing Bevy [`EntityBits`].
pub const ENTITY_REF_EXISTING: u8 = 1;
/// Entity reference kind: 1-based `temp_slot` spawned earlier in the same [`CmdBuf`].
pub const ENTITY_REF_TEMP: u8 = 2;

/// Debug gizmo primitive kind: line segment.
pub const GIZMO_KIND_LINE: u8 = 0;
/// Debug gizmo primitive kind: wireframe sphere.
pub const GIZMO_KIND_SPHERE: u8 = 1;
/// Debug gizmo primitive kind: axis-aligned bounding box.
pub const GIZMO_KIND_AABB: u8 = 2;

/// 16-byte record header at the start of every command (`16 B`, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CmdHeader {
    /// [`CmdOpcode`] discriminant.
    pub opcode: u8,
    /// Opcode-specific flags (e.g. `ENTITY_REF_*` or `SetState` force bit).
    pub flags: u8,
    /// Reserved for future use (`0`).
    pub reserved: u16,
    /// Exact payload byte length excluding record tail padding.
    pub payload_len: u32,
    /// Opcode-specific auxiliary metadata (`0` if unused).
    pub aux: u64,
}

/// 16-byte component entry header inside `Spawn`, `SpawnBatch`, `Insert`, and `InsertRes` (`16 B`, align `4`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CmdCompHeader {
    /// Target component or resource handle.
    pub comp: HandleId,
    /// Exact byte length of the component payload (`count * stride` for `SpawnBatch`).
    pub byte_len: u32,
    /// Required component alignment in bytes.
    pub align: u32,
    /// Explicit zero padding (`16 B`).
    pub _pad: u32,
}

/// Command buffer opcode discriminants (`1..=14`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CmdOpcode {
    /// Spawn a single entity with optional parent/temp-slot and `comp_count` components.
    Spawn = 1,
    /// Spawn `count` homogeneous entities with contiguous component slices (`stride == size_of::<T>()`).
    SpawnBatch = 2,
    /// Despawn an existing or temp-slot entity.
    Despawn = 3,
    /// Insert `comp_count` components onto an existing or temp-slot entity.
    Insert = 4,
    /// Remove a component from an existing or temp-slot entity.
    Remove = 5,
    /// Insert or overwrite a POD resource singleton.
    InsertRes = 6,
    /// Remove a POD resource singleton.
    RemoveRes = 7,
    /// Queue a dynamic state transition.
    SetState = 8,
    /// Trigger an immediate global or entity-targeted observer event.
    Trigger = 9,
    /// Enqueue a message into `DynamicMessageQueue`.
    SendMsg = 10,
    /// Attach a pre-declared `ModuleDesc.observers[observer_idx]` to an entity.
    Observe = 11,
    /// Add a directed relation edge between two entities.
    AddRelation = 12,
    /// Remove a directed relation edge between two entities.
    RemoveRelation = 13,
    /// Draw a debug gizmo primitive (stripped in release/transpile).
    DebugGizmo = 14,
}

impl CmdOpcode {
    /// Converts a raw `u8` opcode byte back into a [`CmdOpcode`].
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

/// Safe target entity reference for [`KalpaCmd`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EntityTarget {
    /// Root / global target (`ENTITY_REF_ROOT`).
    Root,
    /// Existing Bevy entity (`ENTITY_REF_EXISTING`).
    Existing(EntityBits),
    /// 1-based temporary slot spawned earlier in the same command buffer (`ENTITY_REF_TEMP`).
    Temp(u32),
}

impl EntityTarget {
    /// Encodes this target into `(entity_ref_kind, raw_bits)`.
    pub const fn encode(self) -> (u8, u64) {
        match self {
            Self::Root => (ENTITY_REF_ROOT, 0),
            Self::Existing(bits) => (ENTITY_REF_EXISTING, bits.0),
            Self::Temp(slot) => (ENTITY_REF_TEMP, slot as u64),
        }
    }
}

/// Safe component byte slice descriptor for `Spawn`, `Insert`, and `InsertRes`.
#[derive(Copy, Clone, Debug)]
pub struct CmdComp<'a> {
    /// Component or resource handle.
    pub comp: HandleId,
    /// Component alignment in bytes.
    pub align: u32,
    /// Raw POD bytes of the component value.
    pub bytes: &'a [u8],
}

/// Safe contiguous component column descriptor for `SpawnBatch`.
#[derive(Copy, Clone, Debug)]
pub struct CmdBatchComp<'a> {
    /// Component handle.
    pub comp: HandleId,
    /// Exact per-element byte size (`size_of::<T>()`).
    pub stride: u32,
    /// Component alignment in bytes.
    pub align: u32,
    /// Contiguous `count * stride` bytes.
    pub bytes: &'a [u8],
}

/// Typed, safe command representation serialized by [`CmdWriter`].
#[derive(Copy, Clone, Debug)]
pub enum KalpaCmd<'a> {
    /// `CmdOpcode::Spawn`.
    Spawn {
        /// Optional parent entity reference.
        parent: EntityTarget,
        /// `0` = none, `1..=N` assigns the spawned entity into the replay temp table.
        temp_slot: u32,
        /// Components attached to the spawned entity.
        comps: &'a [CmdComp<'a>],
    },
    /// `CmdOpcode::SpawnBatch`.
    SpawnBatch {
        /// Number of entities to spawn.
        count: u32,
        /// Contiguous component columns (`bytes.len() == count * stride`).
        comps: &'a [CmdBatchComp<'a>],
    },
    /// `CmdOpcode::Despawn`.
    Despawn {
        /// Target entity (`Existing` or `Temp`).
        target: EntityTarget,
    },
    /// `CmdOpcode::Insert`.
    Insert {
        /// Target entity (`Existing` or `Temp`).
        target: EntityTarget,
        /// Components to insert.
        comps: &'a [CmdComp<'a>],
    },
    /// `CmdOpcode::Remove`.
    Remove {
        /// Target entity (`Existing` or `Temp`).
        target: EntityTarget,
        /// Component handle to remove.
        comp: HandleId,
    },
    /// `CmdOpcode::InsertRes`.
    InsertRes {
        /// Resource handle and raw POD bytes.
        comp: CmdComp<'a>,
    },
    /// `CmdOpcode::RemoveRes`.
    RemoveRes {
        /// Resource handle to remove.
        res: HandleId,
    },
    /// `CmdOpcode::SetState`.
    SetState {
        /// State handle.
        state: HandleId,
        /// Target variant index.
        next_variant: u32,
        /// `false` -> `set_if_different`, `true` -> forced transition.
        force: bool,
    },
    /// `CmdOpcode::Trigger`.
    Trigger {
        /// Target entity (`Root` for global events, `Existing`/`Temp` for entity events).
        target: EntityTarget,
        /// Event handle.
        event: HandleId,
        /// Serialized POD event payload.
        bytes: &'a [u8],
    },
    /// `CmdOpcode::SendMsg`.
    SendMsg {
        /// Message handle.
        msg: HandleId,
        /// Serialized POD message payload.
        bytes: &'a [u8],
    },
    /// `CmdOpcode::Observe`.
    Observe {
        /// Target entity (`Root`, `Existing`, or `Temp`).
        target: EntityTarget,
        /// Index into `ModuleDesc.observers`.
        observer_idx: u32,
    },
    /// `CmdOpcode::AddRelation`.
    AddRelation {
        /// Source entity.
        source: EntityTarget,
        /// Target entity.
        target: EntityTarget,
        /// Relation handle.
        rel: HandleId,
    },
    /// `CmdOpcode::RemoveRelation`.
    RemoveRelation {
        /// Source entity.
        source: EntityTarget,
        /// Target entity.
        target: EntityTarget,
        /// Relation handle.
        rel: HandleId,
    },
    /// `CmdOpcode::DebugGizmo`.
    DebugGizmo {
        /// `GIZMO_KIND_*`.
        kind: u8,
        /// Radius (for sphere) or unused.
        radius: f32,
        /// First point / center.
        p0: [f32; 3],
        /// Second point / half-extents.
        p1: [f32; 3],
        /// RGBA color.
        color: [f32; 4],
    },
}

const fn align16(n: usize) -> usize {
    (n + 15) & !15
}

impl KalpaCmd<'_> {
    /// Returns `(payload_len, total_record_bytes_including_header_and_pad)`.
    pub fn encoded_len(&self) -> Result<(usize, usize), KalpaResult> {
        let payload_len = match self {
            Self::Spawn { comps, .. } | Self::Insert { comps, .. } => {
                let mut sum = 16usize;
                for c in *comps {
                    let block = 16usize
                        .checked_add(align16(c.bytes.len()))
                        .ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?;
                    sum = sum
                        .checked_add(block)
                        .ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?;
                }
                sum
            }
            Self::SpawnBatch { count, comps } => {
                let mut sum = 16usize;
                for c in *comps {
                    let expected = (*count as usize)
                        .checked_mul(c.stride as usize)
                        .ok_or(KalpaResult::ERR_INVALID_ARG)?;
                    if c.bytes.len() != expected {
                        return Err(KalpaResult::ERR_INVALID_ARG);
                    }
                    let block = 16usize
                        .checked_add(align16(c.bytes.len()))
                        .ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?;
                    sum = sum
                        .checked_add(block)
                        .ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?;
                }
                sum
            }
            Self::Despawn { .. }
            | Self::Remove { .. }
            | Self::RemoveRes { .. }
            | Self::SetState { .. }
            | Self::Observe { .. } => 16,
            Self::InsertRes { comp } => 16usize
                .checked_add(comp.bytes.len())
                .ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?,
            Self::Trigger { bytes, .. } | Self::SendMsg { bytes, .. } => 16usize
                .checked_add(bytes.len())
                .ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?,
            Self::AddRelation { .. } | Self::RemoveRelation { .. } => 32,
            Self::DebugGizmo { .. } => 48,
        };
        let total = 16usize
            .checked_add(align16(payload_len))
            .ok_or(KalpaResult::ERR_OUT_OF_MEMORY)?;
        Ok((payload_len, total))
    }
}

/// Zero-allocation writer guaranteeing 16-byte record and component alignment.
pub struct CmdWriter<'a> {
    buf: &'a mut [u8],
    cursor: usize,
    out_cursor: Option<&'a mut usize>,
}

impl<'a> CmdWriter<'a> {
    /// Creates a writer over a 16-byte-aligned byte slice starting at offset `0`.
    pub fn new(buf: &'a mut [u8]) -> Result<Self, KalpaResult> {
        if !(buf.as_ptr() as usize).is_multiple_of(16) {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        Ok(Self {
            buf,
            cursor: 0,
            out_cursor: None,
        })
    }

    /// Creates a writer directly over a host-owned [`CmdBuf`], syncing `cmd_buf.cursor` on writes and drop.
    ///
    /// # Safety
    /// - If `cmd_buf.cap > 0`, `cmd_buf.ptr` MUST point to `cmd_buf.cap` writable bytes valid for `'a`.
    /// - `cmd_buf` MUST not be aliased while the returned `CmdWriter` is alive.
    pub unsafe fn from_cmd_buf(cmd_buf: &'a mut CmdBuf) -> Result<Self, KalpaResult> {
        if cmd_buf.cursor > cmd_buf.cap || !cmd_buf.cursor.is_multiple_of(16) {
            return Err(KalpaResult::ERR_INVALID_ARG);
        }
        if cmd_buf.cap == 0 {
            return Ok(Self {
                buf: &mut [],
                cursor: 0,
                out_cursor: Some(&mut cmd_buf.cursor),
            });
        }
        if cmd_buf.ptr.is_null() || !(cmd_buf.ptr as usize).is_multiple_of(16) {
            return Err(KalpaResult::ERR_NULL_PTR);
        }
        // SAFETY: Caller guarantees `cmd_buf.ptr` is valid for `cmd_buf.cap` writable bytes for `'a`.
        let slice = unsafe { core::slice::from_raw_parts_mut(cmd_buf.ptr, cmd_buf.cap) };
        let start = cmd_buf.cursor;
        Ok(Self {
            buf: slice,
            cursor: start,
            out_cursor: Some(&mut cmd_buf.cursor),
        })
    }

    /// Current byte offset written into the buffer.
    pub const fn cursor(&self) -> usize {
        self.cursor
    }

    /// Remaining writable bytes in the underlying slab.
    pub const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.cursor)
    }

    /// Returns the written prefix slice.
    pub fn written(&self) -> &[u8] {
        &self.buf[..self.cursor]
    }

    /// Encodes `cmd` transactionally at the next 16-byte-aligned offset.
    pub fn write(&mut self, cmd: KalpaCmd<'_>) -> Result<(), KalpaResult> {
        let (payload_len, total_bytes) = cmd.encoded_len()?;
        if total_bytes > self.remaining() {
            return Err(KalpaResult::ERR_OUT_OF_MEMORY);
        }
        let payload_len_u32 =
            u32::try_from(payload_len).map_err(|_| KalpaResult::ERR_OUT_OF_MEMORY)?;
        let start = self.cursor;
        let end = start + total_bytes;
        self.buf[start..end].fill(0);

        match cmd {
            KalpaCmd::Spawn {
                parent,
                temp_slot,
                comps,
            } => {
                let (p_kind, p_ref) = parent.encode();
                let comp_count =
                    u32::try_from(comps.len()).map_err(|_| KalpaResult::ERR_INVALID_ARG)?;
                self.write_header(start, CmdOpcode::Spawn, p_kind, payload_len_u32, 0);
                self.write_u64(start + 16, p_ref);
                self.write_u32(start + 24, temp_slot);
                self.write_u32(start + 28, comp_count);
                self.write_comps(start + 32, comps)?;
            }
            KalpaCmd::SpawnBatch { count, comps } => {
                let comp_count =
                    u32::try_from(comps.len()).map_err(|_| KalpaResult::ERR_INVALID_ARG)?;
                self.write_header(start, CmdOpcode::SpawnBatch, 0, payload_len_u32, 0);
                self.write_u32(start + 16, count);
                self.write_u32(start + 20, comp_count);
                let mut pos = start + 32;
                for c in comps {
                    let len_u32 =
                        u32::try_from(c.bytes.len()).map_err(|_| KalpaResult::ERR_OUT_OF_MEMORY)?;
                    self.write_u32(pos, c.comp.0);
                    self.write_u32(pos + 4, len_u32);
                    self.write_u32(pos + 8, c.align);
                    pos += 16;
                    self.buf[pos..pos + c.bytes.len()].copy_from_slice(c.bytes);
                    pos += align16(c.bytes.len());
                }
            }
            KalpaCmd::Despawn { target } => {
                let (kind, bits) = target.encode();
                self.write_header(start, CmdOpcode::Despawn, kind, 16, 0);
                self.write_u64(start + 16, bits);
            }
            KalpaCmd::Insert { target, comps } => {
                let (kind, bits) = target.encode();
                let comp_count =
                    u32::try_from(comps.len()).map_err(|_| KalpaResult::ERR_INVALID_ARG)?;
                self.write_header(start, CmdOpcode::Insert, kind, payload_len_u32, 0);
                self.write_u64(start + 16, bits);
                self.write_u32(start + 24, comp_count);
                self.write_comps(start + 32, comps)?;
            }
            KalpaCmd::Remove { target, comp } => {
                let (kind, bits) = target.encode();
                self.write_header(start, CmdOpcode::Remove, kind, 16, 0);
                self.write_u64(start + 16, bits);
                self.write_u32(start + 24, comp.0);
            }
            KalpaCmd::InsertRes { comp } => {
                let len_u32 =
                    u32::try_from(comp.bytes.len()).map_err(|_| KalpaResult::ERR_OUT_OF_MEMORY)?;
                self.write_header(start, CmdOpcode::InsertRes, 0, payload_len_u32, 0);
                self.write_u32(start + 16, comp.comp.0);
                self.write_u32(start + 20, len_u32);
                self.write_u32(start + 24, comp.align);
                self.buf[start + 32..start + 32 + comp.bytes.len()].copy_from_slice(comp.bytes);
            }
            KalpaCmd::RemoveRes { res } => {
                self.write_header(start, CmdOpcode::RemoveRes, 0, 16, 0);
                self.write_u32(start + 16, res.0);
            }
            KalpaCmd::SetState {
                state,
                next_variant,
                force,
            } => {
                self.write_header(start, CmdOpcode::SetState, u8::from(force), 16, 0);
                self.write_u32(start + 16, state.0);
                self.write_u32(start + 20, next_variant);
            }
            KalpaCmd::Trigger {
                target,
                event,
                bytes,
            } => {
                let (kind, bits) = target.encode();
                let len_u32 =
                    u32::try_from(bytes.len()).map_err(|_| KalpaResult::ERR_OUT_OF_MEMORY)?;
                self.write_header(start, CmdOpcode::Trigger, kind, payload_len_u32, 0);
                self.write_u64(start + 16, bits);
                self.write_u32(start + 24, event.0);
                self.write_u32(start + 28, len_u32);
                self.buf[start + 32..start + 32 + bytes.len()].copy_from_slice(bytes);
            }
            KalpaCmd::SendMsg { msg, bytes } => {
                let len_u32 =
                    u32::try_from(bytes.len()).map_err(|_| KalpaResult::ERR_OUT_OF_MEMORY)?;
                self.write_header(start, CmdOpcode::SendMsg, 0, payload_len_u32, 0);
                self.write_u32(start + 16, msg.0);
                self.write_u32(start + 20, len_u32);
                self.buf[start + 32..start + 32 + bytes.len()].copy_from_slice(bytes);
            }
            KalpaCmd::Observe {
                target,
                observer_idx,
            } => {
                let (kind, bits) = target.encode();
                self.write_header(start, CmdOpcode::Observe, 0, 16, 0);
                self.write_u64(start + 16, bits);
                self.write_u32(start + 24, observer_idx);
                self.buf[start + 28] = kind;
            }
            KalpaCmd::AddRelation {
                source,
                target,
                rel,
            } => {
                self.write_relation(start, CmdOpcode::AddRelation, source, target, rel);
            }
            KalpaCmd::RemoveRelation {
                source,
                target,
                rel,
            } => {
                self.write_relation(start, CmdOpcode::RemoveRelation, source, target, rel);
            }
            KalpaCmd::DebugGizmo {
                kind,
                radius,
                p0,
                p1,
                color,
            } => {
                self.write_header(start, CmdOpcode::DebugGizmo, 0, 48, 0);
                self.buf[start + 16] = kind;
                self.write_u32(start + 20, radius.to_bits());
                for (i, v) in p0.into_iter().enumerate() {
                    self.write_u32(start + 24 + i * 4, v.to_bits());
                }
                for (i, v) in p1.into_iter().enumerate() {
                    self.write_u32(start + 36 + i * 4, v.to_bits());
                }
                for (i, v) in color.into_iter().enumerate() {
                    self.write_u32(start + 48 + i * 4, v.to_bits());
                }
            }
        }

        self.cursor = end;
        if let Some(out) = self.out_cursor.as_deref_mut() {
            *out = self.cursor;
        }
        Ok(())
    }

    fn write_header(
        &mut self,
        offset: usize,
        op: CmdOpcode,
        flags: u8,
        payload_len: u32,
        aux: u64,
    ) {
        self.buf[offset] = op as u8;
        self.buf[offset + 1] = flags;
        self.write_u32(offset + 4, payload_len);
        self.write_u64(offset + 8, aux);
    }

    fn write_comps(&mut self, mut pos: usize, comps: &[CmdComp<'_>]) -> Result<(), KalpaResult> {
        for c in comps {
            let len_u32 =
                u32::try_from(c.bytes.len()).map_err(|_| KalpaResult::ERR_OUT_OF_MEMORY)?;
            self.write_u32(pos, c.comp.0);
            self.write_u32(pos + 4, len_u32);
            self.write_u32(pos + 8, c.align);
            pos += 16;
            self.buf[pos..pos + c.bytes.len()].copy_from_slice(c.bytes);
            pos += align16(c.bytes.len());
        }
        Ok(())
    }

    fn write_relation(
        &mut self,
        start: usize,
        op: CmdOpcode,
        source: EntityTarget,
        target: EntityTarget,
        rel: HandleId,
    ) {
        let (s_kind, s_bits) = source.encode();
        let (t_kind, t_bits) = target.encode();
        self.write_header(start, op, 0, 32, 0);
        self.write_u64(start + 16, s_bits);
        self.write_u64(start + 24, t_bits);
        self.write_u32(start + 32, rel.0);
        self.buf[start + 36] = s_kind;
        self.buf[start + 37] = t_kind;
    }

    fn write_u32(&mut self, offset: usize, val: u32) {
        self.buf[offset..offset + 4].copy_from_slice(&val.to_ne_bytes());
    }

    fn write_u64(&mut self, offset: usize, val: u64) {
        self.buf[offset..offset + 8].copy_from_slice(&val.to_ne_bytes());
    }
}

impl Drop for CmdWriter<'_> {
    fn drop(&mut self) {
        if let Some(out) = self.out_cursor.as_deref_mut() {
            *out = self.cursor;
        }
    }
}

const _: () = {
    assert!(size_of::<CmdHeader>() == 16 && align_of::<CmdHeader>() == 8);
    assert!(offset_of!(CmdHeader, opcode) == 0);
    assert!(offset_of!(CmdHeader, flags) == 1);
    assert!(offset_of!(CmdHeader, reserved) == 2);
    assert!(offset_of!(CmdHeader, payload_len) == 4);
    assert!(offset_of!(CmdHeader, aux) == 8);

    assert!(size_of::<CmdCompHeader>() == 16 && align_of::<CmdCompHeader>() == 4);
    assert!(offset_of!(CmdCompHeader, comp) == 0);
    assert!(offset_of!(CmdCompHeader, byte_len) == 4);
    assert!(offset_of!(CmdCompHeader, align) == 8);
    assert!(offset_of!(CmdCompHeader, _pad) == 12);
};
