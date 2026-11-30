//! 16-byte-aligned `CmdBuf` emission, `TempSlot` spawn trees, `SpawnBatch`, and stack command scopes.
//!
//! # Intent
//!
//! Lower every structural ECS mutation (`spawn`, `spawn_batch`, `insert`, `remove`, `despawn`,
//! `set_state`, relations, event triggers, messages, debug gizmos) into zero-copy binary
//! records inside a host-owned [`CmdBuf`] arena slab replayed by `kalpa_runtime` at
//! `System::apply_deferred`.
//!
//! # How It Delivers
//!
//! Every record and every embedded component payload begins on a **16-byte boundary** so
//! host replay passes aligned `OwningPtr` pointers straight into Bevy's
//! `EntityWorldMut::insert_by_ids` without copying (even for 16 B-aligned `Transform`/`Quat`):
//!
//! ```text
//!   CmdBuf (24 B, align 8)              16-byte-aligned record in host arena slab
//!   ┌───────────────────────┐           ┌────────────────────────────────────────────┐
//!   │ +0  ptr: *mut u8  ────┼──────────►│ +0..16   CmdHeader (16 B)                  │
//!   │ +8  cursor: usize     │           │            opcode, flags, rsv, payload_len │
//!   │ +16 cap: usize        │           ├────────────────────────────────────────────┤
//!   └───────────────────────┘           │ +16..    Opcode sub-header + payload       │
//!                                       ├────────────────────────────────────────────┤
//!   Spawn / Insert component block:     │ tail pad to next 16 B boundary (zeroed)    │
//!     [CmdCompHeader (16 B)]            └────────────────────────────────────────────┘
//!     [raw POD bytes + zero pad to 16 B]
//!
//!   SpawnBatch component block:
//!     [CmdCompHeader (16 B)]
//!     [count * size_of::<T>() tightly strided + zero pad to 16 B at buffer end only]
//! ```
//!
//! ## Command Scopes (`ChunkView.cmd_buf` vs. Stack-Scoped Command Buffer)
//!
//! - **Inside a Slot 2 `ChunkCallbackFn`:** writes directly into `ChunkView.cmd_buf`, calling
//!   Slot 6 (`cmd_flush_or_grow`) whenever `cap - cursor < total_bytes`.
//! - **Outside a chunk callback (standalone command scope):** `FnEmitCtx::with_cmd_scope`
//!   allocates a zeroed 24 B stack [`CmdBuf`], lets Slot 6 lease a slab on first write, and
//!   syncs the final cursor back to `WorkerSysCtx` via `cmd_flush_or_grow(sys_ctx, &mut cmd_buf, 0)`.
//!
//! # Constraints & Order of Operations
//!
//! 1. **Reserve before writing:** `with_cmd_record` checks `cap - cursor < total_bytes` and
//!    calls Slot 6 before obtaining `rec_ptr`; if Slot 6 fails, the write block is skipped.
//! 2. **Zero-fill padding:** Static command records zero-initialize the full aligned record
//!    range; `SpawnBatch` zeroes only the tail padding after `count * size_of::<T>()` bytes.
//! 3. **Pre-order `TempSlot` trees:** `emit_spawn_node` emits parent `Spawn` records before
//!    children, assigning 1-based `temp_slot` indices so child `Spawn` records resolve
//!    `ENTITY_REF_TEMP(slot)` in a single forward replay pass.
//! 4. **Fuel-bounded `SpawnBatch`:** `consume_batch_fuel` clamps `count` to remaining
//!    `loop_fuel` (`65_536`) before computing payload size or writing component slices.
//!
//! # Outcomes
//!
//! Emits wire-identical binary records matching `kalpa_abi::CmdWriter`, enabling safe parallel
//! command recording on Bevy `ComputeTaskPool` workers with zero runtime allocations in JIT code.
//!
//! # Examples
//!
//! ```text
//! Before (Kratu):
//!   spawn { Transform { translation: vec3(0.0, 1.0, 0.0) }, children [ spawn { Tag } ] };
//!
//! After (two 16 B-aligned CmdBuf records emitted in pre-order):
//!   Record 0 @ +0 : CmdOpcode::Spawn (flags=ENTITY_REF_ROOT, temp_slot=1, comp_count=1)
//!                     -> CmdCompHeader(Transform, 48 B, align=16) + 48 B POD bytes
//!   Record 1 @ +96: CmdOpcode::Spawn (flags=ENTITY_REF_TEMP, parent_ref=1, comp_count=1)
//!                     -> CmdCompHeader(Tag, 0 B, align=1)
//! ```

use std::mem::{offset_of, size_of};

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{self, InstBuilder, Value};
use kalpa_abi::{
    CmdBuf, CmdCompHeader, CmdHeader, CmdOpcode, ENTITY_REF_EXISTING, ENTITY_REF_ROOT,
    ENTITY_REF_TEMP, GIZMO_KIND_SPHERE, RESOLVE_KIND_COMP, RESOLVE_KIND_EVENT, RESOLVE_KIND_MSG,
    RESOLVE_KIND_REL, RESOLVE_KIND_STATE,
};

use super::emit::{FnEmitCtx, LocalBinding};
use super::expr::{clif_scalar_type, emit_mem_zero};
use super::types::KratuError;
use crate::mir::{MirExpr, MirSpawn, MirSpawnComp, MirType, align_up};

const _: () = {
    assert!(size_of::<CmdBuf>() == 24);
    assert!(size_of::<CmdHeader>() == 16 && size_of::<CmdCompHeader>() == 16);
};

/// Active command buffer target (borrowed chunk buffer or stack-local scoped command buffer).
struct CmdScope {
    cmd_buf_ptr: Value,
    is_standalone: bool,
}

/// Typed writer pointing at the 16-byte-aligned base of a reserved `CmdBuf` record.
#[derive(Copy, Clone)]
struct CmdRecord(Value);

impl CmdRecord {
    /// Stores an SSA value at byte offset `off` within this record.
    fn store(self, ctx: &mut FnEmitCtx<'_, '_>, off: i32, val: Value) {
        ctx.store(val, self.0, off);
    }

    /// Writes a constant `u8` at byte offset `off`.
    fn u8(self, ctx: &mut FnEmitCtx<'_, '_>, off: i32, v: u8) {
        let iv = ctx.i8(i64::from(v));
        self.store(ctx, off, iv);
    }

    /// Writes a constant `u32` at byte offset `off`.
    fn u32(self, ctx: &mut FnEmitCtx<'_, '_>, off: i32, v: u32) {
        let iv = ctx.i32(i64::from(v));
        self.store(ctx, off, iv);
    }

    /// Writes a constant `u64` at byte offset `off`.
    fn u64(self, ctx: &mut FnEmitCtx<'_, '_>, off: i32, v: u64) {
        let iv = ctx.i64(v as i64);
        self.store(ctx, off, iv);
    }

    /// Copies `count` contiguous `f32` lanes from `src` into record offset `off`.
    fn f32_lanes(self, ctx: &mut FnEmitCtx<'_, '_>, off: i32, src: Value, count: i32) {
        for i in 0..count {
            let f = ctx.load_f32_lane(src, i);
            self.store(ctx, off + i * 4, f);
        }
    }

    /// Computes a pointer at byte offset `off` relative to this record's start.
    fn ptr_at(self, ctx: &mut FnEmitCtx<'_, '_>, off: i64) -> Value {
        ctx.ptr_add(self.0, off)
    }
}

/// Computes the payload byte length (`16 B` sub-header + 16 B-aligned component blocks) for
/// `CmdOpcode::Spawn` / `CmdOpcode::Insert`.
fn comps_payload_len(comps: &[MirSpawnComp]) -> u32 {
    comps.iter().fold(16u32, |acc, c| {
        acc.saturating_add(16).saturating_add(align_up(c.size, 16))
    })
}

/// Rounds an SSA pointer-width byte count up to the next 16-byte boundary.
fn align16_ir(ctx: &mut FnEmitCtx<'_, '_>, val: Value) -> Value {
    let plus15 = ctx.builder.ins().iadd_imm_s(val, 15);
    let mask = ctx.ptr_const(!15i64);
    ctx.builder.ins().band(plus15, mask)
}

impl FnEmitCtx<'_, '_> {
    /// Runs `body` against an active `CmdScope`, flushing stack-scoped buffers back to the host.
    fn with_cmd_scope<F>(&mut self, body: F) -> Result<(), KratuError>
    where
        F: FnOnce(&mut Self, &CmdScope) -> Result<(), KratuError>,
    {
        let scope = self.enter_cmd_scope();
        body(self, &scope)?;
        if scope.is_standalone {
            self.call_cmd_flush(scope.cmd_buf_ptr)?;
        }
        Ok(())
    }

    /// Reuses `ChunkView.cmd_buf` inside a chunk callback, or allocates a zeroed 24 B stack
    /// `CmdBuf` outside chunk callbacks.
    fn enter_cmd_scope(&mut self) -> CmdScope {
        if let Some(cb) = self.chunk_cmd_buf {
            CmdScope {
                cmd_buf_ptr: cb,
                is_standalone: false,
            }
        } else {
            let sz = size_of::<CmdBuf>() as u32;
            let ptr = self.alloc_stack_buf(sz, 8);
            emit_mem_zero(&mut self.builder, self.ptr_ty, ptr, sz);
            CmdScope {
                cmd_buf_ptr: ptr,
                is_standalone: true,
            }
        }
    }

    /// Reserves `total_bytes` (multiple of 16) in `scope`, growing via outlined `__kalpa_cmd_ensure`
    /// if needed, invokes `write_body(self, rec)`, and advances `CmdBuf.cursor`.
    fn with_cmd_record<F>(
        &mut self,
        scope: &CmdScope,
        total_bytes: Value,
        write_body: F,
    ) -> Result<(), KratuError>
    where
        F: FnOnce(&mut Self, CmdRecord) -> Result<(), KratuError>,
    {
        let cb = scope.cmd_buf_ptr;
        let cur_off = offset_of!(CmdBuf, cursor) as i32;
        let rec_ptr = self.call_cmd_ensure(cb, total_bytes)?;
        let ok = self.is_non_null(rec_ptr);
        self.emit_if_res(ok, |ctx| {
            write_body(ctx, CmdRecord(rec_ptr))?;
            let cur = ctx.load(ctx.ptr_ty, cb, cur_off);
            let new_cur = ctx.builder.ins().iadd(cur, total_bytes);
            ctx.store(new_cur, cb, cur_off);
            Ok(())
        })
    }

    /// Allocates and zero-initializes a fixed-size 16 B-aligned command record and writes `CmdHeader`.
    fn emit_static_cmd_record<F>(
        &mut self,
        scope: &CmdScope,
        opcode: CmdOpcode,
        cmd_flags: u8,
        payload_len: u32,
        write_payload: F,
    ) -> Result<(), KratuError>
    where
        F: FnOnce(&mut Self, CmdRecord) -> Result<(), KratuError>,
    {
        let total = 16 + align_up(payload_len, 16);
        let (total_v, plen_v) = (
            self.ptr_const(i64::from(total)),
            self.i32(i64::from(payload_len)),
        );
        self.with_cmd_record(scope, total_v, |ctx, rec| {
            ctx.mem_zero(rec.0, total)?;
            ctx.write_cmd_header(rec, opcode, cmd_flags, plen_v);
            write_payload(ctx, rec)
        })
    }

    /// Allocates a fixed-size 16 B-aligned command record and writes `CmdHeader` without
    /// pre-zeroing the entire payload (caller initializes all payload bytes + padding).
    fn emit_static_cmd_record_exact<F>(
        &mut self,
        scope: &CmdScope,
        opcode: CmdOpcode,
        cmd_flags: u8,
        payload_len: u32,
        write_payload: F,
    ) -> Result<(), KratuError>
    where
        F: FnOnce(&mut Self, CmdRecord) -> Result<(), KratuError>,
    {
        let total = 16 + align_up(payload_len, 16);
        let (total_v, plen_v) = (
            self.ptr_const(i64::from(total)),
            self.i32(i64::from(payload_len)),
        );
        self.with_cmd_record(scope, total_v, |ctx, rec| {
            ctx.write_cmd_header(rec, opcode, cmd_flags, plen_v);
            write_payload(ctx, rec)
        })
    }

    /// Writes the 16-byte `kalpa_abi::CmdHeader` at offset `0` of `rec`.
    fn write_cmd_header(&mut self, rec: CmdRecord, op: CmdOpcode, flags: u8, payload_len: Value) {
        let rsv = self.builder.ins().iconst(ir::types::I16, 0);
        rec.u8(self, offset_of!(CmdHeader, opcode) as i32, op as u8);
        rec.u8(self, offset_of!(CmdHeader, flags) as i32, flags);
        rec.store(self, offset_of!(CmdHeader, reserved) as i32, rsv);
        rec.store(self, offset_of!(CmdHeader, payload_len) as i32, payload_len);
        rec.u64(self, offset_of!(CmdHeader, aux) as i32, 0);
    }

    /// Writes a 16-byte `kalpa_abi::CmdCompHeader` (`comp`, `byte_len`, `align`, `_pad`).
    fn write_comp_header(&mut self, hdr_ptr: Value, comp: Value, byte_len: Value, align: u32) {
        let hdr = CmdRecord(hdr_ptr);
        hdr.store(self, offset_of!(CmdCompHeader, comp) as i32, comp);
        hdr.store(self, offset_of!(CmdCompHeader, byte_len) as i32, byte_len);
        hdr.u32(self, offset_of!(CmdCompHeader, align) as i32, align.max(1));
        hdr.u32(self, offset_of!(CmdCompHeader, _pad) as i32, 0);
    }

    /// Initializes `dst` from `comp.default_bytes`, then applies explicit field overrides.
    fn materialize_spawn_comp(
        &mut self,
        comp: &MirSpawnComp,
        dst: Value,
    ) -> Result<(), KratuError> {
        if comp.size == 0 {
            return Ok(());
        }
        self.init_bytes_into(dst, comp.size, &comp.default_bytes)?;
        for (off, expr) in &comp.field_writes {
            let expected = self.lookup_comp_field_type(&comp.comp_name, *off);
            let fptr = self.ptr_add(dst, i64::from(*off));
            self.eval_into_mem(expr, fptr, expected.as_ref())?;
        }
        Ok(())
    }

    /// Emits sequential `[CmdCompHeader (16 B) + payload (16 B padded)]` entries starting at `start_off`.
    fn emit_comp_entries(
        &mut self,
        rec: CmdRecord,
        start_off: i64,
        comps: &[MirSpawnComp],
    ) -> Result<(), KratuError> {
        let mut off = start_off;
        for c in comps {
            let h_idx = self.data.handle_index(RESOLVE_KIND_COMP, &c.comp_name)?;
            let ch = self.load_handle(h_idx);
            let hdr_ptr = rec.ptr_at(self, off);
            let blen_v = self.i32(i64::from(c.size));
            self.write_comp_header(hdr_ptr, ch, blen_v, c.align);
            let data_ptr = rec.ptr_at(self, off + 16);
            self.materialize_spawn_comp(c, data_ptr)?;
            let aligned = align_up(c.size, 16);
            let pad = aligned - c.size;
            if pad > 0 {
                let pad_ptr = rec.ptr_at(self, off + 16 + i64::from(c.size));
                self.mem_zero(pad_ptr, pad)?;
            }
            off += 16 + i64::from(aligned);
        }
        Ok(())
    }

    /// Looks up the expected `MirType` of a component/message field at `offset` (used so
    /// string literals widen cleanly into `InlineStr<N>` slots).
    fn lookup_comp_field_type(&self, comp_name: &str, offset: u32) -> Option<MirType> {
        self.mir
            .components
            .iter()
            .chain(self.mir.messages.iter())
            .find(|c| c.name == comp_name)
            .and_then(|c| {
                c.fields
                    .iter()
                    .find(|f| !f.is_padding && f.offset == offset)
            })
            .map(|f| f.ty.clone())
    }

    // --- Command Emitters ---

    /// Emits a `spawn { ... children [...] }` tree using a stack-scoped command buffer.
    pub(crate) fn emit_cmd_spawn(&mut self, spawn: &MirSpawn) -> Result<(), KratuError> {
        self.with_cmd_scope(|ctx, scope| {
            let mut next_slot = 1u32;
            ctx.emit_spawn_node(scope, spawn, ENTITY_REF_ROOT, 0, &mut next_slot)
        })
    }

    /// Emits a `spawn` tree directly into the active `ChunkView.cmd_buf` (no standalone flush).
    pub(crate) fn emit_spawn_in_chunk(&mut self, spawn: &MirSpawn) -> Result<(), KratuError> {
        let scope = self.enter_cmd_scope();
        let mut next_slot = 1u32;
        self.emit_spawn_node(&scope, spawn, ENTITY_REF_ROOT, 0, &mut next_slot)
    }

    /// Recursively emits one `CmdOpcode::Spawn` node, any per-entity `CmdOpcode::Observe`
    /// records, and its `ENTITY_REF_TEMP` children in pre-order.
    fn emit_spawn_node(
        &mut self,
        scope: &CmdScope,
        node: &MirSpawn,
        parent_kind: u8,
        parent_ref: u64,
        next_slot: &mut u32,
    ) -> Result<(), KratuError> {
        let needs_slot = !node.children.is_empty() || !node.observers.is_empty();
        let temp_slot = if needs_slot {
            let slot = node.temp_slot.unwrap_or_else(|| {
                let s = *next_slot;
                *next_slot = s + 1;
                s
            });
            *next_slot = (*next_slot).max(slot + 1);
            slot
        } else {
            node.temp_slot.unwrap_or(0)
        };

        // Spawn payload: [parent_ref: u64, temp_slot: u32, comp_count: u32] + comps
        let plen = comps_payload_len(&node.comps);
        self.emit_static_cmd_record_exact(
            scope,
            CmdOpcode::Spawn,
            parent_kind,
            plen,
            |ctx, rec| {
                rec.u64(ctx, 16, parent_ref);
                rec.u32(ctx, 24, temp_slot);
                rec.u32(ctx, 28, node.comps.len() as u32);
                ctx.emit_comp_entries(rec, 32, &node.comps)
            },
        )?;
        for &obs_idx in &node.observers {
            self.emit_static_cmd_record_exact(scope, CmdOpcode::Observe, 0, 16, |ctx, rec| {
                rec.u64(ctx, 16, u64::from(temp_slot));
                rec.u32(ctx, 24, obs_idx);
                rec.u8(ctx, 28, ENTITY_REF_TEMP);
                rec.u8(ctx, 29, 0);
                rec.u8(ctx, 30, 0);
                rec.u8(ctx, 31, 0);
                Ok(())
            })?;
        }
        for ch in &node.children {
            self.emit_spawn_node(scope, ch, ENTITY_REF_TEMP, u64::from(temp_slot), next_slot)?;
        }
        Ok(())
    }

    /// Evaluates `(start64, count64)` for a `start..end` / `start..=end` range, guarding
    /// against inverted ranges and full-width inclusive wraparound (`i64::MIN..=i64::MAX`).
    fn eval_range_count(
        &mut self,
        start: &MirExpr,
        end: &MirExpr,
        inclusive: bool,
    ) -> Result<(Value, Value), KratuError> {
        let signed = start.ty().is_signed_int();
        let (s_val, e_val) = (self.eval_expr(start)?, self.eval_expr(end)?);
        let (s64, e64) = (
            self.extend_to_i64(s_val, signed),
            self.extend_to_i64(e_val, signed),
        );
        let cc_empty = match (signed, inclusive) {
            (true, true) => IntCC::SignedLessThan,
            (true, false) => IntCC::SignedLessThanOrEqual,
            (false, true) => IntCC::UnsignedLessThan,
            (false, false) => IntCC::UnsignedLessThanOrEqual,
        };
        let empty = self.builder.ins().icmp(cc_empty, e64, s64);
        let diff = self.builder.ins().isub(e64, s64);
        let raw_cnt = if inclusive {
            let is_max = self.builder.ins().icmp_imm_s(IntCC::Equal, diff, -1);
            let plus1 = self.builder.ins().iadd_imm_s(diff, 1);
            self.builder.ins().select(is_max, diff, plus1)
        } else {
            diff
        };
        let z64 = self.i64(0);
        Ok((s64, self.builder.ins().select(empty, z64, raw_cnt)))
    }

    /// Emits a `CmdOpcode::SpawnBatch` record capped by remaining `loop_fuel` and `u32` payload limits.
    pub(crate) fn emit_cmd_spawn_batch(
        &mut self,
        var_name: &str,
        start: &MirExpr,
        end: &MirExpr,
        inclusive: bool,
        item: &MirSpawn,
    ) -> Result<(), KratuError> {
        let var_ty = start.ty();
        let (s64, raw_cnt64) = self.eval_range_count(start, end, inclusive)?;
        let non_empty = self.builder.ins().icmp_imm_u(IntCC::NotEqual, raw_cnt64, 0);
        self.emit_if_res(non_empty, |ctx| {
            let per_entity_bytes: u64 = item.comps.iter().map(|c| u64::from(c.size)).sum();
            let fixed_overhead: u64 = 32 + (item.comps.len() as u64) * 31;
            let max_batch_bytes: u64 = u64::from(u32::MAX / 2);
            let cnt64 = if let Some(max_safe) = max_batch_bytes
                .saturating_sub(fixed_overhead)
                .checked_div(per_entity_bytes)
            {
                let too_big = ctx.builder.ins().icmp_imm_u(
                    IntCC::UnsignedGreaterThan,
                    raw_cnt64,
                    max_safe as i64,
                );
                ctx.emit_branch_res::<KratuError, _, _>(
                    too_big,
                    ir::types::I64,
                    |c| {
                        c.emit_fault_log("spawn_batch payload exceeds limit")?;
                        Ok(c.i64(max_safe as i64))
                    },
                    |_| Ok(raw_cnt64),
                )?
            } else {
                raw_cnt64
            };
            let count64 = ctx.consume_batch_fuel(cnt64)?;
            let has_count = ctx.builder.ins().icmp_imm_u(IntCC::NotEqual, count64, 0);
            ctx.emit_if_res(has_count, |ctx| {
                let count32 = ctx.builder.ins().ireduce(ir::types::I32, count64);
                let mut payload_len64 = ctx.ptr_const(16);
                for c in &item.comps {
                    if c.size > 0 {
                        let blen = ctx.builder.ins().imul_imm_s(count64, i64::from(c.size));
                        let aligned = align16_ir(ctx, blen);
                        let block = ctx.builder.ins().iadd_imm_s(aligned, 16);
                        payload_len64 = ctx.builder.ins().iadd(payload_len64, block);
                    } else {
                        payload_len64 = ctx.builder.ins().iadd_imm_s(payload_len64, 16);
                    }
                }
                let payload_len32 = ctx.builder.ins().ireduce(ir::types::I32, payload_len64);
                let aligned_payload = align16_ir(ctx, payload_len64);
                let total_bytes = ctx.builder.ins().iadd_imm_s(aligned_payload, 16);

                let saved_var = ctx.locals.get(var_name).cloned();
                let res = ctx.with_cmd_scope(|ctx, scope| {
                    ctx.with_cmd_record(scope, total_bytes, |ctx, rec| {
                        // SpawnBatch payload: [count: u32, comp_count: u32, _pad: u64]
                        ctx.write_cmd_header(rec, CmdOpcode::SpawnBatch, 0, payload_len32);
                        rec.store(ctx, 16, count32);
                        rec.u32(ctx, 20, item.comps.len() as u32);
                        rec.u64(ctx, 24, 0);

                        let cur_off_var = ctx.builder.declare_var(ctx.ptr_ty);
                        let init_off = ctx.ptr_const(32);
                        ctx.builder.def_var(cur_off_var, init_off);

                        let orig_cty = clif_scalar_type(&var_ty).unwrap_or(ir::types::I64);
                        let ind_var = ctx.builder.declare_var(orig_cty);
                        ctx.locals.insert(
                            var_name.to_owned(),
                            LocalBinding::Scalar {
                                var: ind_var,
                                ty: var_ty.clone(),
                                mutable: false,
                            },
                        );

                        let z64 = ctx.i64(0);
                        for c in &item.comps {
                            let comp_off = ctx.builder.use_var(cur_off_var);
                            let hdr_ptr = ctx.builder.ins().iadd(rec.0, comp_off);
                            let h_idx = ctx.data.handle_index(RESOLVE_KIND_COMP, &c.comp_name)?;
                            let ch = ctx.load_handle(h_idx);
                            if c.size == 0 {
                                let z32 = ctx.i32(0);
                                ctx.write_comp_header(hdr_ptr, ch, z32, c.align);
                                let next_off = ctx.builder.ins().iadd_imm_s(comp_off, 16);
                                ctx.builder.def_var(cur_off_var, next_off);
                                continue;
                            }
                            let blen64 = ctx.builder.ins().imul_imm_s(count64, i64::from(c.size));
                            let blen32 = ctx.builder.ins().ireduce(ir::types::I32, blen64);
                            ctx.write_comp_header(hdr_ptr, ch, blen32, c.align);

                            let data_base = ctx.ptr_add(hdr_ptr, 16);
                            let aligned_blen = if c.size % 16 == 0 {
                                blen64
                            } else {
                                let ab = align16_ir(ctx, blen64);
                                let pad_len = ctx.builder.ins().isub(ab, blen64);
                                let pad_ptr = ctx.builder.ins().iadd(data_base, blen64);
                                ctx.mem_zero_dyn(pad_ptr, pad_len)?;
                                ab
                            };

                            ctx.emit_counted_loop_try(z64, count64, |ctx, iv| {
                                let val64 = ctx.builder.ins().iadd(s64, iv);
                                let val_typed = if orig_cty == ir::types::I64 {
                                    val64
                                } else {
                                    ctx.builder.ins().ireduce(orig_cty, val64)
                                };
                                ctx.builder.def_var(ind_var, val_typed);
                                let elem_off = ctx.builder.ins().imul_imm_s(iv, i64::from(c.size));
                                let elem_dst = ctx.builder.ins().iadd(data_base, elem_off);
                                ctx.materialize_spawn_comp(c, elem_dst)
                            })?;

                            let step = ctx.builder.ins().iadd_imm_s(aligned_blen, 16);
                            let next_off = ctx.builder.ins().iadd(comp_off, step);
                            ctx.builder.def_var(cur_off_var, next_off);
                        }
                        Ok(())
                    })
                });
                ctx.restore_local(var_name, saved_var);
                res
            })
        })
    }

    /// Emits `CmdOpcode::Insert` (`ENTITY_REF_EXISTING`) and/or `CmdOpcode::Observe` records.
    pub(crate) fn emit_cmd_insert(
        &mut self,
        entity: &MirExpr,
        comps: &[MirSpawnComp],
        observers: &[u32],
    ) -> Result<(), KratuError> {
        let ent = self.eval_expr(entity)?;
        self.with_cmd_scope(|ctx, scope| {
            if !comps.is_empty() {
                let plen = comps_payload_len(comps);
                ctx.emit_static_cmd_record_exact(
                    scope,
                    CmdOpcode::Insert,
                    ENTITY_REF_EXISTING,
                    plen,
                    |c, r| {
                        r.store(c, 16, ent);
                        r.u32(c, 24, comps.len() as u32);
                        r.u32(c, 28, 0);
                        c.emit_comp_entries(r, 32, comps)
                    },
                )?;
            }
            for &obs_idx in observers {
                ctx.emit_static_cmd_record_exact(scope, CmdOpcode::Observe, 0, 16, |c, r| {
                    r.store(c, 16, ent);
                    r.u32(c, 24, obs_idx);
                    r.u8(c, 28, ENTITY_REF_EXISTING);
                    r.u8(c, 29, 0);
                    r.u8(c, 30, 0);
                    r.u8(c, 31, 0);
                    Ok(())
                })?;
            }
            Ok(())
        })
    }

    /// Emits one `CmdOpcode::Remove` record per component name on `entity`.
    pub(crate) fn emit_cmd_remove(
        &mut self,
        entity: &MirExpr,
        comps: &[String],
    ) -> Result<(), KratuError> {
        let ent = self.eval_expr(entity)?;
        self.with_cmd_scope(|ctx, scope| {
            for comp_name in comps {
                let h_idx = ctx.data.handle_index(RESOLVE_KIND_COMP, comp_name)?;
                ctx.emit_static_cmd_record(
                    scope,
                    CmdOpcode::Remove,
                    ENTITY_REF_EXISTING,
                    16,
                    |c, r| {
                        let ch = c.load_handle(h_idx);
                        r.store(c, 16, ent);
                        r.store(c, 24, ch);
                        Ok(())
                    },
                )?;
            }
            Ok(())
        })
    }

    /// Emits `CmdOpcode::Despawn` for a pre-evaluated `EntityBits` SSA value.
    pub(crate) fn emit_cmd_despawn_val(&mut self, ent: Value) -> Result<(), KratuError> {
        self.with_cmd_scope(|ctx, scope| {
            ctx.emit_static_cmd_record(
                scope,
                CmdOpcode::Despawn,
                ENTITY_REF_EXISTING,
                16,
                |c, r| {
                    r.store(c, 16, ent);
                    Ok(())
                },
            )
        })
    }

    /// Emits `CmdOpcode::SetState` to queue a `NextState` transition for `(state, variant)`.
    pub(crate) fn emit_cmd_set_state(
        &mut self,
        state: &str,
        variant: u32,
    ) -> Result<(), KratuError> {
        let h_idx = self.data.handle_index(RESOLVE_KIND_STATE, state)?;
        self.with_cmd_scope(|ctx, scope| {
            ctx.emit_static_cmd_record(scope, CmdOpcode::SetState, 0, 16, |c, r| {
                let sh = c.load_handle(h_idx);
                r.store(c, 16, sh);
                r.u32(c, 20, variant);
                Ok(())
            })
        })
    }

    /// Emits `CmdOpcode::AddRelation` or `CmdOpcode::RemoveRelation` between `src` and `dst`.
    pub(crate) fn emit_cmd_relation(
        &mut self,
        add: bool,
        rel: &str,
        src: &MirExpr,
        dst: &MirExpr,
    ) -> Result<(), KratuError> {
        let h_idx = self.data.handle_index(RESOLVE_KIND_REL, rel)?;
        let (src_v, dst_v) = (self.eval_expr(src)?, self.eval_expr(dst)?);
        let op = if add {
            CmdOpcode::AddRelation
        } else {
            CmdOpcode::RemoveRelation
        };
        self.with_cmd_scope(|ctx, scope| {
            ctx.emit_static_cmd_record(scope, op, 0, 32, |c, r| {
                let rh = c.load_handle(h_idx);
                r.store(c, 16, src_v);
                r.store(c, 24, dst_v);
                r.store(c, 32, rh);
                r.u8(c, 36, ENTITY_REF_EXISTING);
                r.u8(c, 37, ENTITY_REF_EXISTING);
                Ok(())
            })
        })
    }

    /// Emits `CmdOpcode::Trigger` for a global (`target = None`) or entity-targeted event.
    pub(crate) fn emit_cmd_trigger(
        &mut self,
        target: Option<&MirExpr>,
        event: &str,
        payload: &MirExpr,
    ) -> Result<(), KratuError> {
        let tgt_v = target.map(|t| self.eval_expr(t)).transpose()?;
        self.emit_cmd_trigger_val(tgt_v, event, payload)
    }

    /// Emits `CmdOpcode::Trigger` from an already-evaluated optional `EntityBits` target.
    pub(crate) fn emit_cmd_trigger_val(
        &mut self,
        target_val: Option<Value>,
        event: &str,
        payload: &MirExpr,
    ) -> Result<(), KratuError> {
        let h_idx = self.data.handle_index(RESOLVE_KIND_EVENT, event)?;
        let flags = if target_val.is_some() {
            ENTITY_REF_EXISTING
        } else {
            ENTITY_REF_ROOT
        };
        self.emit_payload_cmd(CmdOpcode::Trigger, flags, payload, |c, r, blen| {
            let tv = target_val.unwrap_or_else(|| c.i64(0));
            let eh = c.load_handle(h_idx);
            r.store(c, 16, tv);
            r.store(c, 24, eh);
            r.u32(c, 28, blen);
        })
    }

    /// Emits `CmdOpcode::SendMsg` carrying a POD message payload.
    pub(crate) fn emit_cmd_send_msg(
        &mut self,
        message: &str,
        payload: &MirExpr,
    ) -> Result<(), KratuError> {
        let h_idx = self.data.handle_index(RESOLVE_KIND_MSG, message)?;
        self.emit_payload_cmd(CmdOpcode::SendMsg, 0, payload, |c, r, blen| {
            let mh = c.load_handle(h_idx);
            r.store(c, 16, mh);
            r.u32(c, 20, blen);
        })
    }

    /// Shared helper for payload-carrying `Trigger` and `SendMsg` records (16 B sub-header +
    /// raw POD payload at offset `+32`).
    fn emit_payload_cmd<F>(
        &mut self,
        opcode: CmdOpcode,
        cmd_flags: u8,
        payload: &MirExpr,
        write_sub_header: F,
    ) -> Result<(), KratuError>
    where
        F: FnOnce(&mut Self, CmdRecord, u32),
    {
        let p_ty = payload.ty();
        let byte_len = p_ty.size();
        let p_val = self.eval_expr(payload)?;
        self.with_cmd_scope(|ctx, scope| {
            ctx.emit_static_cmd_record(scope, opcode, cmd_flags, 16 + byte_len, |c, r| {
                write_sub_header(c, r, byte_len);
                if byte_len > 0 {
                    let dst = r.ptr_at(c, 32);
                    c.store_val_into(dst, &p_ty, p_val)?;
                }
                Ok(())
            })
        })
    }

    /// Emits `CmdOpcode::DebugGizmo` (`48 B` payload) in `BuildProfile::Dev`.
    pub(crate) fn emit_cmd_debug_gizmo(
        &mut self,
        kind: u8,
        args: &[MirExpr],
    ) -> Result<(), KratuError> {
        let (p0, p1, rad, col) = match (kind, args.len()) {
            (GIZMO_KIND_SPHERE, 3..) => (
                self.eval_expr(&args[0])?,
                None,
                Some(self.eval_expr(&args[1])?),
                self.eval_expr(&args[2])?,
            ),
            (_, 3..) => (
                self.eval_expr(&args[0])?,
                Some(self.eval_expr(&args[1])?),
                None,
                self.eval_expr(&args[2])?,
            ),
            _ => return Ok(()),
        };
        self.with_cmd_scope(|ctx, scope| {
            ctx.emit_static_cmd_record(scope, CmdOpcode::DebugGizmo, 0, 48, |c, r| {
                r.u8(c, 16, kind);
                if let Some(rv) = rad {
                    r.store(c, 20, rv);
                }
                r.f32_lanes(c, 24, p0, 3);
                if let Some(p1v) = p1 {
                    r.f32_lanes(c, 36, p1v, 3);
                }
                r.f32_lanes(c, 48, col, 4);
                Ok(())
            })
        })
    }
}
