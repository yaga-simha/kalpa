//! 16-byte-aligned `CmdBuf` emission, `TempSlot` spawn trees, `SpawnBatch`, and Seam 3 sync.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{self, InstBuilder, MemFlagsData, Value};
use kalpa_abi::{
    CmdOpcode, ENTITY_REF_EXISTING, ENTITY_REF_ROOT, ENTITY_REF_TEMP, LOG_LEVEL_ERROR,
    RESOLVE_KIND_COMP, RESOLVE_KIND_EVENT, RESOLVE_KIND_MSG, RESOLVE_KIND_REL, RESOLVE_KIND_STATE,
};

use super::emit::{FnEmitCtx, LocalBinding};
use super::expr::{alloc_stack_slot, emit_mem_zero, store_val_to_mem};
use super::types::KratuError;
use crate::mir::{MirExpr, MirSpawn, MirSpawnComp, MirType, align_up};

/// Acquires/grows a `CmdBuf` (either `ChunkView.cmd_buf` or Seam 3 standalone stack `CmdBuf`),
/// executes `emit_fn(ctx, cmd_buf_ptr)`, and syncs standalone `CmdBuf` back to `WorkerSysCtx`.
struct CmdScope {
    cmd_buf_ptr: Value,
    is_standalone: bool,
}

impl FnEmitCtx<'_, '_> {
    fn enter_cmd_scope(&mut self) -> CmdScope {
        if let Some(cb) = self.chunk_cmd_buf {
            CmdScope {
                cmd_buf_ptr: cb,
                is_standalone: false,
            }
        } else {
            let ss = alloc_stack_slot(&mut self.builder, 24, 8);
            let ptr = self.builder.ins().stack_addr(self.ptr_ty, ss, 0);
            let zero = self.builder.ins().iconst(ir::types::I64, 0);
            let flags = MemFlagsData::new();
            self.builder.ins().store(flags, zero, ptr, 0);
            self.builder.ins().store(flags, zero, ptr, 8);
            self.builder.ins().store(flags, zero, ptr, 16);
            CmdScope {
                cmd_buf_ptr: ptr,
                is_standalone: true,
            }
        }
    }

    fn finish_cmd_scope(&mut self, scope: &CmdScope) -> Result<(), KratuError> {
        if scope.is_standalone {
            let zero = self.builder.ins().iconst(self.ptr_ty, 0);
            let _ = self.call_slot6_cmd_grow(scope.cmd_buf_ptr, zero)?;
        }
        Ok(())
    }

    /// Reserves `total_bytes` (must be multiple of 16) in `cmd_buf_ptr`, runs `write_body(self, rec_ptr)`,
    /// and advances `cmd_buf.cursor` by `total_bytes`.
    fn with_cmd_record<F>(
        &mut self,
        scope: &CmdScope,
        total_bytes: Value,
        write_body: F,
    ) -> Result<(), KratuError>
    where
        F: FnOnce(&mut Self, Value) -> Result<(), KratuError>,
    {
        let flags = MemFlagsData::new();
        let cb = scope.cmd_buf_ptr;
        let cur = self.builder.ins().load(self.ptr_ty, flags, cb, 8);
        let cap = self.builder.ins().load(self.ptr_ty, flags, cb, 16);
        let avail = self.builder.ins().isub(cap, cur);
        let need_grow = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, avail, total_bytes);

        let grow_b = self.builder.create_block();
        let write_b = self.builder.create_block();
        let done_b = self.builder.create_block();
        self.builder
            .ins()
            .brif(need_grow, grow_b, &[], write_b, &[]);

        self.builder.switch_to_block(grow_b);
        self.builder.seal_block(grow_b);
        let res = self.call_slot6_cmd_grow(cb, total_bytes)?;
        let grow_ok = self.builder.ins().icmp_imm_u(IntCC::Equal, res, 0);
        self.builder.ins().brif(grow_ok, write_b, &[], done_b, &[]);

        self.builder.switch_to_block(write_b);
        self.builder.seal_block(write_b);
        let ptr = self.builder.ins().load(self.ptr_ty, flags, cb, 0);
        let cur2 = self.builder.ins().load(self.ptr_ty, flags, cb, 8);
        let rec_ptr = self.builder.ins().iadd(ptr, cur2);
        write_body(self, rec_ptr)?;
        let new_cur = self.builder.ins().iadd(cur2, total_bytes);
        self.builder.ins().store(flags, new_cur, cb, 8);
        self.builder.ins().jump(done_b, &[]);

        self.builder.switch_to_block(done_b);
        self.builder.seal_block(done_b);
        Ok(())
    }

    fn write_cmd_header(
        &mut self,
        rec_ptr: Value,
        opcode: CmdOpcode,
        cmd_flags: u8,
        payload_len: Value,
    ) {
        let flags = MemFlagsData::new();
        let op_v = self
            .builder
            .ins()
            .iconst(ir::types::I8, i64::from(opcode as u8));
        let fl_v = self
            .builder
            .ins()
            .iconst(ir::types::I8, i64::from(cmd_flags));
        let rsv_v = self.builder.ins().iconst(ir::types::I16, 0);
        let aux_v = self.builder.ins().iconst(ir::types::I64, 0);
        self.builder.ins().store(flags, op_v, rec_ptr, 0);
        self.builder.ins().store(flags, fl_v, rec_ptr, 1);
        self.builder.ins().store(flags, rsv_v, rec_ptr, 2);
        self.builder.ins().store(flags, payload_len, rec_ptr, 4);
        self.builder.ins().store(flags, aux_v, rec_ptr, 8);
    }

    fn write_comp_header(
        &mut self,
        hdr_ptr: Value,
        comp_handle: Value,
        byte_len: Value,
        align: u32,
    ) {
        let flags = MemFlagsData::new();
        let al_v = self
            .builder
            .ins()
            .iconst(ir::types::I32, i64::from(align.max(1)));
        let z_v = self.builder.ins().iconst(ir::types::I32, 0);
        self.builder.ins().store(flags, comp_handle, hdr_ptr, 0);
        self.builder.ins().store(flags, byte_len, hdr_ptr, 4);
        self.builder.ins().store(flags, al_v, hdr_ptr, 8);
        self.builder.ins().store(flags, z_v, hdr_ptr, 12);
    }

    fn materialize_spawn_comp(
        &mut self,
        comp: &MirSpawnComp,
        dst: Value,
    ) -> Result<(), KratuError> {
        if comp.size == 0 {
            return Ok(());
        }
        self.init_bytes_into(dst, comp.size, &comp.default_bytes);
        for (off, expr) in &comp.field_writes {
            let expected = self.lookup_comp_field_type(&comp.comp_name, *off);
            let fptr = self.builder.ins().iadd_imm_s(dst, i64::from(*off));
            self.eval_into_mem(expr, fptr, expected.as_ref())?;
        }
        Ok(())
    }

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

    pub(crate) fn emit_cmd_spawn(&mut self, spawn: &MirSpawn) -> Result<(), KratuError> {
        let scope = self.enter_cmd_scope();
        let mut next_fallback_slot = 1u32;
        self.emit_spawn_node(&scope, spawn, ENTITY_REF_ROOT, 0, &mut next_fallback_slot)?;
        self.finish_cmd_scope(&scope)
    }

    pub(crate) fn emit_spawn_in_chunk(&mut self, spawn: &MirSpawn) -> Result<(), KratuError> {
        let scope = self.enter_cmd_scope();
        let mut next_fallback_slot = 1u32;
        self.emit_spawn_node(&scope, spawn, ENTITY_REF_ROOT, 0, &mut next_fallback_slot)
    }

    fn emit_spawn_node(
        &mut self,
        scope: &CmdScope,
        node: &MirSpawn,
        parent_kind: u8,
        parent_ref: u64,
        next_fallback_slot: &mut u32,
    ) -> Result<(), KratuError> {
        let temp_slot = if !node.children.is_empty() {
            let slot = node.temp_slot.unwrap_or_else(|| {
                let s = *next_fallback_slot;
                *next_fallback_slot = s + 1;
                s
            });
            if slot >= *next_fallback_slot {
                *next_fallback_slot = slot + 1;
            }
            slot
        } else {
            node.temp_slot.unwrap_or(0)
        };

        let mut payload_len: u32 = 16;
        for c in &node.comps {
            payload_len = payload_len
                .saturating_add(16)
                .saturating_add(align_up(c.size, 16));
        }
        let total = 16 + align_up(payload_len, 16);
        let total_v = self.builder.ins().iconst(self.ptr_ty, i64::from(total));
        let plen_v = self
            .builder
            .ins()
            .iconst(ir::types::I32, i64::from(payload_len));

        self.with_cmd_record(scope, total_v, |ctx, rec_ptr| {
            emit_mem_zero(&mut ctx.builder, ctx.ptr_ty, rec_ptr, total);
            ctx.write_cmd_header(rec_ptr, CmdOpcode::Spawn, parent_kind, plen_v);
            let flags = MemFlagsData::new();
            let pref_v = ctx.builder.ins().iconst(ir::types::I64, parent_ref as i64);
            let slot_v = ctx
                .builder
                .ins()
                .iconst(ir::types::I32, i64::from(temp_slot));
            let ccnt_v = ctx
                .builder
                .ins()
                .iconst(ir::types::I32, node.comps.len() as i64);
            ctx.builder.ins().store(flags, pref_v, rec_ptr, 16);
            ctx.builder.ins().store(flags, slot_v, rec_ptr, 24);
            ctx.builder.ins().store(flags, ccnt_v, rec_ptr, 28);

            let mut off: i64 = 32;
            for c in &node.comps {
                let h_idx = ctx.data.handle_index(RESOLVE_KIND_COMP, &c.comp_name)?;
                let ch = ctx.load_handle(h_idx);
                let hdr_ptr = ctx.builder.ins().iadd_imm_s(rec_ptr, off);
                let blen_v = ctx.builder.ins().iconst(ir::types::I32, i64::from(c.size));
                ctx.write_comp_header(hdr_ptr, ch, blen_v, c.align);
                let data_ptr = ctx.builder.ins().iadd_imm_s(rec_ptr, off + 16);
                ctx.materialize_spawn_comp(c, data_ptr)?;
                off += 16 + i64::from(align_up(c.size, 16));
            }
            Ok(())
        })?;

        for ch in &node.children {
            self.emit_spawn_node(
                scope,
                ch,
                ENTITY_REF_TEMP,
                u64::from(temp_slot),
                next_fallback_slot,
            )?;
        }
        Ok(())
    }

    pub(crate) fn emit_cmd_spawn_batch(
        &mut self,
        var_name: &str,
        start: &MirExpr,
        end: &MirExpr,
        inclusive: bool,
        item: &MirSpawn,
    ) -> Result<(), KratuError> {
        let var_ty = start.ty();
        let signed = var_ty.is_signed_int();
        let s_val = self.eval_expr(start)?;
        let e_val = self.eval_expr(end)?;
        let s64 = if self.builder.func.dfg.value_type(s_val) == ir::types::I64 {
            s_val
        } else if signed {
            self.builder.ins().sextend(ir::types::I64, s_val)
        } else {
            self.builder.ins().uextend(ir::types::I64, s_val)
        };
        let e64 = if self.builder.func.dfg.value_type(e_val) == ir::types::I64 {
            e_val
        } else if signed {
            self.builder.ins().sextend(ir::types::I64, e_val)
        } else {
            self.builder.ins().uextend(ir::types::I64, e_val)
        };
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
        let z64 = self.builder.ins().iconst(ir::types::I64, 0);
        let cnt64 = self.builder.ins().select(empty, z64, raw_cnt);

        // Guard against zero count & cap against per-invocation loop_fuel.
        let non_empty = self.builder.ins().icmp_imm_u(IntCC::NotEqual, cnt64, 0);
        let run_b = self.builder.create_block();
        let skip_b = self.builder.create_block();
        self.builder.ins().brif(non_empty, run_b, &[], skip_b, &[]);

        self.builder.switch_to_block(run_b);
        self.builder.seal_block(run_b);
        let fuel32 = self.builder.use_var(self.loop_fuel_var);
        let fuel64 = self.builder.ins().uextend(ir::types::I64, fuel32);
        let exceeded = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, cnt64, fuel64);
        let ovf_b = self.builder.create_block();
        let cap_done_b = self.builder.create_block();
        self.builder.append_block_param(cap_done_b, ir::types::I64);
        self.builder
            .ins()
            .brif(exceeded, ovf_b, &[], cap_done_b, &[cnt64.into()]);

        self.builder.switch_to_block(ovf_b);
        self.builder.seal_block(ovf_b);
        self.emit_log_static(LOG_LEVEL_ERROR, "kratu_jit", "loop fuel exhausted");
        self.builder.ins().jump(cap_done_b, &[fuel64.into()]);

        self.builder.switch_to_block(cap_done_b);
        self.builder.seal_block(cap_done_b);
        let count64 = self.builder.block_params(cap_done_b)[0];
        let count32 = self.builder.ins().ireduce(ir::types::I32, count64);
        let new_fuel = self.builder.ins().isub(fuel32, count32);
        self.builder.def_var(self.loop_fuel_var, new_fuel);

        let emit_b = self.builder.create_block();
        let has_count = self.builder.ins().icmp_imm_u(IntCC::NotEqual, count64, 0);
        self.builder.ins().brif(has_count, emit_b, &[], skip_b, &[]);

        self.builder.switch_to_block(emit_b);
        self.builder.seal_block(emit_b);

        // Compute dynamic payload_len = 16 + sum(16 + align16(count64 * c.size)).
        let mut payload_len64 = self.builder.ins().iconst(self.ptr_ty, 16);
        for c in &item.comps {
            let blen = self.builder.ins().imul_imm_s(count64, i64::from(c.size));
            let blen_15 = self.builder.ins().iadd_imm_s(blen, 15);
            let mask = self.builder.ins().iconst(self.ptr_ty, !15i64);
            let aligned = self.builder.ins().band(blen_15, mask);
            let block = self.builder.ins().iadd_imm_s(aligned, 16);
            payload_len64 = self.builder.ins().iadd(payload_len64, block);
        }
        let payload_len32 = self.builder.ins().ireduce(ir::types::I32, payload_len64);
        let total_bytes = {
            let p15 = self.builder.ins().iadd_imm_s(payload_len64, 15);
            let mask = self.builder.ins().iconst(self.ptr_ty, !15i64);
            let ap = self.builder.ins().band(p15, mask);
            self.builder.ins().iadd_imm_s(ap, 16)
        };

        let scope = self.enter_cmd_scope();
        let saved_var = self.locals.get(var_name).cloned();
        self.with_cmd_record(&scope, total_bytes, |ctx, rec_ptr| {
            ctx.write_cmd_header(rec_ptr, CmdOpcode::SpawnBatch, 0, payload_len32);
            let flags = MemFlagsData::new();
            let ccnt_v = ctx
                .builder
                .ins()
                .iconst(ir::types::I32, item.comps.len() as i64);
            ctx.builder.ins().store(flags, count32, rec_ptr, 16);
            ctx.builder.ins().store(flags, ccnt_v, rec_ptr, 20);
            ctx.builder.ins().store(flags, z64, rec_ptr, 24);

            let cur_off_var = ctx.builder.declare_var(ctx.ptr_ty);
            let init_off = ctx.builder.ins().iconst(ctx.ptr_ty, 32);
            ctx.builder.def_var(cur_off_var, init_off);

            let orig_cty = super::expr::clif_scalar_type(&var_ty).unwrap_or(ir::types::I64);
            let ind_var = ctx.builder.declare_var(orig_cty);
            ctx.locals.insert(
                var_name.to_owned(),
                LocalBinding::Scalar {
                    var: ind_var,
                    ty: var_ty.clone(),
                    mutable: false,
                },
            );

            for c in &item.comps {
                let comp_off = ctx.builder.use_var(cur_off_var);
                let hdr_ptr = ctx.builder.ins().iadd(rec_ptr, comp_off);
                let h_idx = ctx.data.handle_index(RESOLVE_KIND_COMP, &c.comp_name)?;
                let ch = ctx.load_handle(h_idx);
                let blen64 = ctx.builder.ins().imul_imm_s(count64, i64::from(c.size));
                let blen32 = ctx.builder.ins().ireduce(ir::types::I32, blen64);
                ctx.write_comp_header(hdr_ptr, ch, blen32, c.align);

                let data_base = ctx.builder.ins().iadd_imm_s(hdr_ptr, 16);
                let blen_15 = ctx.builder.ins().iadd_imm_s(blen64, 15);
                let mask = ctx.builder.ins().iconst(ctx.ptr_ty, !15i64);
                let aligned_blen = ctx.builder.ins().band(blen_15, mask);

                // Zero tail padding bytes `[blen64 .. aligned_blen)`.
                let pad_var = ctx.builder.declare_var(ctx.ptr_ty);
                ctx.builder.def_var(pad_var, blen64);
                let pad_hdr = ctx.builder.create_block();
                let pad_body = ctx.builder.create_block();
                let pad_done = ctx.builder.create_block();
                ctx.builder.ins().jump(pad_hdr, &[]);
                ctx.builder.switch_to_block(pad_hdr);
                let pcur = ctx.builder.use_var(pad_var);
                let pcond = ctx
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, pcur, aligned_blen);
                ctx.builder.ins().brif(pcond, pad_body, &[], pad_done, &[]);
                ctx.builder.switch_to_block(pad_body);
                ctx.builder.seal_block(pad_body);
                let pp = ctx.builder.ins().iadd(data_base, pcur);
                let z8 = ctx.builder.ins().iconst(ir::types::I8, 0);
                ctx.builder.ins().store(flags, z8, pp, 0);
                let pnext = ctx.builder.ins().iadd_imm_s(pcur, 1);
                ctx.builder.def_var(pad_var, pnext);
                ctx.builder.ins().jump(pad_hdr, &[]);
                ctx.builder.seal_block(pad_hdr);
                ctx.builder.switch_to_block(pad_done);
                ctx.builder.seal_block(pad_done);

                // Populate `count64` elements `[0..count64)`.
                let idx_var = ctx.builder.declare_var(ctx.ptr_ty);
                ctx.builder.def_var(idx_var, z64);
                let hdr = ctx.builder.create_block();
                let body = ctx.builder.create_block();
                let done = ctx.builder.create_block();
                ctx.builder.ins().jump(hdr, &[]);
                ctx.builder.switch_to_block(hdr);
                let iv = ctx.builder.use_var(idx_var);
                let lcond = ctx.builder.ins().icmp(IntCC::UnsignedLessThan, iv, count64);
                ctx.builder.ins().brif(lcond, body, &[], done, &[]);
                ctx.builder.switch_to_block(body);
                ctx.builder.seal_block(body);

                let val64 = ctx.builder.ins().iadd(s64, iv);
                let val_typed = if orig_cty == ir::types::I64 {
                    val64
                } else {
                    ctx.builder.ins().ireduce(orig_cty, val64)
                };
                ctx.builder.def_var(ind_var, val_typed);

                let elem_off = ctx.builder.ins().imul_imm_s(iv, i64::from(c.size));
                let elem_dst = ctx.builder.ins().iadd(data_base, elem_off);
                ctx.materialize_spawn_comp(c, elem_dst)?;

                let inext = ctx.builder.ins().iadd_imm_s(iv, 1);
                ctx.builder.def_var(idx_var, inext);
                ctx.builder.ins().jump(hdr, &[]);
                ctx.builder.seal_block(hdr);
                ctx.builder.switch_to_block(done);
                ctx.builder.seal_block(done);

                let step_total = ctx.builder.ins().iadd_imm_s(aligned_blen, 16);
                let next_comp_off = ctx.builder.ins().iadd(comp_off, step_total);
                ctx.builder.def_var(cur_off_var, next_comp_off);
            }
            Ok(())
        })?;
        if let Some(prev) = saved_var {
            self.locals.insert(var_name.to_owned(), prev);
        } else {
            self.locals.remove(var_name);
        }
        self.finish_cmd_scope(&scope)?;
        self.builder.ins().jump(skip_b, &[]);

        self.builder.switch_to_block(skip_b);
        self.builder.seal_block(skip_b);
        Ok(())
    }

    pub(crate) fn emit_cmd_insert(
        &mut self,
        entity: &MirExpr,
        comps: &[MirSpawnComp],
    ) -> Result<(), KratuError> {
        let ent = self.eval_expr(entity)?;
        let mut payload_len: u32 = 16;
        for c in comps {
            payload_len = payload_len
                .saturating_add(16)
                .saturating_add(align_up(c.size, 16));
        }
        let total = 16 + align_up(payload_len, 16);
        let total_v = self.builder.ins().iconst(self.ptr_ty, i64::from(total));
        let plen_v = self
            .builder
            .ins()
            .iconst(ir::types::I32, i64::from(payload_len));

        let scope = self.enter_cmd_scope();
        self.with_cmd_record(&scope, total_v, |ctx, rec_ptr| {
            emit_mem_zero(&mut ctx.builder, ctx.ptr_ty, rec_ptr, total);
            ctx.write_cmd_header(rec_ptr, CmdOpcode::Insert, ENTITY_REF_EXISTING, plen_v);
            let flags = MemFlagsData::new();
            let ccnt_v = ctx.builder.ins().iconst(ir::types::I32, comps.len() as i64);
            let z32 = ctx.builder.ins().iconst(ir::types::I32, 0);
            ctx.builder.ins().store(flags, ent, rec_ptr, 16);
            ctx.builder.ins().store(flags, ccnt_v, rec_ptr, 24);
            ctx.builder.ins().store(flags, z32, rec_ptr, 28);
            let mut off: i64 = 32;
            for c in comps {
                let h_idx = ctx.data.handle_index(RESOLVE_KIND_COMP, &c.comp_name)?;
                let ch = ctx.load_handle(h_idx);
                let hdr_ptr = ctx.builder.ins().iadd_imm_s(rec_ptr, off);
                let blen_v = ctx.builder.ins().iconst(ir::types::I32, i64::from(c.size));
                ctx.write_comp_header(hdr_ptr, ch, blen_v, c.align);
                let data_ptr = ctx.builder.ins().iadd_imm_s(rec_ptr, off + 16);
                ctx.materialize_spawn_comp(c, data_ptr)?;
                off += 16 + i64::from(align_up(c.size, 16));
            }
            Ok(())
        })?;
        self.finish_cmd_scope(&scope)
    }

    pub(crate) fn emit_cmd_remove(
        &mut self,
        entity: &MirExpr,
        comps: &[String],
    ) -> Result<(), KratuError> {
        let ent = self.eval_expr(entity)?;
        let scope = self.enter_cmd_scope();
        let total_v = self.builder.ins().iconst(self.ptr_ty, 32);
        let plen_v = self.builder.ins().iconst(ir::types::I32, 16);
        for comp_name in comps {
            let h_idx = self.data.handle_index(RESOLVE_KIND_COMP, comp_name)?;
            self.with_cmd_record(&scope, total_v, |ctx, rec_ptr| {
                emit_mem_zero(&mut ctx.builder, ctx.ptr_ty, rec_ptr, 32);
                ctx.write_cmd_header(rec_ptr, CmdOpcode::Remove, ENTITY_REF_EXISTING, plen_v);
                let flags = MemFlagsData::new();
                let ch = ctx.load_handle(h_idx);
                ctx.builder.ins().store(flags, ent, rec_ptr, 16);
                ctx.builder.ins().store(flags, ch, rec_ptr, 24);
                Ok(())
            })?;
        }
        self.finish_cmd_scope(&scope)
    }

    pub(crate) fn emit_cmd_despawn_val(&mut self, ent: Value) -> Result<(), KratuError> {
        let scope = self.enter_cmd_scope();
        let total_v = self.builder.ins().iconst(self.ptr_ty, 32);
        let plen_v = self.builder.ins().iconst(ir::types::I32, 16);
        self.with_cmd_record(&scope, total_v, |ctx, rec_ptr| {
            emit_mem_zero(&mut ctx.builder, ctx.ptr_ty, rec_ptr, 32);
            ctx.write_cmd_header(rec_ptr, CmdOpcode::Despawn, ENTITY_REF_EXISTING, plen_v);
            ctx.builder
                .ins()
                .store(MemFlagsData::new(), ent, rec_ptr, 16);
            Ok(())
        })?;
        self.finish_cmd_scope(&scope)
    }

    pub(crate) fn emit_cmd_set_state(
        &mut self,
        state: &str,
        variant: u32,
    ) -> Result<(), KratuError> {
        let h_idx = self.data.handle_index(RESOLVE_KIND_STATE, state)?;
        let scope = self.enter_cmd_scope();
        let total_v = self.builder.ins().iconst(self.ptr_ty, 32);
        let plen_v = self.builder.ins().iconst(ir::types::I32, 16);
        self.with_cmd_record(&scope, total_v, |ctx, rec_ptr| {
            emit_mem_zero(&mut ctx.builder, ctx.ptr_ty, rec_ptr, 32);
            ctx.write_cmd_header(rec_ptr, CmdOpcode::SetState, 0, plen_v);
            let flags = MemFlagsData::new();
            let sh = ctx.load_handle(h_idx);
            let vv = ctx.builder.ins().iconst(ir::types::I32, i64::from(variant));
            ctx.builder.ins().store(flags, sh, rec_ptr, 16);
            ctx.builder.ins().store(flags, vv, rec_ptr, 20);
            Ok(())
        })?;
        self.finish_cmd_scope(&scope)
    }

    pub(crate) fn emit_cmd_relation(
        &mut self,
        add: bool,
        rel: &str,
        src: &MirExpr,
        dst: &MirExpr,
    ) -> Result<(), KratuError> {
        let h_idx = self.data.handle_index(RESOLVE_KIND_REL, rel)?;
        let src_v = self.eval_expr(src)?;
        let dst_v = self.eval_expr(dst)?;
        let scope = self.enter_cmd_scope();
        let total_v = self.builder.ins().iconst(self.ptr_ty, 48);
        let plen_v = self.builder.ins().iconst(ir::types::I32, 32);
        let opcode = if add {
            CmdOpcode::AddRelation
        } else {
            CmdOpcode::RemoveRelation
        };
        self.with_cmd_record(&scope, total_v, |ctx, rec_ptr| {
            emit_mem_zero(&mut ctx.builder, ctx.ptr_ty, rec_ptr, 48);
            ctx.write_cmd_header(rec_ptr, opcode, 0, plen_v);
            let flags = MemFlagsData::new();
            let rh = ctx.load_handle(h_idx);
            let ek = ctx
                .builder
                .ins()
                .iconst(ir::types::I8, i64::from(ENTITY_REF_EXISTING));
            ctx.builder.ins().store(flags, src_v, rec_ptr, 16);
            ctx.builder.ins().store(flags, dst_v, rec_ptr, 24);
            ctx.builder.ins().store(flags, rh, rec_ptr, 32);
            ctx.builder.ins().store(flags, ek, rec_ptr, 36);
            ctx.builder.ins().store(flags, ek, rec_ptr, 37);
            Ok(())
        })?;
        self.finish_cmd_scope(&scope)
    }

    pub(crate) fn emit_cmd_trigger(
        &mut self,
        target: Option<&MirExpr>,
        event: &str,
        payload: &MirExpr,
    ) -> Result<(), KratuError> {
        let tgt_v = match target {
            Some(t) => Some(self.eval_expr(t)?),
            None => None,
        };
        self.emit_cmd_trigger_val(tgt_v, event, payload)
    }

    pub(crate) fn emit_cmd_trigger_val(
        &mut self,
        target_val: Option<Value>,
        event: &str,
        payload: &MirExpr,
    ) -> Result<(), KratuError> {
        let h_idx = self.data.handle_index(RESOLVE_KIND_EVENT, event)?;
        let p_ty = payload.ty();
        let byte_len = p_ty.size();
        let p_val = self.eval_expr(payload)?;
        let payload_len = 16 + byte_len;
        let total = 16 + align_up(payload_len, 16);
        let cmd_flags = if target_val.is_some() {
            ENTITY_REF_EXISTING
        } else {
            ENTITY_REF_ROOT
        };
        let scope = self.enter_cmd_scope();
        let total_v = self.builder.ins().iconst(self.ptr_ty, i64::from(total));
        let plen_v = self
            .builder
            .ins()
            .iconst(ir::types::I32, i64::from(payload_len));
        self.with_cmd_record(&scope, total_v, |ctx, rec_ptr| {
            emit_mem_zero(&mut ctx.builder, ctx.ptr_ty, rec_ptr, total);
            ctx.write_cmd_header(rec_ptr, CmdOpcode::Trigger, cmd_flags, plen_v);
            let flags = MemFlagsData::new();
            let tv = target_val.unwrap_or_else(|| ctx.builder.ins().iconst(ir::types::I64, 0));
            let eh = ctx.load_handle(h_idx);
            let bl_v = ctx
                .builder
                .ins()
                .iconst(ir::types::I32, i64::from(byte_len));
            ctx.builder.ins().store(flags, tv, rec_ptr, 16);
            ctx.builder.ins().store(flags, eh, rec_ptr, 24);
            ctx.builder.ins().store(flags, bl_v, rec_ptr, 28);
            if byte_len > 0 {
                let dst = ctx.builder.ins().iadd_imm_s(rec_ptr, 32);
                store_val_to_mem(&mut ctx.builder, ctx.ptr_ty, dst, &p_ty, p_val);
            }
            Ok(())
        })?;
        self.finish_cmd_scope(&scope)
    }

    pub(crate) fn emit_cmd_send_msg(
        &mut self,
        message: &str,
        payload: &MirExpr,
    ) -> Result<(), KratuError> {
        let h_idx = self.data.handle_index(RESOLVE_KIND_MSG, message)?;
        let p_ty = payload.ty();
        let byte_len = p_ty.size();
        let p_val = self.eval_expr(payload)?;
        let payload_len = 16 + byte_len;
        let total = 16 + align_up(payload_len, 16);
        let scope = self.enter_cmd_scope();
        let total_v = self.builder.ins().iconst(self.ptr_ty, i64::from(total));
        let plen_v = self
            .builder
            .ins()
            .iconst(ir::types::I32, i64::from(payload_len));
        self.with_cmd_record(&scope, total_v, |ctx, rec_ptr| {
            emit_mem_zero(&mut ctx.builder, ctx.ptr_ty, rec_ptr, total);
            ctx.write_cmd_header(rec_ptr, CmdOpcode::SendMsg, 0, plen_v);
            let flags = MemFlagsData::new();
            let mh = ctx.load_handle(h_idx);
            let bl_v = ctx
                .builder
                .ins()
                .iconst(ir::types::I32, i64::from(byte_len));
            ctx.builder.ins().store(flags, mh, rec_ptr, 16);
            ctx.builder.ins().store(flags, bl_v, rec_ptr, 20);
            if byte_len > 0 {
                let dst = ctx.builder.ins().iadd_imm_s(rec_ptr, 32);
                store_val_to_mem(&mut ctx.builder, ctx.ptr_ty, dst, &p_ty, p_val);
            }
            Ok(())
        })?;
        self.finish_cmd_scope(&scope)
    }

    pub(crate) fn emit_cmd_debug_gizmo(
        &mut self,
        kind: u8,
        args: &[MirExpr],
    ) -> Result<(), KratuError> {
        // args: Line(p0: vec3, p1: vec3, color: vec4), Sphere(center: vec3, radius: f32, color: vec4),
        //       Aabb(min: vec3, max: vec3, color: vec4)
        let (p0, p1, rad, col) = match (kind, args.len()) {
            (1, 3..) => (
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
        let scope = self.enter_cmd_scope();
        let total_v = self.builder.ins().iconst(self.ptr_ty, 64);
        let plen_v = self.builder.ins().iconst(ir::types::I32, 48);
        self.with_cmd_record(&scope, total_v, |ctx, rec_ptr| {
            emit_mem_zero(&mut ctx.builder, ctx.ptr_ty, rec_ptr, 64);
            ctx.write_cmd_header(rec_ptr, CmdOpcode::DebugGizmo, 0, plen_v);
            let flags = MemFlagsData::new();
            let kv = ctx.builder.ins().iconst(ir::types::I8, i64::from(kind));
            ctx.builder.ins().store(flags, kv, rec_ptr, 16);
            if let Some(rv) = rad {
                ctx.builder.ins().store(flags, rv, rec_ptr, 20);
            }
            for i in 0..3 {
                let f = ctx.builder.ins().load(ir::types::F32, flags, p0, i * 4);
                ctx.builder.ins().store(flags, f, rec_ptr, 24 + i * 4);
            }
            if let Some(p1v) = p1 {
                for i in 0..3 {
                    let f = ctx.builder.ins().load(ir::types::F32, flags, p1v, i * 4);
                    ctx.builder.ins().store(flags, f, rec_ptr, 36 + i * 4);
                }
            }
            for i in 0..4 {
                let f = ctx.builder.ins().load(ir::types::F32, flags, col, i * 4);
                ctx.builder.ins().store(flags, f, rec_ptr, 48 + i * 4);
            }
            Ok(())
        })?;
        self.finish_cmd_scope(&scope)
    }
}
