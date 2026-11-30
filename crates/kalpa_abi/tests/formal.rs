//! Surgical Miri and Kani formal verification harnesses for `kalpa_abi`.

use core::ffi::c_void;
use core::mem::{align_of, offset_of, size_of};
use kalpa_abi::{
    ABI_VERSION, CHUNK_STOP, ChunkView, CmdBatchComp, CmdBuf, CmdComp, CmdCompHeader, CmdHeader,
    CmdOpcode, CmdWriter, ColView, ComponentDesc, ENTITY_REF_EXISTING, ENTITY_REF_ROOT,
    ENTITY_REF_TEMP, EntityBits, EntityTarget, ExportedFnDesc, FieldDesc, GIZMO_KIND_AABB,
    GIZMO_KIND_LINE, GIZMO_KIND_SPHERE, HandleId, InlineStr, KALPA_HOST_API_SLOT_COUNT, KalpaCmd,
    KalpaHostApi, KalpaResult, LOCAL_COMP_HANDLE_BIT, ModuleDesc, ObserverDesc, QueryDesc,
    QueryTermDesc, ResourceAccessDesc, StateDesc, StrView, SystemDesc, TransformLayout,
};

#[repr(C, align(16))]
struct AlignedSlab<const N: usize>([u8; N]);

impl<const N: usize> AlignedSlab<N> {
    const fn zeroed() -> Self {
        Self([0u8; N])
    }
}

fn read_u32_ne(bytes: &[u8], off: usize) -> u32 {
    let arr: [u8; 4] = bytes[off..off + 4].try_into().expect("4-byte slice");
    u32::from_ne_bytes(arr)
}

fn read_u64_ne(bytes: &[u8], off: usize) -> u64 {
    let arr: [u8; 8] = bytes[off..off + 8].try_into().expect("8-byte slice");
    u64::from_ne_bytes(arr)
}

#[test]
fn miri_cmd_writer_16b_alignment_all_opcodes() {
    let mut slab = AlignedSlab::<1024>::zeroed();
    let mut writer = CmdWriter::new(&mut slab.0).expect("16-byte aligned slice");

    let c1 = [0x11u8; 1];
    let c2 = [0x22u8; 5];
    let c3 = [0x33u8; 17];
    let comps = [
        CmdComp {
            comp: HandleId(1),
            align: 1,
            bytes: &c1,
        },
        CmdComp {
            comp: HandleId(2),
            align: 4,
            bytes: &c2,
        },
        CmdComp {
            comp: HandleId(3),
            align: 16,
            bytes: &c3,
        },
    ];

    writer
        .write(KalpaCmd::Spawn {
            parent: EntityTarget::Root,
            temp_slot: 1,
            comps: &comps,
        })
        .expect("spawn");
    assert_eq!(writer.cursor() % 16, 0);

    let batch_bytes = [0x44u8; 15];
    let batch_cols = [CmdBatchComp {
        comp: HandleId(4),
        stride: 5,
        align: 1,
        bytes: &batch_bytes,
    }];
    writer
        .write(KalpaCmd::SpawnBatch {
            count: 3,
            comps: &batch_cols,
        })
        .expect("spawn_batch");
    assert_eq!(writer.cursor() % 16, 0);

    writer
        .write(KalpaCmd::Insert {
            target: EntityTarget::Temp(1),
            comps: &comps[..2],
        })
        .expect("insert");
    writer
        .write(KalpaCmd::Remove {
            target: EntityTarget::Temp(1),
            comp: HandleId(2),
        })
        .expect("remove");
    writer
        .write(KalpaCmd::InsertRes { comp: comps[1] })
        .expect("insert_res");
    writer
        .write(KalpaCmd::RemoveRes { res: HandleId(9) })
        .expect("remove_res");
    writer
        .write(KalpaCmd::SetState {
            state: HandleId(5),
            next_variant: 3,
            force: true,
        })
        .expect("set_state");
    writer
        .write(KalpaCmd::Trigger {
            target: EntityTarget::Existing(EntityBits(0xDEAD_BEEF_0000_0001)),
            event: HandleId(6),
            bytes: &c2,
        })
        .expect("trigger");
    writer
        .write(KalpaCmd::SendMsg {
            msg: HandleId(7),
            bytes: &c3,
        })
        .expect("send_msg");
    writer
        .write(KalpaCmd::Observe {
            target: EntityTarget::Temp(1),
            observer_idx: 2,
        })
        .expect("observe");
    writer
        .write(KalpaCmd::AddRelation {
            source: EntityTarget::Temp(1),
            target: EntityTarget::Existing(EntityBits(77)),
            rel: HandleId(8),
        })
        .expect("add_relation");
    writer
        .write(KalpaCmd::RemoveRelation {
            source: EntityTarget::Temp(1),
            target: EntityTarget::Existing(EntityBits(77)),
            rel: HandleId(8),
        })
        .expect("remove_relation");
    writer
        .write(KalpaCmd::DebugGizmo {
            kind: GIZMO_KIND_LINE,
            radius: 0.0,
            p0: [0.0, 1.0, 2.0],
            p1: [3.0, 4.0, 5.0],
            color: [1.0, 0.5, 0.25, 1.0],
        })
        .expect("debug_gizmo line");
    writer
        .write(KalpaCmd::DebugGizmo {
            kind: GIZMO_KIND_AABB,
            radius: 2.0,
            p0: [1.0; 3],
            p1: [2.0; 3],
            color: [0.2; 4],
        })
        .expect("debug_gizmo aabb");
    writer
        .write(KalpaCmd::Despawn {
            target: EntityTarget::Temp(1),
        })
        .expect("despawn");

    let written = writer.written();
    assert_eq!(written.len() % 16, 0);

    // Walk every 16-byte-framed record header manually to prove exact framing.
    let mut off = 0usize;
    let mut record_count = 0usize;
    while off < written.len() {
        assert_eq!(off % 16, 0);
        let opcode = CmdOpcode::from_u8(written[off]).expect("valid opcode");
        let payload_len = read_u32_ne(written, off + 4) as usize;
        let aligned_payload = (payload_len + 15) & !15;
        let rec_end = off + 16 + aligned_payload;
        assert!(rec_end <= written.len());
        if matches!(opcode, CmdOpcode::Spawn | CmdOpcode::Insert) {
            let comp_count = match opcode {
                CmdOpcode::Spawn => read_u32_ne(written, off + 28) as usize,
                CmdOpcode::Insert => read_u32_ne(written, off + 24) as usize,
                _ => 0,
            };
            let mut coff = off + 32;
            for _ in 0..comp_count {
                assert_eq!(coff % 16, 0);
                let byte_len = read_u32_ne(written, coff + 4) as usize;
                let data_start = coff + 16;
                assert_eq!(data_start % 16, 0);
                coff = data_start + ((byte_len + 15) & !15);
            }
            assert_eq!(coff, rec_end);
        }
        off = rec_end;
        record_count += 1;
    }
    assert_eq!(record_count, 15);
}

#[test]
fn miri_cmd_buf_provenance_and_transactional_errors() {
    let mut backing = AlignedSlab::<96>::zeroed();
    let mut cmd_buf = CmdBuf {
        ptr: backing.0.as_mut_ptr(),
        cursor: 0,
        cap: backing.0.len(),
    };

    {
        // SAFETY: `backing.0` is 16B-aligned, exclusively borrowed here, and 96 bytes long.
        let mut writer = unsafe { CmdWriter::from_cmd_buf(&mut cmd_buf) }.expect("valid cmd_buf");
        writer
            .write(KalpaCmd::RemoveRes { res: HandleId(1) })
            .expect("first 32B record");
        assert_eq!(writer.cursor(), 32);
        assert_eq!(writer.remaining(), 64);

        // Attempt a 64B DebugGizmo -> fits exact remaining 64B (16B hdr + 48B payload).
        writer
            .write(KalpaCmd::DebugGizmo {
                kind: GIZMO_KIND_SPHERE,
                radius: 1.0,
                p0: [0.0; 3],
                p1: [0.0; 3],
                color: [1.0; 4],
            })
            .expect("exact fit");
        assert_eq!(writer.cursor(), 96);

        // Next write must fail transactionally without mutating cursor or bytes.
        let mut snapshot = [0u8; 96];
        snapshot.copy_from_slice(writer.written());
        let err = writer.write(KalpaCmd::RemoveRes { res: HandleId(2) });
        assert_eq!(err, Err(KalpaResult::ERR_OUT_OF_MEMORY));
        assert_eq!(writer.cursor(), 96);
        assert_eq!(writer.written(), &snapshot[..]);
        drop(writer);
        assert_eq!(backing.0, snapshot);
    }
    assert_eq!(cmd_buf.cursor, 96);

    // Reject unaligned CmdBuf ptr, unaligned cursor, and cursor > cap.
    let mut misaligned = [0u8; 48];
    let mis_off = usize::from((misaligned.as_ptr() as usize).is_multiple_of(16));
    let mut bad_ptr = CmdBuf {
        ptr: misaligned[mis_off..].as_mut_ptr(),
        cursor: 0,
        cap: 32,
    };
    // SAFETY: `from_cmd_buf` rejects non-16B-aligned `ptr` before creating a slice.
    let bad_ptr_res = unsafe { CmdWriter::from_cmd_buf(&mut bad_ptr) };
    assert_eq!(bad_ptr_res.err(), Some(KalpaResult::ERR_NULL_PTR));

    let mut bad_cursor = CmdBuf {
        ptr: backing.0.as_mut_ptr(),
        cursor: 8,
        cap: 96,
    };
    // SAFETY: `from_cmd_buf` rejects misaligned cursor before creating a slice.
    let bad_cursor_res = unsafe { CmdWriter::from_cmd_buf(&mut bad_cursor) };
    assert_eq!(bad_cursor_res.err(), Some(KalpaResult::ERR_INVALID_ARG));

    let mut oob_cursor = CmdBuf {
        ptr: backing.0.as_mut_ptr(),
        cursor: 112,
        cap: 96,
    };
    // SAFETY: `from_cmd_buf` rejects `cursor > cap` before creating a slice.
    let oob_cursor_res = unsafe { CmdWriter::from_cmd_buf(&mut oob_cursor) };
    assert_eq!(oob_cursor_res.err(), Some(KalpaResult::ERR_INVALID_ARG));
}

#[test]
fn miri_inline_str_and_entity_bits() {
    assert_eq!(size_of::<InlineStr<4>>(), 8);
    assert_eq!(align_of::<InlineStr<4>>(), 4);
    assert_eq!(size_of::<InlineStr<32>>(), 36);
    assert_eq!(size_of::<InlineStr<64>>(), 68);
    assert_eq!(size_of::<InlineStr<128>>(), 132);

    // Truncate across 2-, 3-, and 4-byte UTF-8 boundaries.
    let s2 = InlineStr::<4>::from_str_trunc("ééé");
    assert_eq!(s2.as_str(), "éé");
    assert_eq!(s2.len, 4);

    let s3 = InlineStr::<4>::from_str_trunc("कख");
    assert_eq!(s3.as_str(), "क");
    assert_eq!(s3.len, 3);

    let s4 = InlineStr::<4>::from_str_trunc("a🦀b");
    assert_eq!(s4.as_str(), "a");
    assert_eq!(s4.len, 1);

    // Untrusted guest bytes with invalid interior UTF-8 and bogus len.
    let mut dirty = InlineStr::<16>::from_str_trunc("kalpa");
    dirty.bytes[5] = 0x80;
    dirty.bytes[6] = b'z';
    dirty.len = u32::MAX;
    assert_eq!(dirty.as_str(), "kalpa");

    // EntityBits and EntityTarget encoding.
    assert_eq!(size_of::<EntityBits>(), 8);
    assert_eq!(align_of::<EntityBits>(), 8);
    assert_eq!(EntityBits::INVALID, EntityBits(0));
    assert_eq!(EntityTarget::Root.encode(), (ENTITY_REF_ROOT, 0));
    assert_eq!(
        EntityTarget::Existing(EntityBits(0x1234_5678_9ABC_DEF0)).encode(),
        (ENTITY_REF_EXISTING, 0x1234_5678_9ABC_DEF0)
    );
    assert_eq!(EntityTarget::Temp(7).encode(), (ENTITY_REF_TEMP, 7));
}

#[test]
fn miri_field_desc_component_desc_and_abi_layouts() {
    // Verify wire sizes, alignments, and field offsets dynamically under Miri.
    assert_eq!(size_of::<StrView>(), 16);
    assert_eq!(align_of::<StrView>(), 8);
    assert_eq!(offset_of!(StrView, ptr), 0);
    assert_eq!(offset_of!(StrView, len), 8);

    assert_eq!(size_of::<FieldDesc>(), 40);
    assert_eq!(align_of::<FieldDesc>(), 8);
    assert_eq!(offset_of!(FieldDesc, name), 0);
    assert_eq!(offset_of!(FieldDesc, type_hash), 16);
    assert_eq!(offset_of!(FieldDesc, type_tag), 24);
    assert_eq!(offset_of!(FieldDesc, offset), 28);
    assert_eq!(offset_of!(FieldDesc, size), 32);
    assert_eq!(offset_of!(FieldDesc, align), 36);

    assert_eq!(size_of::<ComponentDesc>(), 64);
    assert_eq!(align_of::<ComponentDesc>(), 8);
    assert_eq!(offset_of!(ComponentDesc, name), 0);
    assert_eq!(offset_of!(ComponentDesc, schema_hash), 16);
    assert_eq!(offset_of!(ComponentDesc, fields), 24);
    assert_eq!(offset_of!(ComponentDesc, default_bytes), 32);
    assert_eq!(offset_of!(ComponentDesc, required_comps), 40);
    assert_eq!(offset_of!(ComponentDesc, size), 48);
    assert_eq!(offset_of!(ComponentDesc, align), 52);
    assert_eq!(offset_of!(ComponentDesc, flags), 56);
    assert_eq!(offset_of!(ComponentDesc, field_count), 60);
    assert_eq!(offset_of!(ComponentDesc, required_count), 62);

    assert_eq!(size_of::<StateDesc>(), 48);
    assert_eq!(size_of::<QueryTermDesc>(), 8);
    assert_eq!(size_of::<QueryDesc>(), 16);
    assert_eq!(size_of::<ResourceAccessDesc>(), 8);
    assert_eq!(size_of::<SystemDesc>(), 128);
    assert_eq!(size_of::<ObserverDesc>(), 64);
    assert_eq!(size_of::<ExportedFnDesc>(), 32);
    assert_eq!(size_of::<ModuleDesc>(), 88);
    assert_eq!(size_of::<KalpaHostApi>(), 112);
    assert_eq!(KALPA_HOST_API_SLOT_COUNT, 13);
    assert_eq!(size_of::<TransformLayout>(), 24);
    assert_eq!(size_of::<ColView>(), 32);
    assert_eq!(size_of::<CmdBuf>(), 24);
    assert_eq!(size_of::<ChunkView>(), 64);
    assert_eq!(size_of::<CmdHeader>(), 16);
    assert_eq!(size_of::<CmdCompHeader>(), 16);
    assert_eq!(CHUNK_STOP, 1u64 << 63);

    // Construct a ComponentDesc with FieldDesc slice, default_bytes, and local required_comps.
    let fields = [
        FieldDesc {
            name: StrView::from_static("speed"),
            type_hash: 0x1111,
            type_tag: kalpa_abi::FIELD_TYPE_F32,
            offset: 0,
            size: 4,
            align: 4,
        },
        FieldDesc {
            name: StrView::from_static("label"),
            type_hash: 0x2222,
            type_tag: kalpa_abi::FIELD_TYPE_INLINE_STR,
            offset: 4,
            size: 36,
            align: 4,
        },
    ];
    let defaults = [0u8; 40];
    let reqs = [HandleId(LOCAL_COMP_HANDLE_BIT)];
    let desc = ComponentDesc {
        name: StrView::from_static("Motion"),
        schema_hash: 0xAAAA_BBBB,
        fields: fields.as_ptr(),
        default_bytes: defaults.as_ptr(),
        required_comps: reqs.as_ptr(),
        size: 40,
        align: 4,
        flags: kalpa_abi::COMP_FLAG_DENSE,
        field_count: fields.len() as u16,
        required_count: reqs.len() as u16,
    };

    // SAFETY: `desc.fields`, `desc.default_bytes`, and `desc.required_comps` point to live arrays.
    unsafe {
        let f_slice = core::slice::from_raw_parts(desc.fields, desc.field_count as usize);
        assert_eq!(f_slice.len(), 2);
        assert_eq!(f_slice[0].offset, 0);
        assert_eq!(f_slice[1].offset, 4);
        let r_slice =
            core::slice::from_raw_parts(desc.required_comps, desc.required_count as usize);
        assert_eq!(r_slice[0].0 & LOCAL_COMP_HANDLE_BIT, LOCAL_COMP_HANDLE_BIT);
        let d_slice = core::slice::from_raw_parts(desc.default_bytes, desc.size as usize);
        assert_eq!(d_slice.len(), 40);
    }

    // Exercise StrView::EMPTY and ModuleDesc layout check.
    let empty_view = StrView::default();
    assert_eq!(empty_view.len, 0);
    assert!(!empty_view.ptr.is_null());

    let mod_desc = ModuleDesc {
        struct_size: size_of::<ModuleDesc>() as u32,
        abi_version: ABI_VERSION,
        name: StrView::from_static("formal_mod"),
        components: &desc,
        component_count: 1,
        state_count: 0,
        states: core::ptr::null(),
        systems: core::ptr::null(),
        system_count: 0,
        observer_count: 0,
        observers: core::ptr::null(),
        exports: core::ptr::null(),
        export_count: 0,
        _pad: 0,
    };
    assert_eq!(mod_desc.struct_size, 88);
    assert_eq!(read_u64_ne(&defaults, 0), 0);
    let _unused: Option<unsafe extern "C" fn(*const ChunkView, *mut c_void) -> u64> = None;
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn kani_cmd_writer_bounds_and_16b_alignment() {
        let mut slab = AlignedSlab::<128>::zeroed();
        let cap: usize = kani::any();
        kani::assume(cap <= 128);

        let mut writer = CmdWriter::new(&mut slab.0[..cap]).unwrap();
        let payload_len: usize = kani::any();
        kani::assume(payload_len <= 64);
        let raw_payload: [u8; 64] = kani::any();
        let data = &raw_payload[..payload_len];

        let before_cursor = writer.cursor();
        let res = writer.write(KalpaCmd::SendMsg {
            msg: HandleId(kani::any()),
            bytes: data,
        });

        let expected_total = 16 + ((16 + payload_len + 15) & !15);
        if expected_total <= cap {
            assert!(res.is_ok());
            assert_eq!(writer.cursor(), before_cursor + expected_total);
            assert_eq!(writer.cursor() % 16, 0);
            assert!(writer.cursor() <= cap);
        } else {
            assert_eq!(res, Err(KalpaResult::ERR_OUT_OF_MEMORY));
            assert_eq!(writer.cursor(), before_cursor);
        }
    }

    #[kani::proof]
    fn kani_spawn_batch_length_validation() {
        let mut slab = AlignedSlab::<128>::zeroed();
        let mut writer = CmdWriter::new(&mut slab.0).unwrap();

        let count: u32 = kani::any();
        let stride: u32 = kani::any();
        let bytes_len: usize = kani::any();
        kani::assume(bytes_len <= 32);
        let buf: [u8; 32] = kani::any();

        let cols = [CmdBatchComp {
            comp: HandleId(1),
            stride,
            align: 4,
            bytes: &buf[..bytes_len],
        }];
        let res = writer.write(KalpaCmd::SpawnBatch {
            count,
            comps: &cols,
        });

        let expected = (count as usize).checked_mul(stride as usize);
        if expected != Some(bytes_len) {
            assert_eq!(res, Err(KalpaResult::ERR_INVALID_ARG));
            assert_eq!(writer.cursor(), 0);
        } else {
            assert_eq!(writer.cursor() % 16, 0);
            assert!(writer.cursor() <= 128);
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_inline_str_never_panics() {
        let len: u32 = kani::any();
        let bytes: [u8; 4] = kani::any();
        let s = InlineStr::<4> { len, bytes };
        let out = s.as_str();
        assert!(out.len() <= 4);
    }
}
