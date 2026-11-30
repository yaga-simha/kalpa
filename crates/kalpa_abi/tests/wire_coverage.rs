//! Comprehensive wire-contract, boundary, UTF-8, and C99 header parity coverage for `kalpa_abi`.

use core::ffi::c_void;
use core::mem::{align_of, offset_of, size_of};
use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

use kalpa_abi::{
    ABI_VERSION, CHUNK_STOP, COL_FLAG_OPTIONAL, COL_FLAG_READ, COL_FLAG_SPARSE, COL_FLAG_UNTRACKED,
    COL_FLAG_WRITE, COMP_FLAG_DENSE, COMP_FLAG_ENTITY_EVENT, COMP_FLAG_GLOBAL_EVENT,
    COMP_FLAG_MESSAGE, COMP_FLAG_OPAQUE_RES, COMP_FLAG_RELATION, COMP_FLAG_RESOURCE,
    COMP_FLAG_SPARSE, COMP_FLAG_STATE, ChunkCallbackFn, ChunkView, CmdBatchComp, CmdBuf, CmdComp,
    CmdCompHeader, CmdHeader, CmdObservePayload, CmdOpcode, CmdWriter, ColView, ComponentDesc, ENTITY_REF_EXISTING,
    ENTITY_REF_ROOT, ENTITY_REF_TEMP, EntityBits, EntityTarget, ExportedEntryFn, ExportedFnDesc,
    FIELD_TYPE_ARRAY, FIELD_TYPE_BOOL, FIELD_TYPE_ENTITY, FIELD_TYPE_ENUM, FIELD_TYPE_F32,
    FIELD_TYPE_F64, FIELD_TYPE_I8, FIELD_TYPE_I16, FIELD_TYPE_I32, FIELD_TYPE_I64,
    FIELD_TYPE_INLINE_STR, FIELD_TYPE_MAT4, FIELD_TYPE_OPTION, FIELD_TYPE_QUAT, FIELD_TYPE_STRUCT,
    FIELD_TYPE_U8, FIELD_TYPE_U16, FIELD_TYPE_U32, FIELD_TYPE_U64, FIELD_TYPE_VEC2,
    FIELD_TYPE_VEC3, FIELD_TYPE_VEC4, FOR_EACH_PAR, FOR_EACH_SEQ, FieldDesc, GIZMO_KIND_AABB,
    GIZMO_KIND_LINE, GIZMO_KIND_SPHERE, HandleId, HostCtx, InlineStr, KALPA_HOST_API_SLOT_COUNT,
    KalpaCmd, KalpaHostApi, KalpaResult, LOCAL_COMP_HANDLE_BIT, LOG_LEVEL_DEBUG, LOG_LEVEL_ERROR,
    LOG_LEVEL_FAULT, LOG_LEVEL_INFO, LOG_LEVEL_TRACE, LOG_LEVEL_WARN, LoadCtx, ModCtx, ModuleDesc,
    OBS_CTX_STOP_PROPAGATE, OBS_FLAG_ON_ADD, OBS_FLAG_ON_REMOVE, OBS_FLAG_TEMPLATE, ObserverDesc, ObserverEntryFn,
    QUERY_KIND_ECS, QUERY_KIND_MESSAGE, QUERY_KIND_RELATION_TARGET, QueryDesc, QueryTermDesc,
    RESOLVE_KIND_COMP, RESOLVE_KIND_EVENT, RESOLVE_KIND_FN, RESOLVE_KIND_MSG, RESOLVE_KIND_REL,
    RESOLVE_KIND_RES, RESOLVE_KIND_STATE, RelationTargetQueryEnv, ResourceAccessDesc,
    SYS_FLAG_ONCE_POST, SYS_FLAG_ONCE_PRE, SYS_FLAG_PARALLEL, StateDesc, StrView, SysCtx,
    SysCtxHeader, SystemDesc, SystemEntryFn, TERM_FILTER_ADDED, TERM_FILTER_CHANGED, TERM_FILTER_WITH,
    TERM_FILTER_WITHOUT, TaskFn, TransformLayout,
};

#[repr(C, align(16))]
struct AlignedSlab<const N: usize>([u8; N]);

impl<const N: usize> AlignedSlab<N> {
    const fn filled(byte: u8) -> Self {
        Self([byte; N])
    }
}

fn read_u16_ne(buf: &[u8], off: usize) -> u16 {
    u16::from_ne_bytes(buf[off..off + 2].try_into().expect("2-byte slice"))
}

fn read_u32_ne(buf: &[u8], off: usize) -> u32 {
    u32::from_ne_bytes(buf[off..off + 4].try_into().expect("4-byte slice"))
}

fn read_u64_ne(buf: &[u8], off: usize) -> u64 {
    u64::from_ne_bytes(buf[off..off + 8].try_into().expect("8-byte slice"))
}

fn read_f32_ne(buf: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32_ne(buf, off))
}

fn align_up_16(n: usize) -> usize {
    (n + 15) & !15
}

fn hash_of<T: Hash>(val: &T) -> u64 {
    let mut h = DefaultHasher::new();
    val.hash(&mut h);
    h.finish()
}

// ============================================================================
// 1. Exhaustive CmdOpcode::from_u8 / TryFrom<u8> Sweep (0..=255)
// ============================================================================

#[test]
fn cmd_opcode_from_u8_exhaustive_0_to_255() {
    let expected = [
        (1u8, CmdOpcode::Spawn),
        (2, CmdOpcode::SpawnBatch),
        (3, CmdOpcode::Despawn),
        (4, CmdOpcode::Insert),
        (5, CmdOpcode::Remove),
        (6, CmdOpcode::InsertRes),
        (7, CmdOpcode::RemoveRes),
        (8, CmdOpcode::SetState),
        (9, CmdOpcode::Trigger),
        (10, CmdOpcode::SendMsg),
        (11, CmdOpcode::Observe),
        (12, CmdOpcode::AddRelation),
        (13, CmdOpcode::RemoveRelation),
        (14, CmdOpcode::DebugGizmo),
    ];

    for raw in 0u8..=255 {
        if let Some(&(_, variant)) = expected.iter().find(|&&(code, _)| code == raw) {
            assert_eq!(CmdOpcode::from_u8(raw), Some(variant), "raw={raw}");
            assert_eq!(CmdOpcode::try_from(raw), Ok(variant), "raw={raw}");
            assert_eq!(u8::from(variant), raw, "raw={raw}");
            assert_eq!(variant as u8, raw, "raw={raw}");
        } else {
            assert_eq!(CmdOpcode::from_u8(raw), None, "raw={raw}");
            assert_eq!(
                CmdOpcode::try_from(raw),
                Err(KalpaResult::ERR_INVALID_ARG),
                "raw={raw}"
            );
        }
    }
}

// ============================================================================
// 2. CmdWriter 16B Framing, Boundary Exhaustion & Transactional Rollback
// ============================================================================

fn assert_transactional_boundary(cmd: KalpaCmd<'_>) {
    let (payload_len, total_bytes) = cmd.encoded_len().expect("valid command");
    assert_eq!(total_bytes % 16, 0);
    assert_eq!(total_bytes, 16 + align_up_16(payload_len));

    // Exact capacity fit succeeds and leaves cursor == total_bytes, remaining == 0.
    let mut exact = AlignedSlab::<512>::filled(0xA5);
    assert!(total_bytes <= exact.0.len());
    {
        let mut w = CmdWriter::new(&mut exact.0[..total_bytes]).expect("16B aligned");
        w.write(cmd).expect("exact capacity must fit");
        assert_eq!(w.cursor(), total_bytes);
        assert_eq!(w.remaining(), 0);
        assert_eq!(w.written().len(), total_bytes);
        assert_eq!(w.written()[0], w.written()[0]); // non-empty
    }

    // 1 byte short of total_bytes fails transactionally with zero mutation.
    if total_bytes > 0 {
        let short_cap = total_bytes - 1;
        let mut short_buf = AlignedSlab::<512>::filled(0x5A);
        let snapshot = short_buf.0;
        {
            let mut w = CmdWriter::new(&mut short_buf.0[..short_cap]).expect("16B aligned");
            assert_eq!(w.write(cmd), Err(KalpaResult::ERR_OUT_OF_MEMORY));
            assert_eq!(w.cursor(), 0);
            assert_eq!(w.remaining(), short_cap);
        }
        assert_eq!(short_buf.0, snapshot);
    }

    // Mid-stream exhaustion after a 32-byte prefix leaves prefix and trailing sentinel intact.
    let prefix = KalpaCmd::RemoveRes { res: HandleId(77) };
    let mut mid_buf = AlignedSlab::<512>::filled(0x3C);
    let mid_cap = 32 + total_bytes - 16;
    {
        let mut w = CmdWriter::new(&mut mid_buf.0[..mid_cap]).expect("16B aligned");
        w.write(prefix).expect("prefix fits");
        assert_eq!(w.cursor(), 32);
    }
    let snapshot_after_prefix = mid_buf.0;
    let mut cmd_buf = CmdBuf {
        ptr: mid_buf.0.as_mut_ptr(),
        cursor: 32,
        cap: mid_cap,
    };
    {
        // SAFETY: `mid_buf.0` is 16B-aligned, exclusively borrowed, and `mid_cap` bytes long.
        let mut w = unsafe { CmdWriter::from_cmd_buf(&mut cmd_buf) }.expect("valid cmd_buf");
        assert_eq!(w.write(cmd), Err(KalpaResult::ERR_OUT_OF_MEMORY));
        assert_eq!(w.cursor(), 32);
    }
    assert_eq!(cmd_buf.cursor, 32);
    assert_eq!(mid_buf.0, snapshot_after_prefix);
}

#[test]
fn cmd_writer_transactional_boundary_all_variants() {
    let comp_a = [1u8, 2, 3, 4, 5];
    let comp_b = [9u8; 17];
    let comps_1 = [CmdComp {
        comp: HandleId(1),
        align: 4,
        bytes: &comp_a,
    }];
    let comps_2 = [
        comps_1[0],
        CmdComp {
            comp: HandleId(2),
            align: 16,
            bytes: &comp_b,
        },
    ];
    let batch_bytes = [7u8; 15];
    let batch_comps = [CmdBatchComp {
        comp: HandleId(3),
        stride: 5,
        align: 1,
        bytes: &batch_bytes,
    }];

    let all_variants = [
        KalpaCmd::Spawn {
            parent: EntityTarget::Root,
            temp_slot: 0,
            comps: &[],
        },
        KalpaCmd::Spawn {
            parent: EntityTarget::Existing(EntityBits(42)),
            temp_slot: 1,
            comps: &comps_2,
        },
        KalpaCmd::SpawnBatch {
            count: 3,
            comps: &batch_comps,
        },
        KalpaCmd::Despawn {
            target: EntityTarget::Existing(EntityBits(100)),
        },
        KalpaCmd::Insert {
            target: EntityTarget::Temp(1),
            comps: &comps_1,
        },
        KalpaCmd::Remove {
            target: EntityTarget::Temp(1),
            comp: HandleId(4),
        },
        KalpaCmd::InsertRes { comp: comps_1[0] },
        KalpaCmd::RemoveRes { res: HandleId(5) },
        KalpaCmd::SetState {
            state: HandleId(6),
            next_variant: 2,
            force: true,
        },
        KalpaCmd::Trigger {
            target: EntityTarget::Root,
            event: HandleId(7),
            bytes: &comp_a,
        },
        KalpaCmd::SendMsg {
            msg: HandleId(8),
            bytes: &comp_b,
        },
        KalpaCmd::Observe {
            target: EntityTarget::Temp(1),
            observer_idx: 3,
        },
        KalpaCmd::AddRelation {
            source: EntityTarget::Temp(1),
            target: EntityTarget::Existing(EntityBits(9)),
            rel: HandleId(10),
        },
        KalpaCmd::RemoveRelation {
            source: EntityTarget::Existing(EntityBits(9)),
            target: EntityTarget::Temp(1),
            rel: HandleId(10),
        },
        KalpaCmd::DebugGizmo {
            kind: GIZMO_KIND_AABB,
            radius: 1.0,
            p0: [0.0; 3],
            p1: [1.0; 3],
            color: [1.0; 4],
        },
    ];

    for cmd in all_variants {
        assert_transactional_boundary(cmd);
    }
}

#[test]
fn cmd_writer_spawn_0_1_n_comps_and_targets() {
    let mut slab = AlignedSlab::<512>::filled(0xFF);
    let mut w = CmdWriter::new(&mut slab.0).expect("16B aligned");

    // Spawn with 0 comps, Root parent, temp_slot = 0.
    w.write(KalpaCmd::Spawn {
        parent: EntityTarget::Root,
        temp_slot: 0,
        comps: &[],
    })
    .expect("spawn 0 comps");
    assert_eq!(w.cursor(), 32);

    // Spawn with 1 comp (0-byte ZST tag), Existing parent, temp_slot = 1.
    let zst = [CmdComp {
        comp: HandleId(10),
        align: 1,
        bytes: &[],
    }];
    w.write(KalpaCmd::Spawn {
        parent: EntityTarget::Existing(EntityBits(0xCAFE_BABE)),
        temp_slot: 1,
        comps: &zst,
    })
    .expect("spawn 1 zst comp");
    // 32 + Header(16) + Prefix(16) + CompHdr(16) + align16(0) = 80
    assert_eq!(w.cursor(), 80);

    // Spawn with 3 comps (3B, 16B, 17B), Temp parent, temp_slot = 2.
    let c1 = [0x11u8, 0x22, 0x33];
    let c2 = [0x44u8; 16];
    let c3 = [0x55u8; 17];
    let comps = [
        CmdComp {
            comp: HandleId(11),
            align: 1,
            bytes: &c1,
        },
        CmdComp {
            comp: HandleId(12),
            align: 16,
            bytes: &c2,
        },
        CmdComp {
            comp: HandleId(13),
            align: 8,
            bytes: &c3,
        },
    ];
    w.write(KalpaCmd::Spawn {
        parent: EntityTarget::Temp(1),
        temp_slot: 2,
        comps: &comps,
    })
    .expect("spawn 3 comps");
    // payload = 16 + (16+16) + (16+16) + (16+32) = 128; total = 16 + 128 = 144 -> cursor 224
    assert_eq!(w.cursor(), 224);

    let b = w.written();
    // Record 0: Spawn 0 comps
    assert_eq!(b[0], CmdOpcode::Spawn as u8);
    assert_eq!(b[1], ENTITY_REF_ROOT);
    assert_eq!(read_u16_ne(b, 2), 0);
    assert_eq!(read_u32_ne(b, 4), 16);
    assert_eq!(read_u64_ne(b, 8), 0);
    assert_eq!(read_u64_ne(b, 16), 0);
    assert_eq!(read_u32_ne(b, 24), 0);
    assert_eq!(read_u32_ne(b, 28), 0);

    // Record 1: Spawn 1 ZST comp
    assert_eq!(b[32], CmdOpcode::Spawn as u8);
    assert_eq!(b[33], ENTITY_REF_EXISTING);
    assert_eq!(read_u32_ne(b, 36), 32);
    assert_eq!(read_u64_ne(b, 48), 0xCAFE_BABE);
    assert_eq!(read_u32_ne(b, 56), 1);
    assert_eq!(read_u32_ne(b, 60), 1);
    assert_eq!(read_u32_ne(b, 64), 10);
    assert_eq!(read_u32_ne(b, 68), 0);
    assert_eq!(read_u32_ne(b, 72), 1);
    assert_eq!(read_u32_ne(b, 76), 0);

    // Record 2: Spawn 3 comps
    assert_eq!(b[80], CmdOpcode::Spawn as u8);
    assert_eq!(b[81], ENTITY_REF_TEMP);
    assert_eq!(read_u32_ne(b, 84), 128);
    assert_eq!(read_u64_ne(b, 96), 1);
    assert_eq!(read_u32_ne(b, 104), 2);
    assert_eq!(read_u32_ne(b, 108), 3);
    // Comp 0 at 112: data at 128..131, zero-padded 131..144
    assert_eq!(read_u32_ne(b, 112), 11);
    assert_eq!(read_u32_ne(b, 116), 3);
    assert_eq!(&b[128..131], &c1);
    assert_eq!(&b[131..144], &[0u8; 13]);
    // Comp 1 at 144: data at 160..176
    assert_eq!(read_u32_ne(b, 144), 12);
    assert_eq!(read_u32_ne(b, 148), 16);
    assert_eq!(&b[160..176], &c2);
    // Comp 2 at 176: data at 192..209, zero-padded 209..224
    assert_eq!(read_u32_ne(b, 176), 13);
    assert_eq!(read_u32_ne(b, 180), 17);
    assert_eq!(&b[192..209], &c3);
    assert_eq!(&b[209..224], &[0u8; 15]);
}

#[test]
fn cmd_writer_spawn_batch_edge_cases() {
    let mut slab = AlignedSlab::<256>::filled(0xEE);
    let mut w = CmdWriter::new(&mut slab.0).expect("16B aligned");

    // 1. Zero-count batch with non-zero stride and empty bytes -> valid.
    let zero_count = [CmdBatchComp {
        comp: HandleId(1),
        stride: 12,
        align: 4,
        bytes: &[],
    }];
    w.write(KalpaCmd::SpawnBatch {
        count: 0,
        comps: &zero_count,
    })
    .expect("zero count valid");
    assert_eq!(w.cursor(), 48);

    // 2. Zero-stride (ZST) batch with non-zero count and empty bytes -> valid.
    let zero_stride = [CmdBatchComp {
        comp: HandleId(2),
        stride: 0,
        align: 1,
        bytes: &[],
    }];
    w.write(KalpaCmd::SpawnBatch {
        count: 500,
        comps: &zero_stride,
    })
    .expect("zero stride valid");
    assert_eq!(w.cursor(), 96);

    // 3. Overflow count * stride -> ERR_INVALID_ARG, transactional.
    drop(w);
    let snap = slab.0;
    let mut cmd_buf = CmdBuf {
        ptr: slab.0.as_mut_ptr(),
        cursor: 96,
        cap: slab.0.len(),
    };
    {
        // SAFETY: `slab.0` is 16B-aligned, exclusively borrowed, and 256 bytes long.
        let mut w = unsafe { CmdWriter::from_cmd_buf(&mut cmd_buf) }.expect("valid cmd_buf");
        let overflow = [CmdBatchComp {
            comp: HandleId(3),
            stride: u32::MAX,
            align: 4,
            bytes: &[],
        }];
        assert_eq!(
            w.write(KalpaCmd::SpawnBatch {
                count: u32::MAX,
                comps: &overflow,
            }),
            Err(KalpaResult::ERR_INVALID_ARG)
        );
        assert_eq!(w.cursor(), 96);
    }
    assert_eq!(slab.0, snap);

    // 4. Length mismatch (short and long) -> ERR_INVALID_ARG, transactional.
    {
        // SAFETY: `slab.0` is 16B-aligned, exclusively borrowed, and 256 bytes long.
        let mut w = unsafe { CmdWriter::from_cmd_buf(&mut cmd_buf) }.expect("valid cmd_buf");
        let short = [0u8; 7];
        let mismatch_short = [CmdBatchComp {
            comp: HandleId(4),
            stride: 4,
            align: 4,
            bytes: &short,
        }];
        assert_eq!(
            w.write(KalpaCmd::SpawnBatch {
                count: 2,
                comps: &mismatch_short,
            }),
            Err(KalpaResult::ERR_INVALID_ARG)
        );
        assert_eq!(w.cursor(), 96);

        let long = [0u8; 9];
        let mismatch_long = [CmdBatchComp {
            comp: HandleId(4),
            stride: 4,
            align: 4,
            bytes: &long,
        }];
        assert_eq!(
            w.write(KalpaCmd::SpawnBatch {
                count: 2,
                comps: &mismatch_long,
            }),
            Err(KalpaResult::ERR_INVALID_ARG)
        );
        assert_eq!(w.cursor(), 96);
    }
    assert_eq!(slab.0, snap);
}

#[test]
fn cmd_writer_every_remaining_variant_and_subcase() {
    let mut slab = AlignedSlab::<1024>::filled(0xDD);
    let mut w = CmdWriter::new(&mut slab.0).expect("16B aligned");

    // Insert (0 comps + 1 comp)
    w.write(KalpaCmd::Insert {
        target: EntityTarget::Existing(EntityBits(11)),
        comps: &[],
    })
    .expect("insert 0");
    let c_data = [1u8, 2, 3];
    let comps = [CmdComp {
        comp: HandleId(20),
        align: 2,
        bytes: &c_data,
    }];
    w.write(KalpaCmd::Insert {
        target: EntityTarget::Temp(4),
        comps: &comps,
    })
    .expect("insert 1");

    // Remove & Despawn
    w.write(KalpaCmd::Remove {
        target: EntityTarget::Existing(EntityBits(11)),
        comp: HandleId(20),
    })
    .expect("remove");
    w.write(KalpaCmd::Despawn {
        target: EntityTarget::Existing(EntityBits(11)),
    })
    .expect("despawn existing");
    w.write(KalpaCmd::Despawn {
        target: EntityTarget::Temp(4),
    })
    .expect("despawn temp");

    // InsertRes (empty + odd) & RemoveRes
    w.write(KalpaCmd::InsertRes {
        comp: CmdComp {
            comp: HandleId(30),
            align: 1,
            bytes: &[],
        },
    })
    .expect("insert_res empty");
    w.write(KalpaCmd::InsertRes {
        comp: CmdComp {
            comp: HandleId(31),
            align: 4,
            bytes: &[0xAA, 0xBB, 0xCC, 0xDD, 0xEE],
        },
    })
    .expect("insert_res odd");
    w.write(KalpaCmd::RemoveRes { res: HandleId(31) })
        .expect("remove_res");

    // SetState force=false & force=true
    let set_state_off = w.cursor();
    w.write(KalpaCmd::SetState {
        state: HandleId(40),
        next_variant: 1,
        force: false,
    })
    .expect("set_state false");
    w.write(KalpaCmd::SetState {
        state: HandleId(40),
        next_variant: 2,
        force: true,
    })
    .expect("set_state true");

    // Trigger: Root + empty, Existing + odd, Temp + odd
    let trigger_off = w.cursor();
    w.write(KalpaCmd::Trigger {
        target: EntityTarget::Root,
        event: HandleId(50),
        bytes: &[],
    })
    .expect("trigger root empty");
    w.write(KalpaCmd::Trigger {
        target: EntityTarget::Existing(EntityBits(51)),
        event: HandleId(52),
        bytes: &[1, 2, 3, 4, 5],
    })
    .expect("trigger existing odd");
    w.write(KalpaCmd::Trigger {
        target: EntityTarget::Temp(3),
        event: HandleId(53),
        bytes: &[9],
    })
    .expect("trigger temp odd");

    // SendMsg: empty + odd
    let msg_off = w.cursor();
    w.write(KalpaCmd::SendMsg {
        msg: HandleId(60),
        bytes: &[],
    })
    .expect("send_msg empty");
    w.write(KalpaCmd::SendMsg {
        msg: HandleId(61),
        bytes: &[10, 20, 30],
    })
    .expect("send_msg odd");

    // Observe
    let observe_off = w.cursor();
    w.write(KalpaCmd::Observe {
        target: EntityTarget::Existing(EntityBits(70)),
        observer_idx: 9,
    })
    .expect("observe");

    // AddRelation & RemoveRelation
    let rel_off = w.cursor();
    w.write(KalpaCmd::AddRelation {
        source: EntityTarget::Root,
        target: EntityTarget::Temp(2),
        rel: HandleId(80),
    })
    .expect("add_relation");
    w.write(KalpaCmd::RemoveRelation {
        source: EntityTarget::Temp(2),
        target: EntityTarget::Existing(EntityBits(81)),
        rel: HandleId(80),
    })
    .expect("remove_relation");

    // DebugGizmo: Line, Sphere, AABB
    let gizmo_off = w.cursor();
    w.write(KalpaCmd::DebugGizmo {
        kind: GIZMO_KIND_LINE,
        radius: 0.0,
        p0: [1.0, 2.0, 3.0],
        p1: [4.0, 5.0, 6.0],
        color: [0.1, 0.2, 0.3, 1.0],
    })
    .expect("gizmo line");
    w.write(KalpaCmd::DebugGizmo {
        kind: GIZMO_KIND_SPHERE,
        radius: 2.5,
        p0: [7.0, 8.0, 9.0],
        p1: [0.0; 3],
        color: [1.0, 0.0, 0.0, 0.5],
    })
    .expect("gizmo sphere");
    w.write(KalpaCmd::DebugGizmo {
        kind: GIZMO_KIND_AABB,
        radius: 0.0,
        p0: [-1.0; 3],
        p1: [1.0; 3],
        color: [0.0, 1.0, 0.0, 1.0],
    })
    .expect("gizmo aabb");

    let buf = w.written();
    assert_eq!(buf.len() % 16, 0);

    // Check SetState flags
    assert_eq!(buf[set_state_off], CmdOpcode::SetState as u8);
    assert_eq!(buf[set_state_off + 1], 0);
    assert_eq!(buf[set_state_off + 32], CmdOpcode::SetState as u8);
    assert_eq!(buf[set_state_off + 33], 1);

    // Check Trigger variants (empty=32B, existing odd=48B, temp odd=48B)
    assert_eq!(buf[trigger_off], CmdOpcode::Trigger as u8);
    assert_eq!(buf[trigger_off + 1], ENTITY_REF_ROOT);
    assert_eq!(read_u32_ne(buf, trigger_off + 4), 16);
    assert_eq!(buf[trigger_off + 32 + 1], ENTITY_REF_EXISTING);
    assert_eq!(read_u32_ne(buf, trigger_off + 32 + 4), 21);
    assert_eq!(&buf[trigger_off + 64..trigger_off + 69], &[1, 2, 3, 4, 5]);
    assert_eq!(&buf[trigger_off + 69..trigger_off + 80], &[0u8; 11]);
    assert_eq!(buf[trigger_off + 80 + 1], ENTITY_REF_TEMP);
    assert_eq!(read_u32_ne(buf, trigger_off + 80 + 4), 17);
    assert_eq!(buf[trigger_off + 112], 9);

    // Check SendMsg
    assert_eq!(buf[msg_off], CmdOpcode::SendMsg as u8);
    assert_eq!(read_u32_ne(buf, msg_off + 4), 16);
    assert_eq!(read_u32_ne(buf, msg_off + 32 + 4), 19);
    assert_eq!(&buf[msg_off + 64..msg_off + 67], &[10, 20, 30]);

    // Check Observe
    assert_eq!(buf[observe_off], CmdOpcode::Observe as u8);
    assert_eq!(read_u64_ne(buf, observe_off + 16), 70);
    assert_eq!(read_u32_ne(buf, observe_off + 24), 9);
    assert_eq!(buf[observe_off + 28], ENTITY_REF_EXISTING);

    // Check AddRelation & RemoveRelation
    assert_eq!(buf[rel_off], CmdOpcode::AddRelation as u8);
    assert_eq!(read_u32_ne(buf, rel_off + 4), 32);
    assert_eq!(buf[rel_off + 36], ENTITY_REF_ROOT);
    assert_eq!(buf[rel_off + 37], ENTITY_REF_TEMP);
    assert_eq!(buf[rel_off + 48], CmdOpcode::RemoveRelation as u8);
    assert_eq!(buf[rel_off + 48 + 36], ENTITY_REF_TEMP);
    assert_eq!(buf[rel_off + 48 + 37], ENTITY_REF_EXISTING);

    // Check DebugGizmo kinds & floats
    assert_eq!(buf[gizmo_off], CmdOpcode::DebugGizmo as u8);
    assert_eq!(buf[gizmo_off + 16], GIZMO_KIND_LINE);
    assert_eq!(read_f32_ne(buf, gizmo_off + 24), 1.0);
    assert_eq!(buf[gizmo_off + 64 + 16], GIZMO_KIND_SPHERE);
    assert_eq!(read_f32_ne(buf, gizmo_off + 64 + 20), 2.5);
    assert_eq!(buf[gizmo_off + 128 + 16], GIZMO_KIND_AABB);
    assert_eq!(read_f32_ne(buf, gizmo_off + 128 + 24), -1.0);
    assert_eq!(read_f32_ne(buf, gizmo_off + 128 + 36), 1.0);
}

#[test]
fn cmd_writer_from_cmd_buf_and_new_validation() {
    // Non-16B-aligned slice rejected.
    let mut raw = [0u8; 64];
    let shift = usize::from((raw.as_ptr() as usize).is_multiple_of(16));
    assert_eq!(
        CmdWriter::new(&mut raw[shift..]).err(),
        Some(KalpaResult::ERR_INVALID_ARG)
    );

    // `cap > isize::MAX` rejected.
    let mut huge_cap = CmdBuf {
        ptr: core::ptr::null_mut(),
        cursor: 0,
        cap: (isize::MAX as usize).saturating_add(1),
    };
    // SAFETY: `from_cmd_buf` rejects `cap > isize::MAX` before dereferencing `ptr`.
    let huge_res = unsafe { CmdWriter::from_cmd_buf(&mut huge_cap) };
    assert_eq!(huge_res.err(), Some(KalpaResult::ERR_INVALID_ARG));

    // Resume writing at non-zero 16B-aligned cursor and sync back to `CmdBuf`.
    let mut backing = AlignedSlab::<128>::filled(0);
    let mut cmd_buf = CmdBuf {
        ptr: backing.0.as_mut_ptr(),
        cursor: 32,
        cap: backing.0.len(),
    };
    {
        // SAFETY: `backing.0` is 16B-aligned, exclusively borrowed here, and 128 bytes long.
        let mut w =
            unsafe { CmdWriter::from_cmd_buf(&mut cmd_buf) }.expect("valid non-zero cursor");
        assert_eq!(w.cursor(), 32);
        assert_eq!(w.remaining(), 96);
        w.write(KalpaCmd::RemoveRes { res: HandleId(12) })
            .expect("fits");
        assert_eq!(w.cursor(), 64);
    }
    assert_eq!(cmd_buf.cursor, 64);
}

// ============================================================================
// 3. InlineStr<N> (4, 16, 32, 64, 128)
// ============================================================================

fn verify_inline_str_capacity<const N: usize>() {
    assert_eq!(size_of::<InlineStr<N>>(), 4 + N);
    assert_eq!(align_of::<InlineStr<N>>(), 4);

    // Default / empty
    let def: InlineStr<N> = InlineStr::default();
    let new_s: InlineStr<N> = InlineStr::new();
    assert_eq!(def, new_s);
    assert_eq!(def.len, 0);
    assert_eq!(def.as_str(), "");
    assert_eq!(hash_of(&def), hash_of(&new_s));
    assert!(format!("{def:?}").contains("InlineStr"));

    // 1-byte ASCII truncation & exact fit
    let long_ascii = "abcdefghijklmnopqrstuvwxyz0123456789".repeat(5);
    let trunc = InlineStr::<N>::from_str_trunc(&long_ascii);
    assert_eq!(trunc.len as usize, N);
    assert_eq!(trunc.as_str(), &long_ascii[..N]);

    let exact = InlineStr::<N>::from_str_trunc(&long_ascii[..N]);
    assert_eq!(trunc, exact);
    assert_eq!(hash_of(&trunc), hash_of(&exact));

    // Eq / Hash distinguish differing strings
    let a = InlineStr::<N>::from_str_trunc("a");
    let b = InlineStr::<N>::from_str_trunc("b");
    assert_ne!(a, b);
    let mut set = HashSet::new();
    set.insert(a);
    set.insert(b);
    assert_eq!(set.len(), 2);

    // 2-byte UTF-8 ('é' = 2 B): fill N-1 bytes of 'a', then 'é' -> must drop 'é'.
    let mut s2 = "a".repeat(N - 1);
    s2.push('é');
    let out2 = InlineStr::<N>::from_str_trunc(&s2);
    assert_eq!(out2.len as usize, N - 1);
    assert_eq!(out2.as_str(), &"a".repeat(N - 1));
    assert_eq!(out2.bytes[N - 1], 0);

    // 3-byte UTF-8 ('क' = 3 B): fill N-2 bytes of 'a', then 'क' -> must drop 'क'.
    let mut s3 = "a".repeat(N - 2);
    s3.push('क');
    let out3 = InlineStr::<N>::from_str_trunc(&s3);
    assert_eq!(out3.len as usize, N - 2);
    assert_eq!(out3.as_str(), &"a".repeat(N - 2));
    assert_eq!(&out3.bytes[N - 2..], &[0, 0]);

    // 4-byte UTF-8 ('🦀' = 4 B): fill N-3 bytes of 'a', then '🦀' -> must drop '🦀'.
    let mut s4 = "a".repeat(N - 3);
    s4.push('🦀');
    let out4 = InlineStr::<N>::from_str_trunc(&s4);
    assert_eq!(out4.len as usize, N - 3);
    assert_eq!(out4.as_str(), &"a".repeat(N - 3));
    assert_eq!(&out4.bytes[N - 3..], &[0, 0, 0]);

    // Embedded NUL preserved as valid UTF-8
    let with_nul = "a\0b";
    let nul_str = InlineStr::<N>::from_str_trunc(with_nul);
    assert_eq!(nul_str.len, 3);
    assert_eq!(nul_str.as_str(), "a\0b");

    // Invalid interior UTF-8 bytes stop cleanly at valid_up_to()
    let mut invalid = InlineStr::<N>::from_str_trunc("xy");
    invalid.bytes[2] = 0xFF;
    invalid.bytes[3] = b'z';
    invalid.len = 4;
    assert_eq!(invalid.as_str(), "xy");

    // Invalid byte at index 0 yields ""
    let mut bad0 = InlineStr::<N>::new();
    bad0.bytes[0] = 0x80;
    bad0.len = 1;
    assert_eq!(bad0.as_str(), "");

    // len > N clamping
    let mut oversized = InlineStr::<N>::from_str_trunc(&long_ascii[..N]);
    oversized.len = (N as u32).saturating_add(500);
    assert_eq!(oversized.as_str(), &long_ascii[..N]);

    let mut max_len = InlineStr::<N>::from_str_trunc(&long_ascii[..N]);
    max_len.len = u32::MAX;
    assert_eq!(max_len.as_str(), &long_ascii[..N]);
}

#[test]
fn inline_str_all_capacities_4_16_32_64_128() {
    verify_inline_str_capacity::<4>();
    verify_inline_str_capacity::<16>();
    verify_inline_str_capacity::<32>();
    verify_inline_str_capacity::<64>();
    verify_inline_str_capacity::<128>();
}

// ============================================================================
// 4. StrView Invariants
// ============================================================================

fn decode_str_view<'a>(view: StrView) -> Result<&'a str, KalpaResult> {
    if view.len == 0 {
        return Ok("");
    }
    if view.ptr.is_null() {
        return Err(KalpaResult::ERR_NULL_PTR);
    }
    // SAFETY: Test-local helper passes slices backed by live buffers or intentionally invalid UTF-8 bytes.
    let bytes = unsafe { core::slice::from_raw_parts(view.ptr, view.len) };
    core::str::from_utf8(bytes).map_err(|_| KalpaResult::ERR_INVALID_ARG)
}

#[test]
fn str_view_empty_static_null_zero_and_invalid_utf8() {
    let empty = StrView::EMPTY;
    assert_eq!(empty.len, 0);
    assert!(!empty.ptr.is_null());
    assert_eq!(StrView::default().len, 0);
    assert_eq!(decode_str_view(empty), Ok(""));

    let st = StrView::from_static("kalpa_ecs");
    assert_eq!(st.len, 9);
    assert_eq!(decode_str_view(st), Ok("kalpa_ecs"));

    // (NULL, 0) normalizes cleanly to "".
    let null_zero = StrView::from_raw(core::ptr::null(), 0);
    assert!(null_zero.ptr.is_null());
    assert_eq!(null_zero.len, 0);
    assert_eq!(decode_str_view(null_zero), Ok(""));

    // (NULL, >0) rejected.
    let null_nonempty = StrView::from_raw(core::ptr::null(), 4);
    assert_eq!(
        decode_str_view(null_nonempty),
        Err(KalpaResult::ERR_NULL_PTR)
    );

    // Invalid UTF-8 rejected.
    let bad_utf8 = [0xFFu8, 0xFEu8, 0x80u8];
    let bad_view = StrView::from_raw(bad_utf8.as_ptr(), bad_utf8.len());
    assert_eq!(decode_str_view(bad_view), Err(KalpaResult::ERR_INVALID_ARG));
}

// ============================================================================
// 5. KalpaResult, HandleId, EntityTarget, ChunkView, ColView, TransformLayout, HostApi
// ============================================================================

#[test]
fn core_wire_types_and_host_api_invariants() {
    let results = [
        (KalpaResult::OK, 0u32),
        (KalpaResult::ERR_INVALID_ARG, 1),
        (KalpaResult::ERR_NULL_PTR, 2),
        (KalpaResult::ERR_NOT_FOUND, 3),
        (KalpaResult::ERR_OUT_OF_MEMORY, 4),
        (KalpaResult::ERR_SCHEMA_MISMATCH, 5),
        (KalpaResult::ERR_SCHEDULE_LEASED, 6),
        (KalpaResult::ERR_UNSUPPORTED, 7),
        (KalpaResult::ERR_SIGNATURE_INVALID, 8),
        (KalpaResult::ERR_FAULT, 9),
    ];
    let mut seen_codes = HashSet::new();
    for (res, code) in results {
        assert_eq!(res.0, code);
        assert!(seen_codes.insert(res));
    }
    assert_eq!(seen_codes.len(), 10);

    // HandleId & LOCAL_COMP_HANDLE_BIT
    assert_eq!(HandleId::INVALID, HandleId(0));
    assert_eq!(HandleId::default(), HandleId::INVALID);
    assert_eq!(LOCAL_COMP_HANDLE_BIT, 1u32 << 31);
    for idx in [0u32, 1, 42, 0x7FFF_FFFF] {
        let tagged = HandleId(idx | LOCAL_COMP_HANDLE_BIT);
        assert_ne!(tagged.0 & LOCAL_COMP_HANDLE_BIT, 0);
        assert_eq!(tagged.0 & !LOCAL_COMP_HANDLE_BIT, idx);
    }

    // EntityTarget encode round-trips
    assert_eq!(EntityTarget::Root.encode(), (ENTITY_REF_ROOT, 0));
    assert_eq!(
        EntityTarget::Existing(EntityBits::INVALID).encode(),
        (ENTITY_REF_EXISTING, 0)
    );
    assert_eq!(
        EntityTarget::Existing(EntityBits(u64::MAX)).encode(),
        (ENTITY_REF_EXISTING, u64::MAX)
    );
    assert_eq!(EntityTarget::Temp(0).encode(), (ENTITY_REF_TEMP, 0));
    assert_eq!(
        EntityTarget::Temp(u32::MAX).encode(),
        (ENTITY_REF_TEMP, u32::MAX as u64)
    );

    // ColView, ChunkView, CHUNK_STOP, TransformLayout
    assert_eq!(size_of::<ColView>(), 32);
    assert_eq!(align_of::<ColView>(), 8);
    let col = ColView {
        ptr: core::ptr::null_mut(),
        added_ticks: core::ptr::null(),
        changed_ticks: core::ptr::null_mut(),
        stride: 16,
        flags: COL_FLAG_READ | COL_FLAG_OPTIONAL | TERM_FILTER_ADDED,
    };
    assert_eq!(col.stride, 16);

    assert_eq!(size_of::<ChunkView>(), 64);
    assert_eq!(align_of::<ChunkView>(), 8);
    assert_eq!(CHUNK_STOP, 1u64 << 63);
    // Bits 0..=62 remain disjoint from CHUNK_STOP.
    for bit in 0u32..63 {
        let dirty = 1u64 << bit;
        assert_eq!(dirty & CHUNK_STOP, 0);
        assert_eq!((dirty | CHUNK_STOP) & !CHUNK_STOP, dirty);
    }

    let chunk = ChunkView {
        sys_ctx: core::ptr::null_mut(),
        entities: core::ptr::null(),
        cols: &col,
        cmd_buf: core::ptr::null_mut(),
        len: 0,
        col_count: 1,
        last_run_tick: 10,
        this_run_tick: 11,
        flags: QUERY_KIND_MESSAGE,
        dirty_col_mask: 0,
    };
    assert_eq!(chunk.flags, QUERY_KIND_MESSAGE);

    assert_eq!(size_of::<TransformLayout>(), 24);
    assert_eq!(align_of::<TransformLayout>(), 4);
    let tl = TransformLayout::default();
    assert_eq!(tl._pad, 0);

    // KalpaHostApi 13-slot table invariants
    assert_eq!(KALPA_HOST_API_SLOT_COUNT, 13);
    assert_eq!(size_of::<KalpaHostApi>(), 112);
    assert_eq!(align_of::<KalpaHostApi>(), 8);
    assert_eq!(offset_of!(KalpaHostApi, register_module), 8);
    assert_eq!(offset_of!(KalpaHostApi, log_or_fault), 104);

    let api = KalpaHostApi {
        struct_size: size_of::<KalpaHostApi>() as u32,
        abi_version: ABI_VERSION,
        register_module: None,
        resolve_handle: None,
        for_each_chunk: None,
        iter_next_chunk: None,
        res_ptr: None,
        entity_get: None,
        cmd_flush_or_grow: None,
        mem_alloc: None,
        mem_realloc: None,
        mem_dealloc: None,
        spawn_task: None,
        call_exported: None,
        log_or_fault: None,
    };
    assert_eq!(api.struct_size, 112);
    assert_eq!(api.abi_version, 0x0001_0000);

    // Ensure all descriptor and context/callback types remain wire-constructible.
    let _qt = QueryTermDesc {
        component: HandleId(1),
        flags: COL_FLAG_WRITE | TERM_FILTER_CHANGED,
    };
    let _qd = QueryDesc {
        terms: &_qt,
        term_count: 1,
        flags: QUERY_KIND_ECS,
    };
    let _ra = ResourceAccessDesc {
        handle: HandleId(2),
        flags: COL_FLAG_READ,
    };
    let _sd = StateDesc {
        name: StrView::from_static("AppState"),
        parent_state: StrView::EMPTY,
        parent_variant: 0,
        variant_count: 2,
        default_variant: 0,
        _pad: 0,
    };
    let _sys = SystemDesc {
        name: StrView::from_static("tick"),
        schedule_name: StrView::from_static("Update"),
        set_name: StrView::EMPTY,
        before_set: StrView::EMPTY,
        after_set: StrView::EMPTY,
        entry_fn: None,
        queries: &_qd,
        resources: &_ra,
        schedule_state_handle: HandleId::INVALID,
        schedule_state_variant: 0,
        when_state_handle: HandleId::INVALID,
        when_state_variant: 0,
        query_count: 1,
        res_count: 1,
        flags: SYS_FLAG_PARALLEL,
    };
    let _obs = ObserverDesc {
        name: StrView::from_static("on_hit"),
        event_handle: HandleId(3),
        query_count: 0,
        target_entity: EntityBits::INVALID,
        entry_fn: None,
        queries: core::ptr::null(),
        resources: core::ptr::null(),
        res_count: 0,
        flags: OBS_FLAG_ON_ADD,
    };
    let _exp = ExportedFnDesc {
        name: StrView::from_static("math::step"),
        sig_hash: 0x1234,
        func: None,
    };
    let _cb: Option<ChunkCallbackFn> = None;
    let _task: Option<TaskFn> = None;
    let _sys_fn: Option<SystemEntryFn> = None;
    let _obs_fn: Option<ObserverEntryFn> = None;
    let _exp_fn: Option<ExportedEntryFn> = None;
    let _load_ctx: *mut LoadCtx = core::ptr::null_mut();
    let _host_ctx: *const HostCtx = core::ptr::null();
    let _sys_ctx: *mut SysCtx = core::ptr::null_mut();
    let _mod_ctx: *mut ModCtx = core::ptr::null_mut();
    let _user_data: *mut c_void = core::ptr::null_mut();
}

// ============================================================================
// 6. C99 Header Parity Test (`include/kalpa_abi.h`)
// ============================================================================

fn parse_c_uint_expr(expr: &str) -> Option<u64> {
    let clean = expr
        .split("/*")
        .next()
        .unwrap_or("")
        .split("//")
        .next()
        .unwrap_or("")
        .trim();

    // Handle `(UINT32_C(1) << 31)` or `(UINT64_C(1) << 63)`
    let inner = clean
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(clean)
        .trim();

    if let Some((lhs, rhs)) = inner.split_once("<<") {
        let base = parse_c_uint_expr(lhs)?;
        let shift = parse_c_uint_expr(rhs)?;
        return base.checked_shl(shift as u32);
    }

    let unwrapped = inner
        .strip_prefix("UINT32_C(")
        .or_else(|| inner.strip_prefix("UINT64_C("))
        .or_else(|| inner.strip_prefix("UINT8_C("))
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(inner)
        .trim()
        .trim_end_matches(['u', 'U']);

    if let Some(hex) = unwrapped
        .strip_prefix("0x")
        .or_else(|| unwrapped.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).ok()
    } else {
        unwrapped.parse::<u64>().ok()
    }
}

fn find_c_define(header: &str, name: &str) -> u64 {
    for line in header.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("#define") {
            let rest = rest.trim_start();
            if let Some(after_name) = rest.strip_prefix(name)
                && after_name.starts_with(char::is_whitespace)
            {
                return parse_c_uint_expr(after_name)
                    .unwrap_or_else(|| panic!("failed to parse #define {name}: {trimmed}"));
            }
        }
    }
    panic!("missing #define {name} in include/kalpa_abi.h");
}

fn find_c_enum_value(header: &str, name: &str) -> u64 {
    for line in header.lines() {
        let trimmed = line.trim();
        if let Some(after_name) = trimmed.strip_prefix(name)
            && after_name.trim_start().starts_with('=')
        {
            let rhs = after_name
                .split_once('=')
                .expect("equals")
                .1
                .split(',')
                .next()
                .expect("comma")
                .trim();
            return parse_c_uint_expr(rhs)
                .unwrap_or_else(|| panic!("failed to parse enum {name}: {trimmed}"));
        }
    }
    panic!("missing enum constant {name} in include/kalpa_abi.h");
}

#[test]
fn c99_header_parity_with_rust_abi() {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("include/kalpa_abi.h");
    let header = std::fs::read_to_string(&path).expect("read include/kalpa_abi.h");

    // 1. Version, slot count, local handle bit
    assert_eq!(
        find_c_define(&header, "KALPA_ABI_VERSION"),
        ABI_VERSION as u64
    );
    assert_eq!(
        find_c_define(&header, "KALPA_HOST_API_SLOT_COUNT"),
        KALPA_HOST_API_SLOT_COUNT as u64
    );
    assert_eq!(
        find_c_define(&header, "KALPA_LOCAL_COMP_HANDLE_BIT"),
        LOCAL_COMP_HANDLE_BIT as u64
    );

    // 2. KalpaResult enum parity
    let c_results = [
        ("KALPA_OK", KalpaResult::OK),
        ("KALPA_ERR_INVALID_ARG", KalpaResult::ERR_INVALID_ARG),
        ("KALPA_ERR_NULL_PTR", KalpaResult::ERR_NULL_PTR),
        ("KALPA_ERR_NOT_FOUND", KalpaResult::ERR_NOT_FOUND),
        ("KALPA_ERR_OUT_OF_MEMORY", KalpaResult::ERR_OUT_OF_MEMORY),
        (
            "KALPA_ERR_SCHEMA_MISMATCH",
            KalpaResult::ERR_SCHEMA_MISMATCH,
        ),
        (
            "KALPA_ERR_SCHEDULE_LEASED",
            KalpaResult::ERR_SCHEDULE_LEASED,
        ),
        ("KALPA_ERR_UNSUPPORTED", KalpaResult::ERR_UNSUPPORTED),
        (
            "KALPA_ERR_SIGNATURE_INVALID",
            KalpaResult::ERR_SIGNATURE_INVALID,
        ),
        ("KALPA_ERR_FAULT", KalpaResult::ERR_FAULT),
    ];
    for (c_name, rust_val) in c_results {
        assert_eq!(find_c_enum_value(&header, c_name), rust_val.0 as u64);
    }

    // 3. 13-slot KalpaHostApi exact order & count
    let host_api_start = header
        .find("typedef struct KalpaHostApi {")
        .expect("KalpaHostApi start");
    let host_api_end = header[host_api_start..]
        .find("} KalpaHostApi;")
        .expect("KalpaHostApi end")
        + host_api_start;
    let host_api_block = &header[host_api_start..host_api_end];

    let expected_slots = [
        "(*register_module)",
        "(*resolve_handle)",
        "(*for_each_chunk)",
        "(*iter_next_chunk)",
        "(*res_ptr)",
        "(*entity_get)",
        "(*cmd_flush_or_grow)",
        "(*mem_alloc)",
        "(*mem_realloc)",
        "(*mem_dealloc)",
        "(*spawn_task)",
        "(*call_exported)",
        "(*log_or_fault)",
    ];
    assert_eq!(expected_slots.len(), KALPA_HOST_API_SLOT_COUNT);
    assert_eq!(
        host_api_block.matches("(*").count(),
        KALPA_HOST_API_SLOT_COUNT
    );

    let mut prev_pos = 0usize;
    for slot in expected_slots {
        let pos = host_api_block
            .find(slot)
            .unwrap_or_else(|| panic!("missing slot {slot} in KalpaHostApi"));
        assert!(pos > prev_pos, "slot {slot} out of order");
        prev_pos = pos;
    }

    // 4. Command opcode values (1..=14)
    let opcodes = [
        ("KALPA_CMD_SPAWN", CmdOpcode::Spawn),
        ("KALPA_CMD_SPAWN_BATCH", CmdOpcode::SpawnBatch),
        ("KALPA_CMD_DESPAWN", CmdOpcode::Despawn),
        ("KALPA_CMD_INSERT", CmdOpcode::Insert),
        ("KALPA_CMD_REMOVE", CmdOpcode::Remove),
        ("KALPA_CMD_INSERT_RES", CmdOpcode::InsertRes),
        ("KALPA_CMD_REMOVE_RES", CmdOpcode::RemoveRes),
        ("KALPA_CMD_SET_STATE", CmdOpcode::SetState),
        ("KALPA_CMD_TRIGGER", CmdOpcode::Trigger),
        ("KALPA_CMD_SEND_MSG", CmdOpcode::SendMsg),
        ("KALPA_CMD_OBSERVE", CmdOpcode::Observe),
        ("KALPA_CMD_ADD_RELATION", CmdOpcode::AddRelation),
        ("KALPA_CMD_REMOVE_RELATION", CmdOpcode::RemoveRelation),
        ("KALPA_CMD_DEBUG_GIZMO", CmdOpcode::DebugGizmo),
    ];
    for (c_name, op) in opcodes {
        assert_eq!(find_c_enum_value(&header, c_name), u8::from(op) as u64);
    }

    // 5. Complete POD field type tags (0..=21)
    let field_types = [
        ("KALPA_FIELD_TYPE_BOOL", FIELD_TYPE_BOOL, 0u32),
        ("KALPA_FIELD_TYPE_U8", FIELD_TYPE_U8, 1),
        ("KALPA_FIELD_TYPE_I8", FIELD_TYPE_I8, 2),
        ("KALPA_FIELD_TYPE_U16", FIELD_TYPE_U16, 3),
        ("KALPA_FIELD_TYPE_I16", FIELD_TYPE_I16, 4),
        ("KALPA_FIELD_TYPE_U32", FIELD_TYPE_U32, 5),
        ("KALPA_FIELD_TYPE_I32", FIELD_TYPE_I32, 6),
        ("KALPA_FIELD_TYPE_U64", FIELD_TYPE_U64, 7),
        ("KALPA_FIELD_TYPE_I64", FIELD_TYPE_I64, 8),
        ("KALPA_FIELD_TYPE_F32", FIELD_TYPE_F32, 9),
        ("KALPA_FIELD_TYPE_F64", FIELD_TYPE_F64, 10),
        ("KALPA_FIELD_TYPE_VEC2", FIELD_TYPE_VEC2, 11),
        ("KALPA_FIELD_TYPE_VEC3", FIELD_TYPE_VEC3, 12),
        ("KALPA_FIELD_TYPE_VEC4", FIELD_TYPE_VEC4, 13),
        ("KALPA_FIELD_TYPE_QUAT", FIELD_TYPE_QUAT, 14),
        ("KALPA_FIELD_TYPE_MAT4", FIELD_TYPE_MAT4, 15),
        ("KALPA_FIELD_TYPE_ENTITY", FIELD_TYPE_ENTITY, 16),
        ("KALPA_FIELD_TYPE_INLINE_STR", FIELD_TYPE_INLINE_STR, 17),
        ("KALPA_FIELD_TYPE_ARRAY", FIELD_TYPE_ARRAY, 18),
        ("KALPA_FIELD_TYPE_STRUCT", FIELD_TYPE_STRUCT, 19),
        ("KALPA_FIELD_TYPE_ENUM", FIELD_TYPE_ENUM, 20),
        ("KALPA_FIELD_TYPE_OPTION", FIELD_TYPE_OPTION, 21),
    ];
    for (c_name, rust_const, expected_val) in field_types {
        assert_eq!(rust_const, expected_val);
        assert_eq!(find_c_define(&header, c_name), expected_val as u64);
    }

    // 6. All bitflags & constants
    let defines: [(&str, u64); 38] = [
        ("KALPA_COL_FLAG_READ", COL_FLAG_READ as u64),
        ("KALPA_COL_FLAG_WRITE", COL_FLAG_WRITE as u64),
        ("KALPA_COL_FLAG_UNTRACKED", COL_FLAG_UNTRACKED as u64),
        ("KALPA_COL_FLAG_SPARSE", COL_FLAG_SPARSE as u64),
        ("KALPA_COL_FLAG_OPTIONAL", COL_FLAG_OPTIONAL as u64),
        ("KALPA_TERM_FILTER_WITH", TERM_FILTER_WITH as u64),
        ("KALPA_TERM_FILTER_WITHOUT", TERM_FILTER_WITHOUT as u64),
        ("KALPA_TERM_FILTER_CHANGED", TERM_FILTER_CHANGED as u64),
        ("KALPA_TERM_FILTER_ADDED", TERM_FILTER_ADDED as u64),
        ("KALPA_QUERY_KIND_ECS", QUERY_KIND_ECS as u64),
        ("KALPA_QUERY_KIND_MESSAGE", QUERY_KIND_MESSAGE as u64),
        ("KALPA_FOR_EACH_SEQ", FOR_EACH_SEQ as u64),
        ("KALPA_FOR_EACH_PAR", FOR_EACH_PAR as u64),
        ("KALPA_CHUNK_STOP", CHUNK_STOP),
        ("KALPA_COMP_FLAG_DENSE", COMP_FLAG_DENSE as u64),
        ("KALPA_COMP_FLAG_SPARSE", COMP_FLAG_SPARSE as u64),
        ("KALPA_COMP_FLAG_RESOURCE", COMP_FLAG_RESOURCE as u64),
        (
            "KALPA_COMP_FLAG_GLOBAL_EVENT",
            COMP_FLAG_GLOBAL_EVENT as u64,
        ),
        ("KALPA_COMP_FLAG_MESSAGE", COMP_FLAG_MESSAGE as u64),
        ("KALPA_COMP_FLAG_RELATION", COMP_FLAG_RELATION as u64),
        ("KALPA_COMP_FLAG_STATE", COMP_FLAG_STATE as u64),
        (
            "KALPA_COMP_FLAG_ENTITY_EVENT",
            COMP_FLAG_ENTITY_EVENT as u64,
        ),
        ("KALPA_RESOLVE_KIND_COMP", RESOLVE_KIND_COMP as u64),
        ("KALPA_RESOLVE_KIND_RES", RESOLVE_KIND_RES as u64),
        ("KALPA_RESOLVE_KIND_EVENT", RESOLVE_KIND_EVENT as u64),
        ("KALPA_RESOLVE_KIND_MSG", RESOLVE_KIND_MSG as u64),
        ("KALPA_RESOLVE_KIND_REL", RESOLVE_KIND_REL as u64),
        ("KALPA_RESOLVE_KIND_STATE", RESOLVE_KIND_STATE as u64),
        ("KALPA_RESOLVE_KIND_FN", RESOLVE_KIND_FN as u64),
        ("KALPA_LOG_LEVEL_TRACE", LOG_LEVEL_TRACE as u64),
        ("KALPA_LOG_LEVEL_DEBUG", LOG_LEVEL_DEBUG as u64),
        ("KALPA_LOG_LEVEL_INFO", LOG_LEVEL_INFO as u64),
        ("KALPA_LOG_LEVEL_WARN", LOG_LEVEL_WARN as u64),
        ("KALPA_LOG_LEVEL_ERROR", LOG_LEVEL_ERROR as u64),
        ("KALPA_LOG_LEVEL_FAULT", LOG_LEVEL_FAULT as u64),
        ("KALPA_SYS_FLAG_PARALLEL", SYS_FLAG_PARALLEL as u64),
        ("KALPA_SYS_FLAG_ONCE_POST", SYS_FLAG_ONCE_POST as u64),
        ("KALPA_SYS_FLAG_ONCE_PRE", SYS_FLAG_ONCE_PRE as u64),
    ];
    for (c_name, rust_val) in defines {
        assert_eq!(find_c_define(&header, c_name), rust_val, "{c_name}");
    }

    let extra_defines = [
        (
            "KALPA_QUERY_KIND_RELATION_TARGET",
            QUERY_KIND_RELATION_TARGET as u64,
        ),
        ("KALPA_COMP_FLAG_OPAQUE_RES", COMP_FLAG_OPAQUE_RES as u64),
        ("KALPA_OBS_FLAG_TEMPLATE", OBS_FLAG_TEMPLATE as u64),
        ("KALPA_OBS_FLAG_ON_ADD", OBS_FLAG_ON_ADD as u64),
        ("KALPA_OBS_FLAG_ON_REMOVE", OBS_FLAG_ON_REMOVE as u64),
        (
            "KALPA_OBS_CTX_STOP_PROPAGATE",
            OBS_CTX_STOP_PROPAGATE as u64,
        ),
        ("KALPA_ENTITY_REF_ROOT", ENTITY_REF_ROOT as u64),
        ("KALPA_ENTITY_REF_EXISTING", ENTITY_REF_EXISTING as u64),
        ("KALPA_ENTITY_REF_TEMP", ENTITY_REF_TEMP as u64),
        ("KALPA_GIZMO_KIND_LINE", GIZMO_KIND_LINE as u64),
        ("KALPA_GIZMO_KIND_SPHERE", GIZMO_KIND_SPHERE as u64),
        ("KALPA_GIZMO_KIND_AABB", GIZMO_KIND_AABB as u64),
    ];
    for (c_name, rust_val) in extra_defines {
        assert_eq!(find_c_define(&header, c_name), rust_val, "{c_name}");
    }

    // 7. Struct names and 64-bit KALPA_STATIC_ASSERT sizes match Rust size_of
    let struct_names = [
        "KalpaLoadCtx",
        "KalpaHostCtx",
        "KalpaSysCtx",
        "KalpaModCtx",
        "KalpaStrView",
        "KalpaInlineStr32",
        "KalpaInlineStr64",
        "KalpaInlineStr128",
        "KalpaTransformLayout",
        "KalpaSysCtxHeader",
        "KalpaColView",
        "KalpaCmdBuf",
        "KalpaChunkView",
        "KalpaFieldDesc",
        "KalpaComponentDesc",
        "KalpaStateDesc",
        "KalpaQueryTermDesc",
        "KalpaQueryDesc",
        "KalpaRelationTargetQueryEnv",
        "KalpaResourceAccessDesc",
        "KalpaSystemDesc",
        "KalpaObserverDesc",
        "KalpaExportedFnDesc",
        "KalpaModuleDesc",
        "KalpaHostApi",
        "KalpaCmdHeader",
        "KalpaCmdCompHeader",
        "KalpaCmdObservePayload",
    ];
    for name in struct_names {
        assert!(
            header.contains(name),
            "missing C struct {name} in include/kalpa_abi.h"
        );
    }

    // Ensure Transform is intentionally omitted as a concrete C struct.
    assert!(!header.contains("typedef struct KalpaTransform {"));
    assert!(!header.contains("typedef struct Transform {"));

    let size_checks = [
        ("KalpaStrView", size_of::<StrView>()),
        ("KalpaColView", size_of::<ColView>()),
        ("KalpaCmdBuf", size_of::<CmdBuf>()),
        ("KalpaChunkView", size_of::<ChunkView>()),
        ("KalpaFieldDesc", size_of::<FieldDesc>()),
        ("KalpaComponentDesc", size_of::<ComponentDesc>()),
        ("KalpaStateDesc", size_of::<StateDesc>()),
        ("KalpaQueryDesc", size_of::<QueryDesc>()),
        ("KalpaSystemDesc", size_of::<SystemDesc>()),
        ("KalpaObserverDesc", size_of::<ObserverDesc>()),
        ("KalpaExportedFnDesc", size_of::<ExportedFnDesc>()),
        ("KalpaModuleDesc", size_of::<ModuleDesc>()),
        ("KalpaHostApi", size_of::<KalpaHostApi>()),
        ("KalpaInlineStr32", size_of::<InlineStr<32>>()),
        ("KalpaInlineStr64", size_of::<InlineStr<64>>()),
        ("KalpaInlineStr128", size_of::<InlineStr<128>>()),
        ("KalpaTransformLayout", size_of::<TransformLayout>()),
        ("KalpaSysCtxHeader", size_of::<SysCtxHeader>()),
        ("KalpaQueryTermDesc", size_of::<QueryTermDesc>()),
        (
            "KalpaRelationTargetQueryEnv",
            size_of::<RelationTargetQueryEnv>(),
        ),
        ("KalpaResourceAccessDesc", size_of::<ResourceAccessDesc>()),
        ("KalpaCmdHeader", size_of::<CmdHeader>()),
        ("KalpaCmdCompHeader", size_of::<CmdCompHeader>()),
        ("KalpaCmdObservePayload", size_of::<CmdObservePayload>()),
    ];
    for (c_struct, rust_size) in size_checks {
        let needle = format!("sizeof({c_struct}) == {rust_size}");
        assert!(
            header.contains(&needle),
            "missing C static_assert `{needle}` in include/kalpa_abi.h"
        );
    }
}
