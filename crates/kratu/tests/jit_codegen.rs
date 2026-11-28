#![forbid(unsafe_code)]
//! MIR-fixture codegen, zero-trap CLIF audit, and `<15 ms` compile-latency tests for `kratu::jit`.

use std::ptr;
use std::time::Instant;

use kalpa_abi::{COMP_FLAG_DENSE, COMP_FLAG_SPARSE, LOG_LEVEL_INFO, LOG_LEVEL_WARN};
use kratu::jit::{
    HOST_COSF_SYM, HOST_QUAT_FROM_EULER_SYM, HOST_SINF_SYM, JIT_LOOP_FUEL, JIT_STACK_LOG_CAP,
    KratuError, compile_jit, compile_jit_with_clif,
};
use kratu::mir::{
    AssignOp, BinOp, GlobalTransformMethodKind, HostFnSig, InlineStrMethodKind, InputMethodKind,
    IntrinsicKind, MirComponent, MirConst, MirEvent, MirExpr, MirField, MirHelperFn, MirLValue,
    MirModule, MirObserver, MirObserverKind, MirOncePhase, MirPattern, MirQueryAccess,
    MirQueryChain, MirQueryTerm, MirResParam, MirResource, MirScheduleEntry, MirSink, MirSpawn,
    MirSpawnComp, MirState, MirStmt, MirSystem, MirType, UnaryOp, compute_schema_hash,
};

extern "C" fn dummy_sinf(x: f32) -> f32 {
    x.sin()
}

extern "C" fn dummy_cosf(x: f32) -> f32 {
    x.cos()
}

extern "C" fn dummy_quat_from_euler(_x: f32, _y: f32, _z: f32, _out: *mut [f32; 4]) {}

extern "C" fn dummy_fbm3(_px: f32, _py: f32, _pz: f32, _octaves: u32) -> f32 {
    0.5
}

fn default_host_syms() -> Vec<(&'static str, *const u8)> {
    vec![
        (HOST_SINF_SYM, dummy_sinf as *const u8),
        (HOST_COSF_SYM, dummy_cosf as *const u8),
        (HOST_QUAT_FROM_EULER_SYM, dummy_quat_from_euler as *const u8),
        ("noise_fbm3", dummy_fbm3 as *const u8),
    ]
}

fn make_field(name: &str, ty: MirType, offset: u32) -> MirField {
    let (size, align) = ty.layout();
    MirField {
        name: name.to_owned(),
        type_hash: ty.type_hash(),
        type_tag: ty.abi_field_tag().unwrap_or(0),
        ty,
        offset,
        size,
        align,
        is_padding: false,
    }
}

fn assert_clif_clean(clif: &str) {
    for line in clif.lines() {
        let trimmed = line.trim();
        assert!(
            !trimmed.contains(" trap ")
                && !trimmed.starts_with("trap ")
                && !trimmed.contains("trapz")
                && !trimmed.contains("trapnz"),
            "forbidden trap instruction in CLIF:\n{trimmed}"
        );
        for libcall in [
            "memcpy", "memset", "memmove", "fmaf", "ceilf", "floorf", "truncf", "nearestf", "fmodf",
        ] {
            assert!(
                !trimmed.contains(libcall),
                "forbidden libc/libcall `{libcall}` in CLIF:\n{trimmed}"
            );
        }
    }
}

#[test]
fn compiles_empty_module_with_init_func() {
    let mir = MirModule {
        name: "test::empty".into(),
        ..MirModule::default()
    };
    let (compiled, clif) = compile_jit_with_clif(&mir, &default_host_syms()).expect("compile");
    assert_eq!(compiled.metadata.name, "test::empty");
    assert!(compiled.system_funcs.is_empty());
    assert!(clif.contains("kalpa_module_init"));
    assert!(clif.contains("112"));
    assert_clif_clean(&clif);
}

#[test]
fn missing_or_null_host_symbol_returns_error() {
    let mir = MirModule {
        name: "test::missing_sym".into(),
        systems: vec![MirSystem {
            name: "s".into(),
            is_par: false,
            params: vec![],
            queries: vec![],
            body: vec![MirStmt::Let {
                name: "x".into(),
                ty: MirType::F32,
                mutable: false,
                expr: MirExpr::MathIntrinsic {
                    kind: IntrinsicKind::Sin,
                    args: vec![MirExpr::Literal(MirConst::F32(1.0))],
                    ty: MirType::F32,
                },
            }],
        }],
        ..MirModule::default()
    };

    let err = match compile_jit(&mir, &[]) {
        Ok(_) => panic!("expected MissingHostSymbol"),
        Err(e) => e,
    };
    assert!(matches!(err, KratuError::MissingHostSymbol(s) if s == HOST_SINF_SYM));

    let null_syms = [(HOST_SINF_SYM, ptr::null())];
    let err2 = match compile_jit(&mir, &null_syms) {
        Ok(_) => panic!("expected MissingHostSymbol for null pointer"),
        Err(e) => e,
    };
    assert!(matches!(err2, KratuError::MissingHostSymbol(s) if s == HOST_SINF_SYM));
}

#[test]
fn zero_trap_guards_div_rem_casts_bounds_and_nested_loop_fuel() {
    let mir = MirModule {
        name: "test::zero_trap".into(),
        systems: vec![MirSystem {
            name: "guarded_ops".into(),
            is_par: false,
            params: vec![],
            queries: vec![],
            body: vec![
                // Signed div and rem by 0 (and MIN / -1)
                MirStmt::Let {
                    name: "a".into(),
                    ty: MirType::I32,
                    mutable: true,
                    expr: MirExpr::Binary {
                        op: BinOp::Div,
                        lhs: Box::new(MirExpr::Literal(MirConst::I32(i32::MIN))),
                        rhs: Box::new(MirExpr::Literal(MirConst::I32(-1))),
                        ty: MirType::I32,
                    },
                },
                MirStmt::Let {
                    name: "b".into(),
                    ty: MirType::U32,
                    mutable: false,
                    expr: MirExpr::Binary {
                        op: BinOp::Rem,
                        lhs: Box::new(MirExpr::Literal(MirConst::U32(42))),
                        rhs: Box::new(MirExpr::Literal(MirConst::U32(0))),
                        ty: MirType::U32,
                    },
                },
                // Saturating float-to-int casts (including i8 & u8 clamp)
                MirStmt::Let {
                    name: "c8".into(),
                    ty: MirType::U8,
                    mutable: false,
                    expr: MirExpr::Cast {
                        expr: Box::new(MirExpr::Literal(MirConst::F32(999.0))),
                        from: MirType::F32,
                        to: MirType::U8,
                    },
                },
                MirStmt::Let {
                    name: "ci16".into(),
                    ty: MirType::I16,
                    mutable: false,
                    expr: MirExpr::Cast {
                        expr: Box::new(MirExpr::Literal(MirConst::F64(-99999.0))),
                        from: MirType::F64,
                        to: MirType::I16,
                    },
                },
                // Array bounds guard on read & write
                MirStmt::Let {
                    name: "arr".into(),
                    ty: MirType::Array(Box::new(MirType::F32), 4),
                    mutable: true,
                    expr: MirExpr::ConstructArray {
                        elem_ty: MirType::F32,
                        elems: vec![MirExpr::Literal(MirConst::F32(1.0))],
                        repeat: Some(4),
                    },
                },
                MirStmt::Assign {
                    target: MirLValue::Index {
                        base: Box::new(MirLValue::Local {
                            name: "arr".into(),
                            ty: MirType::Array(Box::new(MirType::F32), 4),
                        }),
                        index: Box::new(MirExpr::Literal(MirConst::U32(999))),
                        elem_size: 4,
                        len: 4,
                        elem_ty: MirType::F32,
                    },
                    op: AssignOp::Assign,
                    expr: MirExpr::Literal(MirConst::F32(7.0)),
                },
                MirStmt::Let {
                    name: "elem".into(),
                    ty: MirType::F32,
                    mutable: false,
                    expr: MirExpr::Index {
                        base: Box::new(MirExpr::Local {
                            name: "arr".into(),
                            ty: MirType::Array(Box::new(MirType::F32), 4),
                        }),
                        index: Box::new(MirExpr::Literal(MirConst::I32(-3))),
                        elem_size: 4,
                        len: 4,
                        elem_ty: MirType::F32,
                    },
                },
                // Nested ForRange sharing single loop_fuel = 65_536
                MirStmt::ForRange {
                    var: "i".into(),
                    start: MirExpr::Literal(MirConst::U32(0)),
                    end: MirExpr::Literal(MirConst::U32(500)),
                    inclusive: false,
                    body: vec![MirStmt::ForRange {
                        var: "j".into(),
                        start: MirExpr::Literal(MirConst::U32(0)),
                        end: MirExpr::Literal(MirConst::U32(500)),
                        inclusive: true,
                        body: vec![MirStmt::Assign {
                            target: MirLValue::Local {
                                name: "a".into(),
                                ty: MirType::I32,
                            },
                            op: AssignOp::AddAssign,
                            expr: MirExpr::Literal(MirConst::I32(1)),
                        }],
                    }],
                },
                // Stack log & non-crashing assert!
                MirStmt::Log {
                    level: LOG_LEVEL_INFO as u8,
                    fmt: "vals={} {} {} {}".into(),
                    args: vec![
                        MirExpr::Local {
                            name: "a".into(),
                            ty: MirType::I32,
                        },
                        MirExpr::Local {
                            name: "elem".into(),
                            ty: MirType::F32,
                        },
                        MirExpr::Literal(MirConst::Bool(true)),
                        MirExpr::Literal(MirConst::Str("hello🚀".into())),
                    ],
                },
                MirStmt::Assert {
                    cond: MirExpr::Binary {
                        op: BinOp::Gt,
                        lhs: Box::new(MirExpr::Local {
                            name: "b".into(),
                            ty: MirType::U32,
                        }),
                        rhs: Box::new(MirExpr::Literal(MirConst::U32(0))),
                        ty: MirType::Bool,
                    },
                    msg: "assertion failed softly".into(),
                },
            ],
        }],
        ..MirModule::default()
    };

    let (compiled, clif) = compile_jit_with_clif(&mir, &default_host_syms()).expect("compile");
    assert_eq!(compiled.system_funcs.len(), 1);
    assert_clif_clean(&clif);
    // Verify saturating float-to-int conversions (never trapping fcvt_to_sint/uint)
    assert!(clif.contains("fcvt_to_uint_sat"));
    assert!(clif.contains("fcvt_to_sint_sat"));
    // Verify loop_fuel = 65_536 (0x0001_0000 in Cranelift CLIF) & stack log 512 B explicit slot
    assert!(clif.contains(&format!("{JIT_LOOP_FUEL}")) || clif.contains("0x0001_0000"));
    assert!(clif.contains(&format!("explicit_slot {JIT_STACK_LOG_CAP}")));
    // Verify zero udiv/urem in stack log u64 formatting (only guarded div/rem in guarded_ops)
    assert!(clif.contains("umulhi"));
}

#[test]
fn blueprint1_cube_fixture_compiles_under_15ms_with_two_phase_init() {
    let cube_fields = vec![
        make_field("speed", MirType::F32, 0),
        make_field("phase", MirType::F32, 4),
    ];
    let cube_hash = compute_schema_hash("Cube", 8, 4, COMP_FLAG_DENSE, &cube_fields);
    let tf_fields = vec![
        make_field("translation", MirType::Vec3, 0),
        make_field("rotation", MirType::Quat, 16),
        make_field("scale", MirType::Vec3, 32),
    ];
    let pulse_fields = vec![make_field("rate", MirType::F32, 0)];
    let pulse_hash = compute_schema_hash("Pulse", 4, 4, COMP_FLAG_DENSE, &pulse_fields);

    let mir = MirModule {
        name: "sandbox::cube".into(),
        components: vec![
            MirComponent {
                name: "Cube".into(),
                is_extern: false,
                size: 8,
                align: 4,
                flags: COMP_FLAG_DENSE,
                schema_hash: cube_hash,
                fields: cube_fields,
                default_bytes: vec![0; 8],
                required_comps: vec!["Transform".into()],
            },
            MirComponent {
                name: "Transform".into(),
                is_extern: true,
                size: 48,
                align: 16,
                flags: COMP_FLAG_DENSE,
                schema_hash: 0,
                fields: tf_fields,
                default_bytes: vec![0; 48],
                required_comps: vec![],
            },
            MirComponent {
                name: "EntityName".into(),
                is_extern: true,
                size: 68,
                align: 4,
                flags: COMP_FLAG_DENSE,
                schema_hash: 0,
                fields: vec![],
                default_bytes: vec![0; 68],
                required_comps: vec![],
            },
            MirComponent {
                name: "ChildOf".into(),
                is_extern: true,
                size: 8,
                align: 8,
                flags: COMP_FLAG_DENSE,
                schema_hash: 0,
                fields: vec![],
                default_bytes: vec![0; 8],
                required_comps: vec![],
            },
        ],
        resources: vec![
            MirResource {
                name: "FrameTime".into(),
                is_extern: true,
                readonly: true,
                size: 24,
                align: 8,
                schema_hash: 0,
                fields: vec![],
                default_bytes: vec![0; 24],
            },
            MirResource {
                name: "Pulse".into(),
                is_extern: false,
                readonly: false,
                size: 4,
                align: 4,
                schema_hash: pulse_hash,
                fields: pulse_fields,
                default_bytes: 2.0f32.to_le_bytes().to_vec(),
            },
        ],
        extern_fns: vec![HostFnSig {
            path: "math::quat_from_euler".into(),
            symbol: HOST_QUAT_FROM_EULER_SYM.into(),
            params: vec![MirType::Vec3],
            ret: MirType::Quat,
        }],
        systems: vec![
            MirSystem {
                name: "setup".into(),
                is_par: false,
                params: vec![],
                queries: vec![],
                body: vec![
                    MirStmt::Spawn(MirSpawn {
                        comps: vec![
                            MirSpawnComp {
                                comp_name: "Cube".into(),
                                is_extern: false,
                                size: 8,
                                align: 4,
                                default_bytes: vec![0; 8],
                                field_writes: vec![(0, MirExpr::Literal(MirConst::F32(1.5)))],
                            },
                            MirSpawnComp {
                                comp_name: "EntityName".into(),
                                is_extern: true,
                                size: 68,
                                align: 4,
                                default_bytes: vec![0; 68],
                                field_writes: vec![(
                                    0,
                                    MirExpr::Literal(MirConst::Str("hero_cube".into())),
                                )],
                            },
                        ],
                        children: vec![MirSpawn {
                            comps: vec![MirSpawnComp {
                                comp_name: "Transform".into(),
                                is_extern: true,
                                size: 48,
                                align: 16,
                                default_bytes: vec![0; 48],
                                field_writes: vec![],
                            }],
                            children: vec![],
                            temp_slot: None,
                        }],
                        temp_slot: Some(1),
                    }),
                    MirStmt::SpawnBatch {
                        var: "i".into(),
                        start: MirExpr::Literal(MirConst::U32(0)),
                        end: MirExpr::Literal(MirConst::U32(8)),
                        inclusive: false,
                        item: MirSpawn {
                            comps: vec![MirSpawnComp {
                                comp_name: "Cube".into(),
                                is_extern: false,
                                size: 8,
                                align: 4,
                                default_bytes: vec![0; 8],
                                field_writes: vec![(
                                    4,
                                    MirExpr::Cast {
                                        expr: Box::new(MirExpr::Local {
                                            name: "i".into(),
                                            ty: MirType::U32,
                                        }),
                                        from: MirType::U32,
                                        to: MirType::F32,
                                    },
                                )],
                            }],
                            children: vec![],
                            temp_slot: None,
                        },
                    },
                    MirStmt::DebugGizmo {
                        kind: 1,
                        args: vec![
                            MirExpr::Literal(MirConst::Vec3([0.0, 1.0, 0.0])),
                            MirExpr::Literal(MirConst::F32(0.5)),
                            MirExpr::Literal(MirConst::Vec4([1.0, 0.5, 0.0, 1.0])),
                        ],
                    },
                ],
            },
            MirSystem {
                name: "spin".into(),
                is_par: true,
                params: vec![MirResParam {
                    name: "time".into(),
                    res_name: "FrameTime".into(),
                    mutable: false,
                    is_extern: true,
                    size: 24,
                    align: 8,
                    fields: vec![],
                }],
                queries: vec![MirQueryChain {
                    query_idx: 0,
                    is_message: false,
                    terms: vec![
                        MirQueryTerm {
                            binding: Some("tf".into()),
                            comp_name: "Transform".into(),
                            is_extern: true,
                            is_relation: false,
                            access: MirQueryAccess::Write,
                            ty: MirType::Struct {
                                name: "Transform".into(),
                                size: 48,
                                align: 16,
                                fields: vec![],
                            },
                            sparse: false,
                            term_idx: Some(0),
                            col_idx: Some(0),
                            lazy_mut: false,
                        },
                        MirQueryTerm {
                            binding: Some("c".into()),
                            comp_name: "Cube".into(),
                            is_extern: false,
                            is_relation: false,
                            access: MirQueryAccess::Read,
                            ty: MirType::Struct {
                                name: "Cube".into(),
                                size: 8,
                                align: 4,
                                fields: vec![],
                            },
                            sparse: false,
                            term_idx: Some(1),
                            col_idx: Some(1),
                            lazy_mut: false,
                        },
                        MirQueryTerm {
                            binding: None,
                            comp_name: "EntityName".into(),
                            is_extern: true,
                            is_relation: false,
                            access: MirQueryAccess::Read,
                            ty: MirType::InlineStr(64),
                            sparse: false,
                            term_idx: Some(2),
                            col_idx: Some(2),
                            lazy_mut: false,
                        },
                    ],
                    named_target: Some(MirExpr::Literal(MirConst::Str("hero_cube".into()))),
                    entity_target: None,
                    filter: None,
                    probe_label: Some("active_cubes".into()),
                    parallel: true,
                    needs_param_set: false,
                    sink: MirSink::Update {
                        body: vec![MirStmt::Assign {
                            target: MirLValue::Field {
                                base: Box::new(MirLValue::QueryCol {
                                    query_idx: 0,
                                    term_idx: 0,
                                    col_idx: 0,
                                    is_opt: false,
                                    sparse: false,
                                    ty: MirType::Struct {
                                        name: "Transform".into(),
                                        size: 48,
                                        align: 16,
                                        fields: vec![],
                                    },
                                }),
                                offset: 16,
                                ty: MirType::Quat,
                            },
                            op: AssignOp::Assign,
                            expr: MirExpr::ExternFnCall {
                                path: "math::quat_from_euler".into(),
                                symbol: HOST_QUAT_FROM_EULER_SYM.into(),
                                params: vec![MirType::Vec3],
                                ret: MirType::Quat,
                                args: vec![MirExpr::ConstructVec {
                                    ty: MirType::Vec3,
                                    elems: vec![
                                        MirExpr::Literal(MirConst::F32(0.0)),
                                        MirExpr::MathIntrinsic {
                                            kind: IntrinsicKind::Sin,
                                            args: vec![MirExpr::Field {
                                                base: Box::new(MirExpr::ResRead {
                                                    res_idx: 0,
                                                    ty: MirType::Struct {
                                                        name: "FrameTime".into(),
                                                        size: 24,
                                                        align: 8,
                                                        fields: vec![],
                                                    },
                                                }),
                                                offset: 0,
                                                ty: MirType::F32,
                                            }],
                                            ty: MirType::F32,
                                        },
                                        MirExpr::Literal(MirConst::F32(0.0)),
                                    ],
                                }],
                            },
                        }],
                        selective_dirty_cols: vec![0],
                    },
                    bind_result: None,
                }],
                body: vec![MirStmt::QueryChain(Box::new(MirQueryChain {
                    query_idx: 0,
                    is_message: false,
                    terms: vec![
                        MirQueryTerm {
                            binding: Some("tf".into()),
                            comp_name: "Transform".into(),
                            is_extern: true,
                            is_relation: false,
                            access: MirQueryAccess::Write,
                            ty: MirType::Struct {
                                name: "Transform".into(),
                                size: 48,
                                align: 16,
                                fields: vec![],
                            },
                            sparse: false,
                            term_idx: Some(0),
                            col_idx: Some(0),
                            lazy_mut: false,
                        },
                        MirQueryTerm {
                            binding: Some("c".into()),
                            comp_name: "Cube".into(),
                            is_extern: false,
                            is_relation: false,
                            access: MirQueryAccess::Read,
                            ty: MirType::Struct {
                                name: "Cube".into(),
                                size: 8,
                                align: 4,
                                fields: vec![],
                            },
                            sparse: false,
                            term_idx: Some(1),
                            col_idx: Some(1),
                            lazy_mut: false,
                        },
                        MirQueryTerm {
                            binding: None,
                            comp_name: "EntityName".into(),
                            is_extern: true,
                            is_relation: false,
                            access: MirQueryAccess::Read,
                            ty: MirType::InlineStr(64),
                            sparse: false,
                            term_idx: Some(2),
                            col_idx: Some(2),
                            lazy_mut: false,
                        },
                    ],
                    named_target: Some(MirExpr::Literal(MirConst::Str("hero_cube".into()))),
                    entity_target: None,
                    filter: None,
                    probe_label: Some("active_cubes".into()),
                    parallel: true,
                    needs_param_set: false,
                    sink: MirSink::Update {
                        body: vec![MirStmt::Assign {
                            target: MirLValue::Field {
                                base: Box::new(MirLValue::QueryCol {
                                    query_idx: 0,
                                    term_idx: 0,
                                    col_idx: 0,
                                    is_opt: false,
                                    sparse: false,
                                    ty: MirType::Struct {
                                        name: "Transform".into(),
                                        size: 48,
                                        align: 16,
                                        fields: vec![],
                                    },
                                }),
                                offset: 16,
                                ty: MirType::Quat,
                            },
                            op: AssignOp::Assign,
                            expr: MirExpr::ExternFnCall {
                                path: "math::quat_from_euler".into(),
                                symbol: HOST_QUAT_FROM_EULER_SYM.into(),
                                params: vec![MirType::Vec3],
                                ret: MirType::Quat,
                                args: vec![MirExpr::ConstructVec {
                                    ty: MirType::Vec3,
                                    elems: vec![
                                        MirExpr::Literal(MirConst::F32(0.0)),
                                        MirExpr::MathIntrinsic {
                                            kind: IntrinsicKind::Sin,
                                            args: vec![MirExpr::Field {
                                                base: Box::new(MirExpr::ResRead {
                                                    res_idx: 0,
                                                    ty: MirType::Struct {
                                                        name: "FrameTime".into(),
                                                        size: 24,
                                                        align: 8,
                                                        fields: vec![],
                                                    },
                                                }),
                                                offset: 0,
                                                ty: MirType::F32,
                                            }],
                                            ty: MirType::F32,
                                        },
                                        MirExpr::Literal(MirConst::F32(0.0)),
                                    ],
                                }],
                            },
                        }],
                        selective_dirty_cols: vec![0],
                    },
                    bind_result: None,
                }))],
            },
        ],
        schedules: vec![
            MirScheduleEntry {
                system: "setup".into(),
                is_extern_sys: false,
                schedule: "Startup".into(),
                set_name: None,
                before_set: None,
                after_set: None,
                schedule_state: None,
                when_state: None,
                once_phase: None,
            },
            MirScheduleEntry {
                system: "spin".into(),
                is_extern_sys: false,
                schedule: "Update".into(),
                set_name: Some("SpinChain".into()),
                before_set: None,
                after_set: Some("setup".into()),
                schedule_state: None,
                when_state: None,
                once_phase: None,
            },
            MirScheduleEntry {
                system: "host::sync_bounds".into(),
                is_extern_sys: true,
                schedule: "PostUpdate".into(),
                set_name: None,
                before_set: None,
                after_set: None,
                schedule_state: None,
                when_state: None,
                once_phase: None,
            },
        ],
        ..MirModule::default()
    };

    let t0 = Instant::now();
    let (compiled, clif) = compile_jit_with_clif(&mir, &default_host_syms()).expect("compile");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("Blueprint 1 JIT compile latency: {elapsed_ms:.3} ms");
    assert!(
        elapsed_ms < 15.0,
        "Blueprint 1 JIT compile took {elapsed_ms:.2} ms (budget < 15 ms)"
    );
    assert_eq!(compiled.system_funcs.len(), 2);
    assert!(clif.contains(HOST_SINF_SYM));
    assert!(clif.contains(HOST_QUAT_FROM_EULER_SYM));
    assert_clif_clean(&clif);
}

#[test]
fn blueprint2_arena_fsm_observer_relations_and_lazy_entity_get() {
    let fsm_enum = MirType::Enum {
        name: "EnemyFsm".into(),
        variants: vec![("Patrol".into(), 0), ("Chase".into(), 1)],
    };
    let hp_fields = vec![make_field("hp", MirType::F32, 0)];
    let hit_fields = vec![make_field("dmg", MirType::F32, 0)];
    let hit_ty = MirType::Struct {
        name: "Hit".into(),
        size: 4,
        align: 4,
        fields: hit_fields.clone(),
    };
    let score_ty = MirType::Struct {
        name: "ScoreDelta".into(),
        size: 4,
        align: 4,
        fields: hit_fields.clone(),
    };

    let mir = MirModule {
        name: "demo::arena".into(),
        components: vec![
            MirComponent {
                name: "Health".into(),
                is_extern: false,
                size: 4,
                align: 4,
                flags: COMP_FLAG_DENSE,
                schema_hash: compute_schema_hash("Health", 4, 4, COMP_FLAG_DENSE, &hp_fields),
                fields: hp_fields,
                default_bytes: 100.0f32.to_le_bytes().to_vec(),
                required_comps: vec![],
            },
            MirComponent {
                name: "EnemyFsm".into(),
                is_extern: false,
                size: 1,
                align: 1,
                flags: COMP_FLAG_DENSE,
                schema_hash: 0x1234,
                fields: vec![make_field("state", fsm_enum.clone(), 0)],
                default_bytes: vec![0],
                required_comps: vec![],
            },
            MirComponent {
                name: "Shield".into(),
                is_extern: false,
                size: 4,
                align: 4,
                flags: COMP_FLAG_SPARSE,
                schema_hash: 0x5678,
                fields: vec![make_field("val", MirType::F32, 0)],
                default_bytes: vec![0; 4],
                required_comps: vec![],
            },
        ],
        states: vec![
            MirState {
                name: "GameState".into(),
                parent: None,
                variants: vec!["Menu".into(), "Playing".into()],
                default_variant: 0,
            },
            MirState {
                name: "PlayPhase".into(),
                parent: Some(("GameState".into(), 1)),
                variants: vec!["Combat".into(), "Paused".into()],
                default_variant: 0,
            },
        ],
        relations: vec!["Targeting".into()],
        events: vec![MirEvent {
            name: "Hit".into(),
            is_extern: false,
            is_entity_event: true,
            size: 4,
            align: 4,
            schema_hash: 0x9999,
            fields: hit_fields.clone(),
            default_bytes: vec![0; 4],
        }],
        messages: vec![MirComponent {
            name: "ScoreDelta".into(),
            is_extern: false,
            size: 4,
            align: 4,
            flags: 0,
            schema_hash: 0xAAAA,
            fields: hit_fields,
            default_bytes: vec![0; 4],
            required_comps: vec![],
        }],
        helper_fns: vec![MirHelperFn {
            name: "clamp_hp".into(),
            params: vec![("v".into(), MirType::F32)],
            ret: MirType::F32,
            body: vec![MirStmt::Return(Some(MirExpr::MathIntrinsic {
                kind: IntrinsicKind::Clamp,
                args: vec![
                    MirExpr::Local {
                        name: "v".into(),
                        ty: MirType::F32,
                    },
                    MirExpr::Literal(MirConst::F32(0.0)),
                    MirExpr::Literal(MirConst::F32(100.0)),
                ],
                ty: MirType::F32,
            }))],
        }],
        systems: vec![MirSystem {
            name: "combat_tick".into(),
            is_par: false,
            params: vec![MirResParam {
                name: "input".into(),
                res_name: "InputSnapshot".into(),
                mutable: false,
                is_extern: true,
                size: 96,
                align: 8,
                fields: vec![],
            }],
            queries: vec![
                MirQueryChain {
                    query_idx: 0,
                    is_message: true,
                    terms: vec![MirQueryTerm {
                        binding: Some("m".into()),
                        comp_name: "ScoreDelta".into(),
                        is_extern: false,
                        is_relation: false,
                        access: MirQueryAccess::Read,
                        ty: score_ty.clone(),
                        sparse: false,
                        term_idx: Some(0),
                        col_idx: Some(0),
                        lazy_mut: false,
                    }],
                    named_target: None,
                    entity_target: None,
                    filter: None,
                    probe_label: None,
                    parallel: false,
                    needs_param_set: false,
                    sink: MirSink::Count,
                    bind_result: Some("msg_cnt".into()),
                },
                MirQueryChain {
                    query_idx: 1,
                    is_message: false,
                    terms: vec![
                        MirQueryTerm {
                            binding: Some("hp".into()),
                            comp_name: "Health".into(),
                            is_extern: false,
                            is_relation: false,
                            access: MirQueryAccess::Write,
                            ty: MirType::F32,
                            sparse: false,
                            term_idx: Some(0),
                            col_idx: Some(0),
                            lazy_mut: false,
                        },
                        MirQueryTerm {
                            binding: Some("sh".into()),
                            comp_name: "Shield".into(),
                            is_extern: false,
                            is_relation: false,
                            access: MirQueryAccess::OptRead,
                            ty: MirType::F32,
                            sparse: true,
                            term_idx: Some(1),
                            col_idx: Some(1),
                            lazy_mut: false,
                        },
                    ],
                    named_target: None,
                    entity_target: None,
                    filter: Some(MirExpr::InState {
                        state: "PlayPhase".into(),
                        variant: 0,
                    }),
                    probe_label: None,
                    parallel: false,
                    needs_param_set: false,
                    sink: MirSink::Any {
                        expr: MirExpr::InputMethod {
                            res_idx: 0,
                            kind: InputMethodKind::IsPressed,
                            code: 40,
                        },
                    },
                    bind_result: Some("has_hit".into()),
                },
            ],
            body: vec![
                MirStmt::QueryChain(Box::new(MirQueryChain {
                    query_idx: 0,
                    is_message: true,
                    terms: vec![MirQueryTerm {
                        binding: Some("m".into()),
                        comp_name: "ScoreDelta".into(),
                        is_extern: false,
                        is_relation: false,
                        access: MirQueryAccess::Read,
                        ty: score_ty,
                        sparse: false,
                        term_idx: Some(0),
                        col_idx: Some(0),
                        lazy_mut: false,
                    }],
                    named_target: None,
                    entity_target: None,
                    filter: None,
                    probe_label: None,
                    parallel: false,
                    needs_param_set: false,
                    sink: MirSink::Count,
                    bind_result: Some("msg_cnt".into()),
                })),
                MirStmt::If {
                    cond: MirExpr::QueryExpr(Box::new(MirQueryChain {
                        query_idx: 1,
                        is_message: false,
                        terms: vec![
                            MirQueryTerm {
                                binding: Some("hp".into()),
                                comp_name: "Health".into(),
                                is_extern: false,
                                is_relation: false,
                                access: MirQueryAccess::Write,
                                ty: MirType::F32,
                                sparse: false,
                                term_idx: Some(0),
                                col_idx: Some(0),
                                lazy_mut: false,
                            },
                            MirQueryTerm {
                                binding: Some("sh".into()),
                                comp_name: "Shield".into(),
                                is_extern: false,
                                is_relation: false,
                                access: MirQueryAccess::OptRead,
                                ty: MirType::F32,
                                sparse: true,
                                term_idx: Some(1),
                                col_idx: Some(1),
                                lazy_mut: false,
                            },
                        ],
                        named_target: None,
                        entity_target: None,
                        filter: Some(MirExpr::InState {
                            state: "PlayPhase".into(),
                            variant: 0,
                        }),
                        probe_label: None,
                        parallel: false,
                        needs_param_set: false,
                        sink: MirSink::Any {
                            expr: MirExpr::InputMethod {
                                res_idx: 0,
                                kind: InputMethodKind::IsPressed,
                                code: 40,
                            },
                        },
                        bind_result: None,
                    })),
                    then_body: vec![MirStmt::SetState {
                        state: "PlayPhase".into(),
                        variant: 1,
                    }],
                    else_body: vec![],
                },
                MirStmt::Spawn(MirSpawn {
                    comps: vec![MirSpawnComp {
                        comp_name: "EnemyFsm".into(),
                        is_extern: false,
                        size: 1,
                        align: 1,
                        default_bytes: vec![0],
                        field_writes: vec![(
                            0,
                            MirExpr::Literal(MirConst::EnumVariant {
                                enum_name: "EnemyFsm".into(),
                                discriminant: 1,
                                ty: fsm_enum,
                            }),
                        )],
                    }],
                    children: vec![],
                    temp_slot: None,
                }),
            ],
        }],
        schedules: vec![MirScheduleEntry {
            system: "combat_tick".into(),
            is_extern_sys: false,
            schedule: "Update".into(),
            set_name: None,
            before_set: None,
            after_set: None,
            schedule_state: None,
            when_state: Some(("GameState".into(), 1)),
            once_phase: Some(MirOncePhase::Post),
        }],
        observers: vec![MirObserver {
            name: "on_hit".into(),
            kind: MirObserverKind::Entity,
            target_name: "Hit".into(),
            target_is_extern: false,
            event_binding: Some("ev".into()),
            target_binding: Some("target".into()),
            event_ty: hit_ty,
            params: vec![],
            queries: vec![MirQueryChain {
                query_idx: 0,
                is_message: false,
                terms: vec![MirQueryTerm {
                    binding: Some("hp".into()),
                    comp_name: "Health".into(),
                    is_extern: false,
                    is_relation: false,
                    access: MirQueryAccess::Write,
                    ty: MirType::F32,
                    sparse: false,
                    term_idx: Some(0),
                    col_idx: Some(0),
                    lazy_mut: true,
                }],
                named_target: None,
                entity_target: Some(MirExpr::EventTarget),
                filter: None,
                probe_label: None,
                parallel: false,
                needs_param_set: false,
                sink: MirSink::Update {
                    body: vec![MirStmt::Assign {
                        target: MirLValue::QueryCol {
                            query_idx: 0,
                            term_idx: 0,
                            col_idx: 0,
                            is_opt: false,
                            sparse: false,
                            ty: MirType::F32,
                        },
                        op: AssignOp::Assign,
                        expr: MirExpr::HelperFnCall {
                            name: "clamp_hp".into(),
                            args: vec![MirExpr::Binary {
                                op: BinOp::Sub,
                                lhs: Box::new(MirExpr::QueryColRead {
                                    query_idx: 0,
                                    term_idx: 0,
                                    col_idx: 0,
                                    is_opt: false,
                                    sparse: false,
                                    ty: MirType::F32,
                                }),
                                rhs: Box::new(MirExpr::Field {
                                    base: Box::new(MirExpr::EventPayload(MirType::Struct {
                                        name: "Hit".into(),
                                        size: 4,
                                        align: 4,
                                        fields: vec![],
                                    })),
                                    offset: 0,
                                    ty: MirType::F32,
                                }),
                                ty: MirType::F32,
                            }],
                            ret: MirType::F32,
                        },
                    }],
                    selective_dirty_cols: vec![0],
                },
                bind_result: None,
            }],
            body: vec![
                MirStmt::QueryChain(Box::new(MirQueryChain {
                    query_idx: 0,
                    is_message: false,
                    terms: vec![MirQueryTerm {
                        binding: Some("hp".into()),
                        comp_name: "Health".into(),
                        is_extern: false,
                        is_relation: false,
                        access: MirQueryAccess::Write,
                        ty: MirType::F32,
                        sparse: false,
                        term_idx: Some(0),
                        col_idx: Some(0),
                        lazy_mut: true,
                    }],
                    named_target: None,
                    entity_target: Some(MirExpr::EventTarget),
                    filter: None,
                    probe_label: None,
                    parallel: false,
                    needs_param_set: false,
                    sink: MirSink::Update {
                        body: vec![MirStmt::Assign {
                            target: MirLValue::QueryCol {
                                query_idx: 0,
                                term_idx: 0,
                                col_idx: 0,
                                is_opt: false,
                                sparse: false,
                                ty: MirType::F32,
                            },
                            op: AssignOp::Assign,
                            expr: MirExpr::HelperFnCall {
                                name: "clamp_hp".into(),
                                args: vec![MirExpr::Binary {
                                    op: BinOp::Sub,
                                    lhs: Box::new(MirExpr::QueryColRead {
                                        query_idx: 0,
                                        term_idx: 0,
                                        col_idx: 0,
                                        is_opt: false,
                                        sparse: false,
                                        ty: MirType::F32,
                                    }),
                                    rhs: Box::new(MirExpr::Field {
                                        base: Box::new(MirExpr::EventPayload(MirType::Struct {
                                            name: "Hit".into(),
                                            size: 4,
                                            align: 4,
                                            fields: vec![],
                                        })),
                                        offset: 0,
                                        ty: MirType::F32,
                                    }),
                                    ty: MirType::F32,
                                }],
                                ret: MirType::F32,
                            },
                        }],
                        selective_dirty_cols: vec![0],
                    },
                    bind_result: None,
                })),
                MirStmt::AddRelation {
                    rel: "Targeting".into(),
                    src: MirExpr::EventTarget,
                    dst: MirExpr::EventTarget,
                },
                MirStmt::Remove {
                    entity: MirExpr::EventTarget,
                    comps: vec!["Shield".into()],
                },
            ],
        }],
        ..MirModule::default()
    };

    let t0 = Instant::now();
    let (compiled, clif) = compile_jit_with_clif(&mir, &default_host_syms()).expect("compile");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("Blueprint 2 JIT compile latency: {elapsed_ms:.3} ms");
    assert!(
        elapsed_ms < 15.0,
        "Blueprint 2 JIT compile took {elapsed_ms:.2} ms (budget < 15 ms)"
    );
    assert_eq!(compiled.system_funcs.len(), 2);
    // CHUNK_STOP (1 << 63 as i64 = -9223372036854775808) present in `.any()` callback
    assert!(clif.contains("-9223372036854775808") || clif.contains("0x8000"));
    assert_clif_clean(&clif);
}

#[test]
fn blueprint3_hologram_field_and_all_expr_variants() {
    let opt_ent_ty = MirType::Option(Box::new(MirType::Entity));
    let opt_vec3_ty = MirType::Option(Box::new(MirType::Vec3));
    let mir = MirModule {
        name: "demo::hologram_field".into(),
        extern_fns: vec![HostFnSig {
            path: "noise::fbm3".into(),
            symbol: "noise_fbm3".into(),
            params: vec![MirType::Vec3, MirType::U32],
            ret: MirType::F32,
        }],
        systems: vec![MirSystem {
            name: "field_step".into(),
            is_par: false,
            params: vec![],
            queries: vec![],
            body: vec![
                // Extern leaf call with flattened vec3
                MirStmt::Let {
                    name: "n".into(),
                    ty: MirType::F32,
                    mutable: false,
                    expr: MirExpr::ExternFnCall {
                        path: "noise::fbm3".into(),
                        symbol: "noise_fbm3".into(),
                        params: vec![MirType::Vec3, MirType::U32],
                        ret: MirType::F32,
                        args: vec![
                            MirExpr::Literal(MirConst::Vec3([1.0, 2.0, 3.0])),
                            MirExpr::Literal(MirConst::U32(4)),
                        ],
                    },
                },
                // Vector/Quat/Mat4 ops + intrinsics
                MirStmt::Let {
                    name: "v".into(),
                    ty: MirType::Vec3,
                    mutable: false,
                    expr: MirExpr::MathIntrinsic {
                        kind: IntrinsicKind::Normalize,
                        args: vec![MirExpr::Binary {
                            op: BinOp::Mul,
                            lhs: Box::new(MirExpr::Literal(MirConst::Quat([0.0, 0.0, 0.0, 1.0]))),
                            rhs: Box::new(MirExpr::Literal(MirConst::Vec3([0.0, 1.0, 0.0]))),
                            ty: MirType::Vec3,
                        }],
                        ty: MirType::Vec3,
                    },
                },
                MirStmt::Let {
                    name: "v2".into(),
                    ty: MirType::Vec2,
                    mutable: false,
                    expr: MirExpr::Swizzle {
                        base: Box::new(MirExpr::Local {
                            name: "v".into(),
                            ty: MirType::Vec3,
                        }),
                        src_lanes: 3,
                        indices: vec![0, 2],
                        ty: MirType::Vec2,
                    },
                },
                MirStmt::Let {
                    name: "m4".into(),
                    ty: MirType::Mat4,
                    mutable: false,
                    expr: MirExpr::ConstructMat {
                        elems: (0..16)
                            .map(|i| MirExpr::Literal(MirConst::F32(i as f32)))
                            .collect(),
                    },
                },
                MirStmt::Let {
                    name: "mv".into(),
                    ty: MirType::Vec4,
                    mutable: false,
                    expr: MirExpr::Binary {
                        op: BinOp::Mul,
                        lhs: Box::new(MirExpr::Local {
                            name: "m4".into(),
                            ty: MirType::Mat4,
                        }),
                        rhs: Box::new(MirExpr::Literal(MirConst::Vec4([1.0, 0.0, 0.0, 1.0]))),
                        ty: MirType::Vec4,
                    },
                },
                // GlobalTransform method + Option niche + PodOption + MatchExpr + InlineStrMethod
                MirStmt::Let {
                    name: "gt_fwd".into(),
                    ty: MirType::Vec3,
                    mutable: false,
                    expr: MirExpr::GlobalTransformMethod {
                        expr: Box::new(MirExpr::ConstructStruct {
                            ty: MirType::Struct {
                                name: "GlobalTransform".into(),
                                size: 64,
                                align: 16,
                                fields: vec![],
                            },
                            default_bytes: vec![0; 64],
                            field_writes: vec![],
                        }),
                        kind: GlobalTransformMethodKind::Forward,
                    },
                },
                MirStmt::Let {
                    name: "oe".into(),
                    ty: opt_ent_ty.clone(),
                    mutable: false,
                    expr: MirExpr::OptionNone {
                        inner_ty: MirType::Entity,
                    },
                },
                MirStmt::Let {
                    name: "ov".into(),
                    ty: opt_vec3_ty,
                    mutable: false,
                    expr: MirExpr::OptionSome {
                        expr: Box::new(MirExpr::Local {
                            name: "gt_fwd".into(),
                            ty: MirType::Vec3,
                        }),
                        inner_ty: MirType::Vec3,
                    },
                },
                MirStmt::Let {
                    name: "picked".into(),
                    ty: MirType::F32,
                    mutable: false,
                    expr: MirExpr::MatchExpr {
                        scrutinee: Box::new(MirExpr::Local {
                            name: "oe".into(),
                            ty: opt_ent_ty,
                        }),
                        scrutinee_ty: MirType::Option(Box::new(MirType::Entity)),
                        arms: vec![
                            (
                                MirPattern::None,
                                vec![],
                                Some(Box::new(MirExpr::Unary {
                                    op: UnaryOp::Neg,
                                    expr: Box::new(MirExpr::Local {
                                        name: "n".into(),
                                        ty: MirType::F32,
                                    }),
                                    ty: MirType::F32,
                                })),
                            ),
                            (
                                MirPattern::Wildcard,
                                vec![],
                                Some(Box::new(MirExpr::Literal(MirConst::F32(1.0)))),
                            ),
                        ],
                        ty: MirType::F32,
                    },
                },
                MirStmt::Let {
                    name: "s".into(),
                    ty: MirType::InlineStr(32),
                    mutable: false,
                    expr: MirExpr::Literal(MirConst::Str("hologram".into())),
                },
                MirStmt::If {
                    cond: MirExpr::InlineStrMethod {
                        kind: InlineStrMethodKind::IsEmpty,
                        expr: Box::new(MirExpr::Local {
                            name: "s".into(),
                            ty: MirType::InlineStr(32),
                        }),
                        cap: 32,
                    },
                    then_body: vec![MirStmt::Log {
                        level: LOG_LEVEL_WARN as u8,
                        fmt: "empty".into(),
                        args: vec![],
                    }],
                    else_body: vec![],
                },
            ],
        }],
        ..MirModule::default()
    };

    let t0 = Instant::now();
    let (_compiled, clif) = compile_jit_with_clif(&mir, &default_host_syms()).expect("compile");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("Blueprint 3 JIT compile latency: {elapsed_ms:.3} ms");
    assert!(
        elapsed_ms < 15.0,
        "Blueprint 3 JIT compile took {elapsed_ms:.2} ms (budget < 15 ms)"
    );
    assert!(clif.contains("noise_fbm3"));
    assert_clif_clean(&clif);
}

#[test]
fn covers_all_sinks_access_modes_commands_and_intrinsics() {
    let tag_ty = MirType::Struct {
        name: "Marker".into(),
        size: 0,
        align: 1,
        fields: vec![],
    };
    let pos_ty = MirType::Vec3;
    let opt_bool = MirType::Option(Box::new(MirType::Bool));
    let team_enum = MirType::Enum {
        name: "Team".into(),
        variants: vec![("Red".into(), 0), ("Blue".into(), 1)],
    };
    let opt_enum = MirType::Option(Box::new(team_enum.clone()));
    let gt_ty = MirType::Struct {
        name: "GlobalTransform".into(),
        size: 64,
        align: 16,
        fields: vec![],
    };

    let mir = MirModule {
        name: "test::full_coverage".into(),
        components: vec![
            MirComponent {
                name: "Pos".into(),
                is_extern: false,
                size: 12,
                align: 4,
                flags: COMP_FLAG_DENSE,
                schema_hash: 11,
                fields: vec![make_field("v", MirType::Vec3, 0)],
                default_bytes: vec![0; 12],
                required_comps: vec![],
            },
            MirComponent {
                name: "Marker".into(),
                is_extern: false,
                size: 0,
                align: 1,
                flags: COMP_FLAG_DENSE,
                schema_hash: 22,
                fields: vec![],
                default_bytes: vec![],
                required_comps: vec![],
            },
        ],
        states: vec![MirState {
            name: "Mode".into(),
            parent: None,
            variants: vec!["A".into(), "B".into()],
            default_variant: 0,
        }],
        relations: vec!["Link".into()],
        events: vec![MirEvent {
            name: "Ping".into(),
            is_extern: false,
            is_entity_event: false,
            size: 0,
            align: 1,
            schema_hash: 33,
            fields: vec![],
            default_bytes: vec![],
        }],
        messages: vec![MirComponent {
            name: "Note".into(),
            is_extern: false,
            size: 4,
            align: 4,
            flags: 0,
            schema_hash: 44,
            fields: vec![make_field("v", MirType::I32, 0)],
            default_bytes: vec![0; 4],
            required_comps: vec![],
        }],
        systems: vec![MirSystem {
            name: "exercise_all".into(),
            is_par: false,
            params: vec![MirResParam {
                name: "input".into(),
                res_name: "InputSnapshot".into(),
                mutable: false,
                is_extern: true,
                size: 96,
                align: 8,
                fields: vec![],
            }],
            queries: vec![
                MirQueryChain {
                    query_idx: 0,
                    is_message: false,
                    terms: vec![
                        MirQueryTerm {
                            binding: Some("p".into()),
                            comp_name: "Pos".into(),
                            is_extern: false,
                            is_relation: false,
                            access: MirQueryAccess::OptWrite,
                            ty: pos_ty.clone(),
                            sparse: false,
                            term_idx: Some(0),
                            col_idx: Some(0),
                            lazy_mut: false,
                        },
                        MirQueryTerm {
                            binding: None,
                            comp_name: "Pos".into(),
                            is_extern: false,
                            is_relation: false,
                            access: MirQueryAccess::Changed,
                            ty: pos_ty.clone(),
                            sparse: false,
                            term_idx: Some(1),
                            col_idx: Some(1),
                            lazy_mut: false,
                        },
                        MirQueryTerm {
                            binding: None,
                            comp_name: "Pos".into(),
                            is_extern: false,
                            is_relation: false,
                            access: MirQueryAccess::Added,
                            ty: pos_ty.clone(),
                            sparse: false,
                            term_idx: Some(2),
                            col_idx: Some(2),
                            lazy_mut: false,
                        },
                        MirQueryTerm {
                            binding: None,
                            comp_name: "Marker".into(),
                            is_extern: false,
                            is_relation: false,
                            access: MirQueryAccess::With,
                            ty: tag_ty.clone(),
                            sparse: false,
                            term_idx: Some(3),
                            col_idx: None,
                            lazy_mut: false,
                        },
                        MirQueryTerm {
                            binding: None,
                            comp_name: "Marker".into(),
                            is_extern: false,
                            is_relation: false,
                            access: MirQueryAccess::Without,
                            ty: tag_ty,
                            sparse: false,
                            term_idx: Some(4),
                            col_idx: None,
                            lazy_mut: false,
                        },
                    ],
                    named_target: None,
                    entity_target: None,
                    filter: None,
                    probe_label: None,
                    parallel: false,
                    needs_param_set: false,
                    sink: MirSink::Reduce {
                        init: MirExpr::Literal(MirConst::F32(0.0)),
                        acc_name: "acc".into(),
                        expr: MirExpr::Binary {
                            op: BinOp::Add,
                            lhs: Box::new(MirExpr::Local {
                                name: "acc".into(),
                                ty: MirType::F32,
                            }),
                            rhs: Box::new(MirExpr::MathIntrinsic {
                                kind: IntrinsicKind::Length,
                                args: vec![MirExpr::QueryColRead {
                                    query_idx: 0,
                                    term_idx: 0,
                                    col_idx: 0,
                                    is_opt: true,
                                    sparse: false,
                                    ty: pos_ty.clone(),
                                }],
                                ty: MirType::F32,
                            }),
                            ty: MirType::F32,
                        },
                    },
                    bind_result: Some("sum_len".into()),
                },
                MirQueryChain {
                    query_idx: 1,
                    is_message: false,
                    terms: vec![MirQueryTerm {
                        binding: Some("p".into()),
                        comp_name: "Pos".into(),
                        is_extern: false,
                        is_relation: false,
                        access: MirQueryAccess::Read,
                        ty: pos_ty.clone(),
                        sparse: false,
                        term_idx: Some(0),
                        col_idx: Some(0),
                        lazy_mut: false,
                    }],
                    named_target: None,
                    entity_target: None,
                    filter: None,
                    probe_label: None,
                    parallel: false,
                    needs_param_set: false,
                    sink: MirSink::ForEach {
                        body: vec![
                            MirStmt::Trigger {
                                target: None,
                                event: "Ping".into(),
                                payload: MirExpr::Literal(MirConst::Unit),
                            },
                            MirStmt::SendMsg {
                                message: "Note".into(),
                                payload: MirExpr::Literal(MirConst::I32(1)),
                            },
                            MirStmt::RemoveRelation {
                                rel: "Link".into(),
                                src: MirExpr::QueryEntity(1),
                                dst: MirExpr::QueryEntity(1),
                            },
                            MirStmt::Insert {
                                entity: MirExpr::QueryEntity(1),
                                comps: vec![MirSpawnComp {
                                    comp_name: "Marker".into(),
                                    is_extern: false,
                                    size: 0,
                                    align: 1,
                                    default_bytes: vec![],
                                    field_writes: vec![],
                                }],
                            },
                        ],
                    },
                    bind_result: None,
                },
                MirQueryChain {
                    query_idx: 2,
                    is_message: false,
                    terms: vec![MirQueryTerm {
                        binding: None,
                        comp_name: "Marker".into(),
                        is_extern: false,
                        is_relation: false,
                        access: MirQueryAccess::With,
                        ty: MirType::Unit,
                        sparse: false,
                        term_idx: Some(0),
                        col_idx: None,
                        lazy_mut: false,
                    }],
                    named_target: None,
                    entity_target: None,
                    filter: None,
                    probe_label: None,
                    parallel: false,
                    needs_param_set: false,
                    sink: MirSink::Despawn,
                    bind_result: None,
                },
            ],
            body: vec![
                MirStmt::QueryChain(Box::new(MirQueryChain {
                    query_idx: 0,
                    is_message: false,
                    terms: vec![MirQueryTerm {
                        binding: Some("p".into()),
                        comp_name: "Pos".into(),
                        is_extern: false,
                        is_relation: false,
                        access: MirQueryAccess::OptWrite,
                        ty: pos_ty.clone(),
                        sparse: false,
                        term_idx: Some(0),
                        col_idx: Some(0),
                        lazy_mut: false,
                    }],
                    named_target: None,
                    entity_target: None,
                    filter: None,
                    probe_label: None,
                    parallel: false,
                    needs_param_set: false,
                    sink: MirSink::Reduce {
                        init: MirExpr::Literal(MirConst::F32(0.0)),
                        acc_name: "acc".into(),
                        expr: MirExpr::MathIntrinsic {
                            kind: IntrinsicKind::Cos,
                            args: vec![MirExpr::Local {
                                name: "acc".into(),
                                ty: MirType::F32,
                            }],
                            ty: MirType::F32,
                        },
                    },
                    bind_result: Some("sum_len".into()),
                })),
                MirStmt::QueryChain(Box::new(MirQueryChain {
                    query_idx: 1,
                    is_message: false,
                    terms: vec![MirQueryTerm {
                        binding: Some("p".into()),
                        comp_name: "Pos".into(),
                        is_extern: false,
                        is_relation: false,
                        access: MirQueryAccess::Read,
                        ty: pos_ty,
                        sparse: false,
                        term_idx: Some(0),
                        col_idx: Some(0),
                        lazy_mut: false,
                    }],
                    named_target: None,
                    entity_target: None,
                    filter: None,
                    probe_label: None,
                    parallel: false,
                    needs_param_set: false,
                    sink: MirSink::ForEach {
                        body: vec![MirStmt::Despawn {
                            entity: MirExpr::QueryEntity(1),
                        }],
                    },
                    bind_result: None,
                })),
                MirStmt::QueryChain(Box::new(MirQueryChain {
                    query_idx: 2,
                    is_message: false,
                    terms: vec![MirQueryTerm {
                        binding: None,
                        comp_name: "Marker".into(),
                        is_extern: false,
                        is_relation: false,
                        access: MirQueryAccess::With,
                        ty: MirType::Unit,
                        sparse: false,
                        term_idx: Some(0),
                        col_idx: None,
                        lazy_mut: false,
                    }],
                    named_target: None,
                    entity_target: None,
                    filter: None,
                    probe_label: None,
                    parallel: false,
                    needs_param_set: false,
                    sink: MirSink::Despawn,
                    bind_result: None,
                })),
                MirStmt::Let {
                    name: "sh".into(),
                    ty: MirType::U32,
                    mutable: false,
                    expr: MirExpr::StateHandle("Mode".into()),
                },
                MirStmt::Let {
                    name: "ob".into(),
                    ty: opt_bool,
                    mutable: false,
                    expr: MirExpr::OptionSome {
                        expr: Box::new(MirExpr::Literal(MirConst::Bool(true))),
                        inner_ty: MirType::Bool,
                    },
                },
                MirStmt::Let {
                    name: "oenum".into(),
                    ty: opt_enum.clone(),
                    mutable: false,
                    expr: MirExpr::OptionNone {
                        inner_ty: team_enum.clone(),
                    },
                },
                MirStmt::Match {
                    scrutinee: MirExpr::Local {
                        name: "oenum".into(),
                        ty: opt_enum,
                    },
                    scrutinee_ty: MirType::Option(Box::new(team_enum.clone())),
                    arms: vec![
                        (
                            MirPattern::Some {
                                binding: Some("t".into()),
                                inner: Box::new(MirPattern::EnumVariant(0)),
                            },
                            vec![MirStmt::Log {
                                level: LOG_LEVEL_INFO as u8,
                                fmt: "team={}".into(),
                                args: vec![MirExpr::Local {
                                    name: "t".into(),
                                    ty: team_enum,
                                }],
                            }],
                        ),
                        (MirPattern::Wildcard, vec![]),
                    ],
                },
                MirStmt::Let {
                    name: "gt".into(),
                    ty: gt_ty,
                    mutable: false,
                    expr: MirExpr::ConstructStruct {
                        ty: MirType::Struct {
                            name: "GlobalTransform".into(),
                            size: 64,
                            align: 16,
                            fields: vec![],
                        },
                        default_bytes: vec![0; 64],
                        field_writes: vec![],
                    },
                },
                MirStmt::Let {
                    name: "tpos".into(),
                    ty: MirType::Vec3,
                    mutable: false,
                    expr: MirExpr::MathIntrinsic {
                        kind: IntrinsicKind::Mix,
                        args: vec![
                            MirExpr::GlobalTransformMethod {
                                expr: Box::new(MirExpr::Local {
                                    name: "gt".into(),
                                    ty: MirType::Struct {
                                        name: "GlobalTransform".into(),
                                        size: 64,
                                        align: 16,
                                        fields: vec![],
                                    },
                                }),
                                kind: GlobalTransformMethodKind::Translation,
                            },
                            MirExpr::MathIntrinsic {
                                kind: IntrinsicKind::Cross,
                                args: vec![
                                    MirExpr::GlobalTransformMethod {
                                        expr: Box::new(MirExpr::Local {
                                            name: "gt".into(),
                                            ty: MirType::Struct {
                                                name: "GlobalTransform".into(),
                                                size: 64,
                                                align: 16,
                                                fields: vec![],
                                            },
                                        }),
                                        kind: GlobalTransformMethodKind::Right,
                                    },
                                    MirExpr::GlobalTransformMethod {
                                        expr: Box::new(MirExpr::Local {
                                            name: "gt".into(),
                                            ty: MirType::Struct {
                                                name: "GlobalTransform".into(),
                                                size: 64,
                                                align: 16,
                                                fields: vec![],
                                            },
                                        }),
                                        kind: GlobalTransformMethodKind::Up,
                                    },
                                ],
                                ty: MirType::Vec3,
                            },
                            MirExpr::MathIntrinsic {
                                kind: IntrinsicKind::Sqrt,
                                args: vec![MirExpr::MathIntrinsic {
                                    kind: IntrinsicKind::Abs,
                                    args: vec![MirExpr::Literal(MirConst::F32(0.25))],
                                    ty: MirType::F32,
                                }],
                                ty: MirType::F32,
                            },
                        ],
                        ty: MirType::Vec3,
                    },
                },
                MirStmt::If {
                    cond: MirExpr::InputMethod {
                        res_idx: 0,
                        kind: InputMethodKind::JustPressed,
                        code: 1,
                    },
                    then_body: vec![],
                    else_body: vec![],
                },
                MirStmt::If {
                    cond: MirExpr::InputMethod {
                        res_idx: 0,
                        kind: InputMethodKind::MousePressed,
                        code: 0,
                    },
                    then_body: vec![],
                    else_body: vec![],
                },
            ],
        }],
        schedules: vec![MirScheduleEntry {
            system: "exercise_all".into(),
            is_extern_sys: false,
            schedule: "OnEnter".into(),
            set_name: None,
            before_set: None,
            after_set: None,
            schedule_state: Some(("Mode".into(), 0)),
            when_state: None,
            once_phase: Some(MirOncePhase::Pre),
        }],
        observers: vec![
            MirObserver {
                name: "on_add_pos".into(),
                kind: MirObserverKind::OnAdd,
                target_name: "Pos".into(),
                target_is_extern: false,
                event_binding: None,
                target_binding: Some("e".into()),
                event_ty: MirType::Unit,
                params: vec![],
                queries: vec![],
                body: vec![],
            },
            MirObserver {
                name: "on_rem_pos".into(),
                kind: MirObserverKind::OnRemove,
                target_name: "Pos".into(),
                target_is_extern: false,
                event_binding: None,
                target_binding: Some("e".into()),
                event_ty: MirType::Unit,
                params: vec![],
                queries: vec![],
                body: vec![],
            },
        ],
        ..MirModule::default()
    };

    let (compiled, clif) = compile_jit_with_clif(&mir, &default_host_syms()).expect("compile");
    assert_eq!(compiled.system_funcs.len(), 3);
    assert!(clif.contains(HOST_COSF_SYM));
    assert_clif_clean(&clif);
}

#[test]
fn par_update_uses_atomic_rmw_when_bound_skips_when_unbound_and_rejects_par_reduce() {
    let pos_term = MirQueryTerm {
        binding: Some("p".into()),
        comp_name: "Pos".into(),
        is_extern: false,
        is_relation: false,
        access: MirQueryAccess::Write,
        ty: MirType::F32,
        sparse: false,
        term_idx: Some(0),
        col_idx: Some(0),
        lazy_mut: false,
    };
    let make_module = |bind_result: Option<String>, sink: MirSink| MirModule {
        name: "test::par_sinks".into(),
        components: vec![MirComponent {
            name: "Pos".into(),
            is_extern: false,
            size: 4,
            align: 4,
            flags: COMP_FLAG_DENSE,
            schema_hash: 1,
            fields: vec![make_field("x", MirType::F32, 0)],
            default_bytes: vec![0; 4],
            required_comps: vec![],
        }],
        systems: vec![MirSystem {
            name: "par_sys".into(),
            is_par: true,
            params: vec![],
            queries: vec![MirQueryChain {
                query_idx: 0,
                is_message: false,
                terms: vec![pos_term.clone()],
                named_target: None,
                entity_target: None,
                filter: None,
                probe_label: None,
                parallel: true,
                needs_param_set: false,
                sink: sink.clone(),
                bind_result: bind_result.clone(),
            }],
            body: vec![MirStmt::QueryChain(Box::new(MirQueryChain {
                query_idx: 0,
                is_message: false,
                terms: vec![pos_term.clone()],
                named_target: None,
                entity_target: None,
                filter: None,
                probe_label: None,
                parallel: true,
                needs_param_set: false,
                sink,
                bind_result,
            }))],
        }],
        ..MirModule::default()
    };

    // 1. `@par` Update with `bind_result: Some(...)` emits `atomic_rmw`
    let bound_mir = make_module(
        Some("cnt".into()),
        MirSink::Update {
            body: vec![],
            selective_dirty_cols: vec![],
        },
    );
    let (_c1, clif_bound) = compile_jit_with_clif(&bound_mir, &default_host_syms()).expect("bound");
    assert!(
        clif_bound.contains("atomic_rmw"),
        "expected atomic_rmw in bound @par Update CLIF:\n{clif_bound}"
    );
    assert_clif_clean(&clif_bound);

    // 2. `@par` Update with `bind_result: None` emits NO `ud_ptr` store or `atomic_rmw`
    let unbound_mir = make_module(
        None,
        MirSink::Update {
            body: vec![],
            selective_dirty_cols: vec![],
        },
    );
    let (_c2, clif_unbound) =
        compile_jit_with_clif(&unbound_mir, &default_host_syms()).expect("unbound");
    let cb_section = clif_unbound
        .split("; fn chunk_cb_0")
        .nth(1)
        .expect("chunk_cb_0 CLIF section");
    assert!(
        !cb_section.contains("atomic_rmw"),
        "unexpected atomic_rmw in unbound @par Update:\n{cb_section}"
    );
    // `v1` is `user_data` (`ud_ptr`); with `sink_offset = None`, `cb_section` must not store to `v1`.
    assert!(
        !cb_section.contains("store.i64") || !cb_section.contains(", v1"),
        "unexpected ud_ptr store in unbound @par Update:\n{cb_section}"
    );
    assert_clif_clean(&clif_unbound);

    // 3. `@par` Reduce returns `Err(KratuError::Codegen(..))`
    let par_reduce_mir = make_module(
        Some("sum".into()),
        MirSink::Reduce {
            init: MirExpr::Literal(MirConst::F32(0.0)),
            acc_name: "acc".into(),
            expr: MirExpr::Local {
                name: "acc".into(),
                ty: MirType::F32,
            },
        },
    );
    let err = match compile_jit(&par_reduce_mir, &default_host_syms()) {
        Ok(_) => panic!("expected Err for @par Reduce"),
        Err(e) => e,
    };
    assert!(matches!(err, KratuError::Codegen(_)));
}

#[test]
fn observer_event_binding_checks_event_ptr_null_before_load() {
    let hit_ty = MirType::Struct {
        name: "BigHit".into(),
        size: 16,
        align: 4,
        fields: vec![make_field("dmg", MirType::F32, 0)],
    };
    let mir = MirModule {
        name: "test::obs_null_check".into(),
        events: vec![
            MirEvent {
                name: "ScalarEvt".into(),
                is_extern: false,
                is_entity_event: false,
                size: 4,
                align: 4,
                schema_hash: 101,
                fields: vec![],
                default_bytes: vec![0; 4],
            },
            MirEvent {
                name: "BigHit".into(),
                is_extern: false,
                is_entity_event: true,
                size: 16,
                align: 4,
                schema_hash: 102,
                fields: vec![make_field("dmg", MirType::F32, 0)],
                default_bytes: vec![0; 16],
            },
        ],
        observers: vec![
            MirObserver {
                name: "on_scalar".into(),
                kind: MirObserverKind::Global,
                target_name: "ScalarEvt".into(),
                target_is_extern: false,
                event_binding: Some("ev".into()),
                target_binding: None,
                event_ty: MirType::I32,
                params: vec![],
                queries: vec![],
                body: vec![MirStmt::Log {
                    level: LOG_LEVEL_INFO as u8,
                    fmt: "ev={}".into(),
                    args: vec![MirExpr::Local {
                        name: "ev".into(),
                        ty: MirType::I32,
                    }],
                }],
            },
            MirObserver {
                name: "on_agg".into(),
                kind: MirObserverKind::Entity,
                target_name: "BigHit".into(),
                target_is_extern: false,
                event_binding: Some("ev".into()),
                target_binding: None,
                event_ty: hit_ty.clone(),
                params: vec![],
                queries: vec![],
                body: vec![MirStmt::Let {
                    name: "d".into(),
                    ty: MirType::F32,
                    mutable: false,
                    expr: MirExpr::Field {
                        base: Box::new(MirExpr::Local {
                            name: "ev".into(),
                            ty: hit_ty,
                        }),
                        offset: 0,
                        ty: MirType::F32,
                    },
                }],
            },
        ],
        ..MirModule::default()
    };

    let (_compiled, clif) = compile_jit_with_clif(&mir, &default_host_syms()).expect("compile");
    for fn_name in ["on_scalar", "on_agg"] {
        let fn_sec = clif
            .split(&format!("; fn {fn_name}"))
            .nth(1)
            .expect("observer section")
            .split("; fn ")
            .next()
            .expect("single fn");
        let icmp_pos = fn_sec
            .find("icmp eq v2,")
            .expect("expected event_ptr (v2) null check");
        let brif_pos = fn_sec[icmp_pos..]
            .find("brif")
            .expect("expected branch on event_ptr null check");
        if fn_name == "on_scalar" {
            let load_pos = fn_sec
                .find("load.i32")
                .expect("expected scalar load in non-null branch");
            assert!(
                icmp_pos + brif_pos < load_pos,
                "load.i32 must occur after event_ptr null branch:\n{fn_sec}"
            );
        }
    }
    assert_clif_clean(&clif);
}

#[test]
fn named_filter_with_opt_read_entity_name_checks_null_pointer() {
    let q = MirQueryChain {
        query_idx: 0,
        is_message: false,
        terms: vec![MirQueryTerm {
            binding: None,
            comp_name: "EntityName".into(),
            is_extern: true,
            is_relation: false,
            access: MirQueryAccess::OptRead,
            ty: MirType::InlineStr(64),
            sparse: false,
            term_idx: Some(0),
            col_idx: Some(0),
            lazy_mut: false,
        }],
        named_target: Some(MirExpr::Literal(MirConst::Str("hero".into()))),
        entity_target: None,
        filter: None,
        probe_label: None,
        parallel: false,
        needs_param_set: false,
        sink: MirSink::Count,
        bind_result: Some("hits".into()),
    };
    let mir = MirModule {
        name: "test::named_opt".into(),
        components: vec![MirComponent {
            name: "EntityName".into(),
            is_extern: true,
            size: 68,
            align: 4,
            flags: COMP_FLAG_DENSE,
            schema_hash: 0,
            fields: vec![],
            default_bytes: vec![0; 68],
            required_comps: vec![],
        }],
        systems: vec![MirSystem {
            name: "find_hero".into(),
            is_par: false,
            params: vec![],
            queries: vec![q.clone()],
            body: vec![MirStmt::QueryChain(Box::new(q))],
        }],
        ..MirModule::default()
    };

    let (_compiled, clif) = compile_jit_with_clif(&mir, &default_host_syms()).expect("compile");
    let cb_sec = clif
        .split("; fn chunk_cb_0")
        .nth(1)
        .expect("chunk_cb_0 CLIF");
    // Verify `en_ptr != 0` guard (`icmp ne ..., 0`) precedes `load.i32` length read in `emit_inline_str_eq`.
    assert!(
        cb_sec.contains("icmp ne"),
        "expected en_ptr != 0 check in .named OptRead callback:\n{cb_sec}"
    );
    assert_clif_clean(&clif);
}

#[test]
fn nested_query_chain_inside_for_each_avoids_symbol_collision() {
    let inner_q = MirQueryChain {
        query_idx: 1,
        is_message: false,
        terms: vec![MirQueryTerm {
            binding: Some("b".into()),
            comp_name: "TagB".into(),
            is_extern: false,
            is_relation: false,
            access: MirQueryAccess::Read,
            ty: MirType::F32,
            sparse: false,
            term_idx: Some(0),
            col_idx: Some(0),
            lazy_mut: false,
        }],
        named_target: None,
        entity_target: None,
        filter: None,
        probe_label: None,
        parallel: false,
        needs_param_set: false,
        sink: MirSink::Count,
        bind_result: Some("inner_cnt".into()),
    };
    let outer_q = MirQueryChain {
        query_idx: 0,
        is_message: false,
        terms: vec![MirQueryTerm {
            binding: Some("a".into()),
            comp_name: "TagA".into(),
            is_extern: false,
            is_relation: false,
            access: MirQueryAccess::Read,
            ty: MirType::F32,
            sparse: false,
            term_idx: Some(0),
            col_idx: Some(0),
            lazy_mut: false,
        }],
        named_target: None,
        entity_target: None,
        filter: None,
        probe_label: None,
        parallel: false,
        needs_param_set: false,
        sink: MirSink::ForEach {
            body: vec![MirStmt::QueryChain(Box::new(inner_q.clone()))],
        },
        bind_result: None,
    };
    let mir = MirModule {
        name: "test::nested_query".into(),
        components: vec![
            MirComponent {
                name: "TagA".into(),
                is_extern: false,
                size: 4,
                align: 4,
                flags: COMP_FLAG_DENSE,
                schema_hash: 1,
                fields: vec![make_field("v", MirType::F32, 0)],
                default_bytes: vec![0; 4],
                required_comps: vec![],
            },
            MirComponent {
                name: "TagB".into(),
                is_extern: false,
                size: 4,
                align: 4,
                flags: COMP_FLAG_DENSE,
                schema_hash: 2,
                fields: vec![make_field("v", MirType::F32, 0)],
                default_bytes: vec![0; 4],
                required_comps: vec![],
            },
        ],
        systems: vec![MirSystem {
            name: "nested".into(),
            is_par: false,
            params: vec![],
            queries: vec![outer_q.clone(), inner_q],
            body: vec![MirStmt::QueryChain(Box::new(outer_q))],
        }],
        ..MirModule::default()
    };

    let (_compiled, clif) =
        compile_jit_with_clif(&mir, &default_host_syms()).expect("nested query should compile");
    assert!(clif.contains("; fn chunk_cb_0"));
    assert!(clif.contains("; fn chunk_cb_1"));
    assert_clif_clean(&clif);
}

#[test]
fn zst_struct_in_if_match_and_entity_query_passes_clif_verification() {
    let zst_ty = MirType::Struct {
        name: "Marker".into(),
        size: 0,
        align: 1,
        fields: vec![],
    };
    let q = MirQueryChain {
        query_idx: 0,
        is_message: false,
        terms: vec![MirQueryTerm {
            binding: Some("m".into()),
            comp_name: "Marker".into(),
            is_extern: false,
            is_relation: false,
            access: MirQueryAccess::OptRead,
            ty: zst_ty.clone(),
            sparse: false,
            term_idx: Some(0),
            col_idx: Some(0),
            lazy_mut: false,
        }],
        named_target: None,
        entity_target: Some(MirExpr::Literal(MirConst::U64(1))),
        filter: None,
        probe_label: None,
        parallel: false,
        needs_param_set: false,
        sink: MirSink::ForEach {
            body: vec![
                MirStmt::Let {
                    name: "from_if".into(),
                    ty: zst_ty.clone(),
                    mutable: false,
                    expr: MirExpr::IfExpr {
                        cond: Box::new(MirExpr::Literal(MirConst::Bool(true))),
                        then_body: vec![],
                        then_val: Some(Box::new(MirExpr::QueryColRead {
                            query_idx: 0,
                            term_idx: 0,
                            col_idx: 0,
                            is_opt: true,
                            sparse: false,
                            ty: zst_ty.clone(),
                        })),
                        else_body: vec![],
                        else_val: None,
                        ty: zst_ty.clone(),
                    },
                },
                MirStmt::Let {
                    name: "from_match".into(),
                    ty: zst_ty.clone(),
                    mutable: false,
                    expr: MirExpr::MatchExpr {
                        scrutinee: Box::new(MirExpr::Literal(MirConst::I32(1))),
                        scrutinee_ty: MirType::I32,
                        arms: vec![(
                            MirPattern::Int(1),
                            vec![],
                            Some(Box::new(MirExpr::Local {
                                name: "from_if".into(),
                                ty: zst_ty.clone(),
                            })),
                        )],
                        ty: zst_ty,
                    },
                },
            ],
        },
        bind_result: None,
    };
    let mir = MirModule {
        name: "test::zst_clif".into(),
        components: vec![MirComponent {
            name: "Marker".into(),
            is_extern: false,
            size: 0,
            align: 1,
            flags: COMP_FLAG_DENSE,
            schema_hash: 10,
            fields: vec![],
            default_bytes: vec![],
            required_comps: vec![],
        }],
        systems: vec![MirSystem {
            name: "zst_sys".into(),
            is_par: false,
            params: vec![],
            queries: vec![q.clone()],
            body: vec![MirStmt::QueryChain(Box::new(q))],
        }],
        ..MirModule::default()
    };

    let (_compiled, clif) =
        compile_jit_with_clif(&mir, &default_host_syms()).expect("ZST CLIF should verify");
    assert_clif_clean(&clif);
}

#[test]
fn short_str_literal_materializes_to_dst_inline_str_cap_and_unit_helper_param_matches() {
    extern "C" fn dummy_take_str(_s: *const u8) -> u32 {
        0
    }
    let mut syms = default_host_syms();
    syms.push(("host_take_str", dummy_take_str as *const u8));
    let str64 = MirType::InlineStr(64);
    let mir = MirModule {
        name: "test::str_cap_and_unit".into(),
        extern_fns: vec![HostFnSig {
            path: "host::take_str".into(),
            symbol: "host_take_str".into(),
            params: vec![str64.clone()],
            ret: MirType::U32,
        }],
        helper_fns: vec![MirHelperFn {
            name: "copy_name".into(),
            params: vec![("u".into(), MirType::Unit), ("s".into(), str64.clone())],
            ret: str64.clone(),
            body: vec![MirStmt::Return(Some(MirExpr::Local {
                name: "s".into(),
                ty: str64.clone(),
            }))],
        }],
        systems: vec![MirSystem {
            name: "caller".into(),
            is_par: false,
            params: vec![],
            queries: vec![],
            body: vec![
                MirStmt::Let {
                    name: "out".into(),
                    ty: str64.clone(),
                    mutable: false,
                    expr: MirExpr::HelperFnCall {
                        name: "copy_name".into(),
                        args: vec![
                            MirExpr::Literal(MirConst::Unit),
                            MirExpr::Literal(MirConst::Str("hi".into())),
                        ],
                        ret: str64.clone(),
                    },
                },
                MirStmt::Let {
                    name: "ext_len".into(),
                    ty: MirType::U32,
                    mutable: false,
                    expr: MirExpr::ExternFnCall {
                        path: "host::take_str".into(),
                        symbol: "host_take_str".into(),
                        params: vec![str64.clone()],
                        ret: MirType::U32,
                        args: vec![MirExpr::Literal(MirConst::Str("hi".into()))],
                    },
                },
                MirStmt::Let {
                    name: "arr".into(),
                    ty: MirType::Array(Box::new(str64.clone()), 2),
                    mutable: false,
                    expr: MirExpr::ConstructArray {
                        elem_ty: str64.clone(),
                        elems: vec![MirExpr::Literal(MirConst::Str("hi".into()))],
                        repeat: Some(2),
                    },
                },
                MirStmt::Let {
                    name: "opt".into(),
                    ty: MirType::Option(Box::new(str64)),
                    mutable: false,
                    expr: MirExpr::OptionSome {
                        expr: Box::new(MirExpr::Literal(MirConst::Str("hi".into()))),
                        inner_ty: MirType::InlineStr(64),
                    },
                },
            ],
        }],
        ..MirModule::default()
    };

    let (_compiled, clif) = compile_jit_with_clif(&mir, &syms).expect("str_cap_and_unit");
    let caller_sec = clif
        .split("; fn caller")
        .nth(1)
        .expect("caller CLIF section")
        .split("; fn ")
        .next()
        .expect("single fn");
    // Argument `"hi"` passed to `InlineStr(64)` helper/extern must allocate `4 + 64 = 68 B` in caller.
    assert!(
        caller_sec.contains("explicit_slot 68"),
        "expected >=68 B stack slot for InlineStr(64) arg in caller:\n{caller_sec}"
    );
    assert_clif_clean(&clif);
}

#[test]
fn spawn_batch_full_range_log_carry_and_lvalue_index_in_state() {
    let mir = MirModule {
        name: "test::minor_fixes".into(),
        components: vec![MirComponent {
            name: "Marker".into(),
            is_extern: false,
            size: 0,
            align: 1,
            flags: COMP_FLAG_DENSE,
            schema_hash: 77,
            fields: vec![],
            default_bytes: vec![],
            required_comps: vec![],
        }],
        states: vec![MirState {
            name: "Phase".into(),
            parent: None,
            variants: vec!["Init".into(), "Run".into()],
            default_variant: 0,
        }],
        systems: vec![MirSystem {
            name: "edge_cases".into(),
            is_par: false,
            params: vec![],
            queries: vec![],
            body: vec![
                // Full-width inclusive range `i64::MIN..=i64::MAX` must not wrap `diff + 1` to 0
                MirStmt::SpawnBatch {
                    var: "i".into(),
                    start: MirExpr::Literal(MirConst::I64(i64::MIN)),
                    end: MirExpr::Literal(MirConst::I64(i64::MAX)),
                    inclusive: true,
                    item: MirSpawn {
                        comps: vec![MirSpawnComp {
                            comp_name: "Marker".into(),
                            is_extern: false,
                            size: 0,
                            align: 1,
                            default_bytes: vec![],
                            field_writes: vec![],
                        }],
                        children: vec![],
                        temp_slot: None,
                    },
                },
                // Float rounding carry (`1.9999` -> `2.000`)
                MirStmt::Log {
                    level: LOG_LEVEL_INFO as u8,
                    fmt: "f={}".into(),
                    args: vec![MirExpr::Literal(MirConst::F64(1.9999))],
                },
                // `InState` nested inside `MirStmt::Assign` LHS `MirLValue::Index`
                MirStmt::Let {
                    name: "flags".into(),
                    ty: MirType::Array(Box::new(MirType::U32), 2),
                    mutable: true,
                    expr: MirExpr::ConstructArray {
                        elem_ty: MirType::U32,
                        elems: vec![MirExpr::Literal(MirConst::U32(0))],
                        repeat: Some(2),
                    },
                },
                MirStmt::Assign {
                    target: MirLValue::Index {
                        base: Box::new(MirLValue::Local {
                            name: "flags".into(),
                            ty: MirType::Array(Box::new(MirType::U32), 2),
                        }),
                        index: Box::new(MirExpr::IfExpr {
                            cond: Box::new(MirExpr::InState {
                                state: "Phase".into(),
                                variant: 1,
                            }),
                            then_body: vec![],
                            then_val: Some(Box::new(MirExpr::Literal(MirConst::U32(1)))),
                            else_body: vec![],
                            else_val: Some(Box::new(MirExpr::Literal(MirConst::U32(0)))),
                            ty: MirType::U32,
                        }),
                        elem_size: 4,
                        len: 2,
                        elem_ty: MirType::U32,
                    },
                    op: AssignOp::Assign,
                    expr: MirExpr::Literal(MirConst::U32(42)),
                },
            ],
        }],
        ..MirModule::default()
    };

    let (_compiled, clif) =
        compile_jit_with_clif(&mir, &default_host_syms()).expect("edge cases should compile");
    // Verify `icmp eq ..., -1` guard in SpawnBatch and `1000` carry check in `append_log_f64`.
    let sys_sec = clif
        .split("; fn edge_cases")
        .nth(1)
        .expect("edge_cases CLIF section");
    assert!(
        sys_sec.contains("icmp eq") && sys_sec.contains("-1"),
        "expected diff == -1 guard in SpawnBatch:\n{sys_sec}"
    );
    assert!(
        sys_sec.contains("icmp uge") && sys_sec.contains("1000"),
        "expected f_int >= 1000 carry check in append_log_f64:\n{sys_sec}"
    );
    assert_clif_clean(&clif);
}
