#![forbid(unsafe_code)]
//! Integration tests for Kratu -> WebAssembly 2.0 (`compile_wasm`) binary emission.

mod common;

use std::path::PathBuf;

use kratu::{analyze, compile_wasm, parse};

fn read_uleb128(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut res = 0u64;
    let mut shift = 0u32;
    loop {
        let b = bytes[*pos];
        *pos += 1;
        res |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return res;
        }
        shift += 7;
    }
}

fn read_str(bytes: &[u8], pos: &mut usize) -> String {
    let len = read_uleb128(bytes, pos) as usize;
    let s = std::str::from_utf8(&bytes[*pos..*pos + len]).expect("utf8 name");
    *pos += len;
    s.to_owned()
}

fn parse_wasm_sections(wasm: &[u8]) -> (Vec<u8>, Vec<String>, bool, bool) {
    assert!(wasm.len() >= 8);
    assert_eq!(&wasm[..8], b"\0asm\x01\0\0\0", "valid WASM magic/version");

    let mut pos = 8usize;
    let mut sec_ids = Vec::new();
    let mut exports = Vec::new();
    let mut has_dylink = false;
    let mut non_empty_code = false;

    while pos < wasm.len() {
        let sec_id = wasm[pos];
        pos += 1;
        let sec_len = read_uleb128(wasm, &mut pos) as usize;
        assert!(pos + sec_len <= wasm.len(), "section bounds");
        let payload = &wasm[pos..pos + sec_len];
        pos += sec_len;
        sec_ids.push(sec_id);

        if sec_id == 0 {
            let mut sp = 0usize;
            if read_str(payload, &mut sp) == "dylink.0" {
                has_dylink = true;
            }
        } else if sec_id == 7 {
            let mut sp = 0usize;
            let count = read_uleb128(payload, &mut sp);
            for _ in 0..count {
                let name = read_str(payload, &mut sp);
                let _kind = payload[sp];
                sp += 1;
                let _idx = read_uleb128(payload, &mut sp);
                exports.push(name);
            }
        } else if sec_id == 10 {
            let mut sp = 0usize;
            let count = read_uleb128(payload, &mut sp);
            non_empty_code = count >= 2;
        }
    }
    assert_eq!(pos, wasm.len());
    (sec_ids, exports, has_dylink, non_empty_code)
}

fn validate_with_node_v8(label: &str, wasm: &[u8]) {
    let Ok(status) = std::process::Command::new("node").arg("--version").output() else {
        return;
    };
    if !status.status.success() {
        return;
    }
    let tmp = std::env::temp_dir().join(format!(
        "kalpa_validate_{}_{}.wasm",
        std::process::id(),
        label.replace(|c: char| !c.is_ascii_alphanumeric(), "_")
    ));
    std::fs::write(&tmp, wasm).expect("write temp wasm");
    let out = std::process::Command::new("node")
        .args([
            "-e",
            "new WebAssembly.Module(require('fs').readFileSync(process.argv[1]));",
        ])
        .arg(&tmp)
        .output()
        .expect("run node");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "V8 WebAssembly.Module validation failed for `{label}`:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn compile_wasm_emits_valid_dylink_module_and_all_control_paths() {
    let src = r#"
        module wasm_smoke;
        component Spin { speed: f32 = 1.5, }
        resource Counter { value: u32 = 0, }
        event Pulse { power: f32 = 1.0, }
        state Mode { Idle, Active }

        fn clamp_step(dt: f32, v: f32) -> f32 {
            return clamp(dt * v, 0.0, 10.0);
        }

        sys init {
            for i in 0..4 {
                if i == 2 {
                    continue;
                }
                info!("init tick {}", i);
            }
            spawn {
                Spin { speed: 2.0 },
                children [
                    spawn { Spin { speed: 4.0 } },
                ],
            };
            spawn_batch(0..3, |idx| {
                Spin { speed: clamp_step(0.5, (idx + 1) as f32) },
            });
        }

        sys tick {
            let safe_div = 10 / 0;
            let mut arr = [1, 2, 3];
            let _oob = arr[9];
            query(s: &mut Spin).update(|c| {
                c.s.speed += 0.1;
                if c.s.speed > 5.0 {
                    trigger(Pulse { power: c.s.speed });
                }
            });
            info!("div={} v={}", safe_div, 1.25);
        }

        schedule Startup { init }
        schedule Update { tick }
    "#;

    let parsed = parse(src);
    assert!(
        !parsed
            .diagnostics
            .iter()
            .any(|d| d.severity == kratu::Severity::Error),
        "parse errors: {:?}",
        parsed.diagnostics
    );
    let schema = common::standard_host_schema();
    let mir = analyze(&parsed, schema).expect("analyze succeeds");
    let compiled = compile_wasm(&mir).expect("compile_wasm succeeds");
    assert_eq!(compiled.metadata.name, "wasm_smoke");

    let (sec_ids, exports, has_dylink, non_empty_code) = parse_wasm_sections(&compiled.wasm_bytes);
    assert!(has_dylink, "missing dylink.0 custom section");
    assert!(non_empty_code, "missing WASM code bodies");
    assert!(sec_ids.contains(&1) && sec_ids.contains(&2) && sec_ids.contains(&11));
    assert!(exports.contains(&"__wasm_apply_data_relocs".to_owned()));
    assert!(exports.contains(&"kalpa_module_init".to_owned()));
    validate_with_node_v8("wasm_smoke", &compiled.wasm_bytes);
}

#[test]
fn compile_wasm_sandbox_scripts() {
    let mut arcade_schema = common::standard_host_schema().clone();
    arcade_schema.components.push(
        common::HostTypeBuilder::new("CameraParams", 99, 32, 4)
            .field("clear_color", kratu::mir::MirType::Vec4, 0)
            .field("fov_deg", kratu::mir::MirType::F32, 16)
            .field("near", kratu::mir::MirType::F32, 20)
            .field("far", kratu::mir::MirType::F32, 24)
            .field("active", kratu::mir::MirType::U8, 28)
            .build(),
    );
    let schema = &arcade_schema;
    for (name, src) in [
        ("CUBE_SANDBOX_SCRIPT", common::CUBE_SANDBOX_SCRIPT),
        ("COMBAT_ARENA_SCRIPT", common::COMBAT_ARENA_SCRIPT),
        ("HOLOGRAM_FIELD_SCRIPT", common::HOLOGRAM_FIELD_SCRIPT),
    ] {
        let parsed = parse(src);
        assert!(
            !parsed
                .diagnostics
                .iter()
                .any(|d| d.severity == kratu::Severity::Error),
            "{name} parse errors: {:?}",
            parsed.diagnostics
        );
        let mir = analyze(&parsed, schema).unwrap_or_else(|e| panic!("{name} analyze: {e:?}"));
        let wasm = compile_wasm(&mir).unwrap_or_else(|e| panic!("{name} compile_wasm: {e:?}"));
        let (_sec, exports, has_dylink, non_empty) = parse_wasm_sections(&wasm.wasm_bytes);
        assert!(has_dylink, "{name} missing dylink.0");
        assert!(non_empty, "{name} missing code");
        assert!(exports.contains(&"kalpa_module_init".to_owned()));
        assert!(exports.contains(&"__wasm_apply_data_relocs".to_owned()));
        validate_with_node_v8(name, &wasm.wasm_bytes);
    }

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("examples")
        .join("sandbox")
        .join("assets")
        .join("scripts");
    let mut script_paths = vec![root.join("cube.kratu")];
    if let Ok(entries) = std::fs::read_dir(root.join("games")) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().is_some_and(|e| e == "kratu") {
                script_paths.push(p);
            }
        }
    }
    script_paths.sort();

    let mut validated_disk = 0usize;
    for path in script_paths {
        let file = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown");
        let src = std::fs::read_to_string(&path).expect("read sandbox/arcade script");
        let parsed = parse(&src);
        assert!(
            !parsed
                .diagnostics
                .iter()
                .any(|d| d.severity == kratu::Severity::Error),
            "{file} parse errors: {:?}",
            parsed.diagnostics
        );
        // Scripts with `use` imports (e.g. `coliseum.kratu` importing `coliseum_fx`) require
        // cross-module schema registration done at runtime; compile every standalone disk script here.
        if let Ok(mir) = analyze(&parsed, schema) {
            let wasm = compile_wasm(&mir).unwrap_or_else(|e| panic!("{file} compile_wasm: {e:?}"));
            let (_sec, exports, has_dylink, non_empty) = parse_wasm_sections(&wasm.wasm_bytes);
            assert!(has_dylink, "{file} missing dylink.0");
            assert!(non_empty, "{file} missing code");
            assert!(exports.contains(&"kalpa_module_init".to_owned()));
            assert!(exports.contains(&"__wasm_apply_data_relocs".to_owned()));
            validate_with_node_v8(file, &wasm.wasm_bytes);
            validated_disk += 1;
        }
    }
    assert!(
        validated_disk >= 8,
        "expected >=8 standalone sandbox/arcade scripts validated, got {validated_disk}"
    );
}
