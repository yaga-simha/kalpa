//! Integration and unit tests for [`TrustMode::Normal`] vs. [`TrustMode::Signed`] Ed25519
//! authenticity and integrity verification across `.kratu` scripts, binary bundles, and native
//! `.cdylib` helper modules.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use bevy::prelude::App;
use bevy::state::app::StatesPlugin;
use kalpa_runtime::trust::{
    sidecar_sig_path, split_binary_envelope, split_kratu_envelope, verify_binary_bundle,
    verify_kratu_source,
};
use kalpa_runtime::{KalpaPlugin, TrustMode};

#[cfg(feature = "signed-mods")]
use {
    ed25519_dalek::SigningKey,
    kalpa_runtime::trust::{
        BINARY_SIG_ENVELOPE_MAGIC, KRATU_SIG_ENVELOPE_PREFIX, encode_hex_sig, sign_artifact_bytes,
        sign_binary_envelope, sign_kratu_envelope, verify_native_library,
    },
    kalpa_runtime::{DEFAULT_MOD_HEAP_LIMIT, KalpaWorldExt, ModLoadError},
};

#[cfg(all(feature = "kratu-jit", feature = "signed-mods"))]
use {
    bevy::MinimalPlugins,
    bevy::asset::{AssetEvent, AssetPlugin, AssetServer},
    bevy::ecs::message::Messages,
    bevy::prelude::{Assets, Name, Transform},
    bevy::time::TimeUpdateStrategy,
    kalpa_runtime::{EntityName, KalpaModuleAsset, KratuAssetRegistry, KratuLoadError},
    std::time::Duration,
};

#[cfg(feature = "signed-mods")]
fn test_signing_keys() -> (SigningKey, SigningKey) {
    let primary = SigningKey::from_bytes(&[0x42u8; 32]);
    let secondary = SigningKey::from_bytes(&[0x99u8; 32]);
    (primary, secondary)
}

#[cfg(feature = "signed-mods")]
struct TempWorkDir(PathBuf);

#[cfg(feature = "signed-mods")]
impl TempWorkDir {
    fn new(tag: &str) -> Self {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("kalpa_trust_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp trust dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    #[cfg(all(feature = "kratu-jit", feature = "signed-mods"))]
    fn write(&self, rel: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
        let p = self.0.join(rel);
        std::fs::write(&p, bytes).expect("write temp trust file");
        p
    }
}

#[cfg(feature = "signed-mods")]
impl Drop for TempWorkDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn trust_mode_defaults_to_normal_and_wires_plugin_resource() {
    assert_eq!(TrustMode::default(), TrustMode::Normal);

    let mut app = App::new();
    app.add_plugins((StatesPlugin, KalpaPlugin::default()));
    assert_eq!(
        app.world().get_resource::<TrustMode>(),
        Some(&TrustMode::Normal)
    );

    let raw = "module demo;\nsys tick {}\nschedule Update { tick }\n";
    assert_eq!(
        verify_kratu_source(&TrustMode::Normal, raw, None, None).expect("normal mode skips check"),
        raw
    );
    let bin = b"mir-bundle-bytes";
    assert_eq!(
        verify_binary_bundle(&TrustMode::Normal, bin, None).expect("normal mode binary check"),
        bin
    );
    assert!(split_kratu_envelope(raw).is_none());
    assert!(split_binary_envelope(bin).is_none());
    assert_eq!(
        sidecar_sig_path(Path::new("mods/example.kratu")),
        PathBuf::from("mods/example.kratu.sig")
    );
}

#[cfg(feature = "signed-mods")]
#[test]
fn plugin_inserts_signed_trust_mode_resource_and_verifies_envelopes() {
    let (sk, wrong_sk) = test_signing_keys();
    let pk = sk.verifying_key().to_bytes();
    let mode = TrustMode::Signed(pk);

    let mut app = App::new();
    app.add_plugins((
        StatesPlugin,
        KalpaPlugin {
            trust_mode: mode.clone(),
        },
    ));
    assert_eq!(app.world().get_resource::<TrustMode>(), Some(&mode));

    // Inline `.kratu` envelope: valid, 1-byte tamper, wrong key, unsigned, and Normal mode.
    let raw_src = "module trust::inline;\nsys step {}\nschedule Update { step }\n";
    let signed_src = sign_kratu_envelope(&sk, raw_src);
    assert!(signed_src.starts_with(KRATU_SIG_ENVELOPE_PREFIX));
    assert_eq!(
        verify_kratu_source(&mode, &signed_src, None, None).expect("valid inline envelope"),
        raw_src
    );
    assert_eq!(
        verify_kratu_source(&TrustMode::Normal, &signed_src, None, None)
            .expect("normal mode unwraps signed envelope"),
        raw_src
    );

    // 1-byte payload tamper -> InvalidSignature.
    let mut tampered_payload = signed_src.clone();
    tampered_payload.push(' ');
    assert!(matches!(
        verify_kratu_source(&mode, &tampered_payload, None, None),
        Err(ModLoadError::InvalidSignature)
    ));

    // 1-byte signature tamper -> InvalidSignature.
    let mut sig_bytes = signed_src.as_bytes().to_vec();
    let sig_pos = KRATU_SIG_ENVELOPE_PREFIX.len();
    sig_bytes[sig_pos] = if sig_bytes[sig_pos] == b'0' {
        b'1'
    } else {
        b'0'
    };
    let tampered_sig = String::from_utf8(sig_bytes).expect("utf8");
    assert!(matches!(
        verify_kratu_source(&mode, &tampered_sig, None, None),
        Err(ModLoadError::InvalidSignature)
    ));

    // Wrong signing key or unsigned -> InvalidSignature.
    let wrong_signed = sign_kratu_envelope(&wrong_sk, raw_src);
    assert!(matches!(
        verify_kratu_source(&mode, &wrong_signed, None, None),
        Err(ModLoadError::InvalidSignature)
    ));
    assert!(matches!(
        verify_kratu_source(&mode, raw_src, None, None),
        Err(ModLoadError::InvalidSignature)
    ));

    // Binary/MIR bundle envelope: valid, 1-byte tamper, unsigned, and Normal mode.
    let payload = b"KALPA_MIR_BUNDLE_V1";
    let mut bundle = sign_binary_envelope(&sk, payload);
    assert!(bundle.starts_with(BINARY_SIG_ENVELOPE_MAGIC));
    assert_eq!(
        verify_binary_bundle(&mode, &bundle, None).expect("valid binary envelope"),
        payload
    );
    assert_eq!(
        verify_binary_bundle(&TrustMode::Normal, &bundle, None).expect("normal binary"),
        payload
    );

    let last = bundle.len() - 1;
    bundle[last] ^= 0x01;
    assert!(matches!(
        verify_binary_bundle(&mode, &bundle, None),
        Err(ModLoadError::InvalidSignature)
    ));
    assert!(matches!(
        verify_binary_bundle(&mode, payload, None),
        Err(ModLoadError::InvalidSignature)
    ));

    // Detached raw 64-byte and hex signatures for binary bundles.
    let raw_sig = sign_artifact_bytes(&sk, payload);
    assert_eq!(
        verify_binary_bundle(&mode, payload, Some(&raw_sig)).expect("raw 64B detached sig"),
        payload
    );
    let hex_sig = format!("{}\n", encode_hex_sig(&raw_sig));
    assert_eq!(
        verify_binary_bundle(&mode, payload, Some(hex_sig.as_bytes())).expect("hex detached sig"),
        payload
    );
}

#[cfg(all(feature = "kratu-jit", feature = "signed-mods"))]
fn find_named_x(app: &mut App, name: &str) -> Option<f32> {
    let world = app.world_mut();
    let mut q = world.query::<(&Transform, Option<&EntityName>, Option<&Name>)>();
    q.iter(world).find_map(|(tf, en, bn)| {
        let hit =
            en.is_some_and(|n| n.0.as_str() == name) || bn.is_some_and(|n| n.as_str() == name);
        hit.then_some(tf.translation.x)
    })
}

#[cfg(all(feature = "kratu-jit", feature = "signed-mods"))]
#[test]
fn signed_kratu_jit_loads_rejects_tamper_and_preserves_lkg() {
    let (sk, _) = test_signing_keys();
    let pk = sk.verifying_key().to_bytes();

    let v1_src = r#"
module trust::mover;
extern component Transform, EntityName;

sys setup {
    spawn {
        EntityName("signed_cube"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys step {
    query(tf: &mut Transform).update(|c| {
        c.tf.translation.x += 1.0;
    });
}

schedule Startup { setup }
schedule FixedUpdate { step }
"#;

    let v2_src = v1_src.replace("+= 1.0", "+= 10.0");
    let v1_signed = sign_kratu_envelope(&sk, v1_src);
    let v2_signed = sign_kratu_envelope(&sk, &v2_src);

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        StatesPlugin,
        KalpaPlugin {
            trust_mode: TrustMode::Signed(pk),
        },
    ));
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));

    // Unsigned script is rejected cleanly.
    let err = app
        .world_mut()
        .reload_kratu_source(v1_src, "unsigned.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect_err("unsigned kratu must fail");
    assert!(matches!(
        err,
        KratuLoadError::Load(ModLoadError::InvalidSignature)
    ));

    // Direct unverified `load_compiled_kratu` is also rejected in Signed mode.
    let parsed = kratu::parse(v1_src);
    let mir =
        kratu::analyze(&parsed, &kalpa_runtime::build_host_schema(app.world())).expect("analyze");
    let compiled = kratu::compile_jit(&mir, &kalpa_runtime::host_api_syms()).expect("compile");
    let direct_err = app
        .world_mut()
        .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
        .expect_err("unverified compiled kratu must fail in Signed mode");
    assert!(matches!(direct_err, ModLoadError::InvalidSignature));

    // Valid signed script loads and advances `signed_cube.x` to 1.0.
    let mod_id = app
        .world_mut()
        .reload_kratu_source(&v1_signed, "mover.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("signed kratu loads");
    app.update();
    app.world_mut().run_schedule(bevy::prelude::FixedUpdate);
    assert_eq!(find_named_x(&mut app, "signed_cube"), Some(1.0));

    // 1-byte tamper in v2 fails with InvalidSignature AND preserves v1 LKG running.
    let tampered = v2_signed.replace("+= 10.0", "+= 11.0");
    let err = app
        .world_mut()
        .reload_kratu_source(&tampered, "mover.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect_err("tampered kratu must fail");
    assert!(matches!(
        err,
        KratuLoadError::Load(ModLoadError::InvalidSignature)
    ));

    app.world_mut().run_schedule(bevy::prelude::FixedUpdate);
    assert_eq!(
        find_named_x(&mut app, "signed_cube"),
        Some(2.0),
        "LKG v1 must keep ticking after tampered reload rejection"
    );

    // Valid v2 hot-swap preserves ModId and updates step delta to +10.0.
    let swapped_id = app
        .world_mut()
        .reload_kratu_source(&v2_signed, "mover.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("valid v2 hot-swap");
    assert_eq!(swapped_id, mod_id);
    app.world_mut().run_schedule(bevy::prelude::FixedUpdate);
    assert_eq!(find_named_x(&mut app, "signed_cube"), Some(12.0));

    // Normal mode loads the unsigned script cleanly without signatures.
    let mut normal_app = App::new();
    normal_app.add_plugins((MinimalPlugins, StatesPlugin, KalpaPlugin::default()));
    normal_app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    normal_app
        .world_mut()
        .reload_kratu_source(v1_src, "unsigned.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("normal mode accepts unsigned kratu");
    normal_app.update();
    normal_app
        .world_mut()
        .run_schedule(bevy::prelude::FixedUpdate);
    assert_eq!(find_named_x(&mut normal_app, "signed_cube"), Some(1.0));
}

#[cfg(all(feature = "kratu-jit", feature = "signed-mods"))]
#[test]
fn signed_asset_server_cascade_rejects_tamper_and_preserves_lkg() {
    let (sk, _) = test_signing_keys();
    let pk = sk.verifying_key().to_bytes();
    let tmp = TempWorkDir::new("asset_cascade");

    let live_src = r#"
module trust::asset_live;
extern component Transform, EntityName;

sys setup {
    spawn {
        EntityName("asset_cube"),
        Transform { translation: vec3(0.0, 0.0, 0.0) },
    };
}

sys step {
    query(tf: &mut Transform).update(|c| {
        c.tf.translation.x += 3.0;
    });
}

schedule Startup { setup }
schedule FixedUpdate { step }
"#;
    let unsigned_src = r#"
module trust::unsigned_asset;
sys noop {}
schedule Update { noop }
"#;

    let live_path = tmp.write("live.kratu", live_src);
    let sig_hex = encode_hex_sig(&sign_artifact_bytes(&sk, live_src.as_bytes()));
    std::fs::write(sidecar_sig_path(&live_path), sig_hex).expect("write detached sig");
    tmp.write("unsigned.kratu", unsigned_src);

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin {
            file_path: tmp.path().to_string_lossy().into_owned(),
            ..Default::default()
        },
        StatesPlugin,
        KalpaPlugin {
            trust_mode: TrustMode::Signed(pk),
        },
    ));
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));

    let server = app.world().resource::<AssetServer>().clone();
    let live_h = server.load::<KalpaModuleAsset>("live.kratu");

    for _ in 0..100 {
        app.update();
        if app
            .world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(live_h.id())
            .is_some()
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        app.world()
            .resource::<KratuAssetRegistry>()
            .mod_id_for(live_h.id())
            .is_some(),
        "signed asset should load"
    );

    let unsigned_h = server.load::<KalpaModuleAsset>("unsigned.kratu");
    for _ in 0..100 {
        app.update();
        if app
            .world()
            .resource::<Assets<KalpaModuleAsset>>()
            .get(&unsigned_h)
            .is_some()
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }

    let reg = app.world().resource::<KratuAssetRegistry>();
    assert!(
        reg.mod_id_for(unsigned_h.id()).is_none(),
        "unsigned asset must not commit in Signed mode"
    );

    app.world_mut().run_schedule(bevy::prelude::FixedUpdate);
    assert_eq!(find_named_x(&mut app, "asset_cube"), Some(3.0));

    // Edit in-memory asset source by 1 byte without updating signature -> rejected, LKG keeps running.
    let tampered = live_src.replace("+= 3.0", "+= 9.0");
    if let Some(mut asset) = app
        .world_mut()
        .resource_mut::<Assets<KalpaModuleAsset>>()
        .get_mut(&live_h)
    {
        asset.source = tampered;
    }
    app.world_mut()
        .resource_mut::<Messages<AssetEvent<KalpaModuleAsset>>>()
        .write(AssetEvent::Modified { id: live_h.id() });
    app.update();
    app.world_mut().run_schedule(bevy::prelude::FixedUpdate);
    assert_eq!(
        find_named_x(&mut app, "asset_cube"),
        Some(6.0),
        "LKG asset module must continue executing after tampered asset reload"
    );
}

#[cfg(feature = "signed-mods")]
#[test]
fn signed_native_cdylib_verifies_rejects_tamper_and_allows_normal_mode() {
    let (sk, _) = test_signing_keys();
    let pk = sk.verifying_key().to_bytes();
    let tmp = TempWorkDir::new("cdylib");

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root_dir = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let abi_src = root_dir.join("crates/kalpa_abi/src/lib.rs");
    let fixture_src = manifest_dir.join("tests/fixtures/helper_mod.rs");
    let rlib = tmp.path().join("libkalpa_abi.rlib");

    let rlib_out = std::process::Command::new("rustc")
        .args(["--crate-type", "rlib", "--edition", "2024"])
        .arg(&abi_src)
        .arg("-o")
        .arg(&rlib)
        .output()
        .expect("compile kalpa_abi rlib");
    assert!(
        rlib_out.status.success(),
        "{}",
        String::from_utf8_lossy(&rlib_out.stderr)
    );

    let dll_name = if cfg!(target_os = "macos") {
        "libhelper_signed.dylib"
    } else if cfg!(target_os = "windows") {
        "helper_signed.dll"
    } else {
        "libhelper_signed.so"
    };
    let dll_path = tmp.path().join(dll_name);
    let dll_out = std::process::Command::new("rustc")
        .args(["--crate-type", "cdylib", "--edition", "2024", "--extern"])
        .arg(format!("kalpa_abi={}", rlib.display()))
        .arg(&fixture_src)
        .arg("-o")
        .arg(&dll_path)
        .output()
        .expect("compile helper cdylib");
    assert!(
        dll_out.status.success(),
        "{}",
        String::from_utf8_lossy(&dll_out.stderr)
    );

    let mut app = App::new();
    app.add_plugins((
        StatesPlugin,
        KalpaPlugin {
            trust_mode: TrustMode::Signed(pk),
        },
    ));

    // Unsigned `.cdylib` fails with InvalidSignature.
    assert!(matches!(
        app.world_mut()
            .load_native_dll(&dll_path, DEFAULT_MOD_HEAP_LIMIT),
        Err(ModLoadError::InvalidSignature)
    ));

    // Write valid detached `.sig` -> loads cleanly.
    let dll_bytes = std::fs::read(&dll_path).expect("read dll");
    let raw_sig = sign_artifact_bytes(&sk, &dll_bytes);
    let sig_path = sidecar_sig_path(&dll_path);
    std::fs::write(&sig_path, raw_sig).expect("write raw sig");
    assert!(verify_native_library(&TrustMode::Signed(pk), &dll_path).is_ok());

    let mod_id = app
        .world_mut()
        .load_native_dll(&dll_path, DEFAULT_MOD_HEAP_LIMIT)
        .expect("signed cdylib loads");
    app.update();

    // 1-byte tamper in `.sig` -> rejected cleanly while loaded module stays active.
    let mut bad_sig = raw_sig;
    bad_sig[0] ^= 0x01;
    std::fs::write(&sig_path, bad_sig).expect("write tampered sig");
    assert!(matches!(
        app.world_mut()
            .load_native_dll(&dll_path, DEFAULT_MOD_HEAP_LIMIT),
        Err(ModLoadError::InvalidSignature)
    ));
    // Unload still succeeds because original `mod_id` remained active after failed reload.
    app.world_mut()
        .unload_mod(mod_id)
        .expect("LKG still active");
    app.update();

    // Normal mode loads unsigned `.cdylib` cleanly even without `.sig`.
    let _ = std::fs::remove_file(&sig_path);
    let mut normal_app = App::new();
    normal_app.add_plugins((StatesPlugin, KalpaPlugin::default()));
    normal_app
        .world_mut()
        .load_native_dll(&dll_path, DEFAULT_MOD_HEAP_LIMIT)
        .expect("normal mode accepts unsigned cdylib");
}
