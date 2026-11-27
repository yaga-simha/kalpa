# Crate Rules: `kalpa_sync`

- **Policy:** **`#![forbid(unsafe_code)]`**, **ZERO UI crates** (`bevy_feathers`, `bevy_ui`, `bevy_scene`, `bevy_egui`), and **ZERO runtime/JIT crates** (`kalpa_runtime`, `kratu`, `cranelift-*`, `talc`, `libloading`). Depends ONLY on `kalpa_abi` + `bevy` (`default-features = false`).
- **Single Source of Truth (~200 LOC):** Houses `SurfaceParams` (**48 B**), `ShaderUniforms` (**128 B**), `SurfaceAssets` (**792 B**), `SurfaceMaterialKey`, `MeshSource`, `LightParams`, `CameraParams`, single-struct `AbstractMaterial` (`ExtendedMaterial<StandardMaterial, KalpaShaderExt>` with Vertex + Fragment `.wesl`/`.wgsl` `@group(constants::MATERIAL_BIND_GROUP)`), COW + `AssetId`/`Assets::get_strong_handle` `SurfaceMaterialCache`, and `KalpaSyncPlugin` (`PostUpdate` `Changed<T>` sync).
- **Why Separate:** Re-exported by `kalpa_runtime` and imported directly by graduated Kratu Rust plugins that touch rendering components — eliminating 150–350 LOC of untypechecked string-templated `MaterialExtension` code inside zero-Bevy `crates/kratu`.
- **Fast Verification:** `cargo check -p kalpa_sync && cargo test -p kalpa_sync`.
