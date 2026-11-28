# Verified Bevy `0.20.1` `ExtendedMaterial` & `.wesl` Cheatsheet

Extracted verbatim from `bevy_pbr-0.20.1` and `bevy_shader-0.20.1` in Cargo's registry cache.

---

## 1. `ExtendedMaterial<StandardMaterial, KalpaShaderExt>` (`bevy_pbr 0.20.1`)

### Exact Rust `MaterialExtension::specialize` Signature
```rust
use bevy::mesh::MeshVertexBufferLayoutRef;
use bevy::pbr::{ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline};
use bevy::render::render_resource::{AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError};
use bevy::shader::ShaderRef;

impl MaterialExtension for KalpaShaderExt {
    fn specialize(
        _pipeline: &MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        key: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        if let Some(vert) = &key.bind_group_data.vert_shader {
            descriptor.vertex.shader = vert.clone();
        }
        if let (Some(frag), Some(frag_state)) = (&key.bind_group_data.frag_shader, descriptor.fragment.as_mut()) {
            frag_state.shader = frag.clone();
        }
        Ok(())
    }
}
```

### Exact `.wesl` Material Bind-Group Syntax (`bevy_pbr 0.20.1`)
`bevy_shader` `0.20.1` ships `wesl@0.6.0` natively—**do NOT hardcode `@group(2)` or `#{MATERIAL_BIND_GROUP}`**:
```wesl
import bevy_pbr::render::forward_io::VertexOutput;

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;

@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var tex0: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var sampler0: sampler;
```

---

## 2. Verified Bevy `0.20.1` & `talc` `5.1.1` Internals (For `kalpa_runtime`)
- **`bevy_transform::components::Transform`** is `#[repr(Rust)]` (NOT `#[repr(C)]`) with `Quat` (align 16) reordered before `Vec3` (`size_of == 48`). Extract runtime `offset_of!(Transform, translation/rotation/scale)` into `HostSchema` and the Slot 4 `TransformLayout` POD resource.
- **`bevy_ecs::entity::Entity`** is `#[repr(C, align(8))]` with `NonMaxU32` transmuted directly in `to_bits()`. Raw `Table::entities()` bytes match `EntityBits(u64)` on little-endian. Always decode guest `EntityBits` with **`Entity::try_from_bits(bits)`** (NEVER `Entity::from_bits`, which panics on `0`!).
- **`bevy_ecs::storage::Column`** exposes separate `get_added_ticks_slice`, `get_changed_ticks_slice`, and **`get_summary_tick() -> Option<&AtomicTick>`** (updated thread-safely via `AtomicTick::set(this_run)`). Always bump `summary_tick` **once per chunk** for any set bit in `ChunkCallbackFn -> u64`. Because `Tick { tick: u32 }` is not `#[repr(transparent)]`, assert `const _: () = { assert!(size_of::<UnsafeCell<Tick>>() == 4 && align_of::<UnsafeCell<Tick>>() == 4); };` before casting `&[UnsafeCell<Tick>]` to `*mut u32`.
- **`bevy_asset::Assets<A>` Weak-Cache Pattern (NO `WeakHandle`!):** `bevy_asset 0.20.1` has no `WeakHandle` type. Store `HashMap<SurfaceMaterialKey, AssetId<AbstractMaterial>>` and upgrade via **`assets.get_strong_handle(id) -> Option<Handle<AbstractMaterial>>`** (pruning stale entries when `None`).
- **`bevy_ecs::message::Messages<M>` Storage:** `Messages<M>` stores `Vec<MessageInstance<M>>` where `pub(crate) struct MessageInstance<M> { message_id: MessageId<M>, message: M }` is private and interleaved (NOT a contiguous `[M]` slice). Back `QUERY_KIND_MESSAGE` with a host-managed contiguous double-buffered `DynamicMessageQueue` per message `HandleId` + per-system read cursor.
- **`talc` `5.1.1` `TalcLock`:** Top-level alias `talc::TalcLock<R, S>` takes **2** generic arguments: `talc::TalcLock<parking_lot::RawMutex, HostSlabSource>` (both `talc = "5"` and `parking_lot = "0.12"` share `lock_api = "0.4"` with zero extra features).
