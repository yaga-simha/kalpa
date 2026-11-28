//! Quarantined browser WebAssembly dynamic module loader (`wasm32-unknown-unknown` only).
//!
//! Instantiates compiled `.wasm` (`dylink.0`) modules inside the host Bevy WASM instance's shared
//! `env.memory` and `env.__indirect_function_table`, using `env.__memory_base`, `env.__table_base`,
//! a per-module 64 KiB guest shadow stack (`env.__stack_pointer`), and direct JS host math closures.

#![cfg(target_arch = "wasm32")]

#[cfg(target_feature = "atomics")]
compile_error!(
    "kalpa wasm32 loader assumes single-threaded browser execution (atomics unsupported)"
);

use std::sync::Mutex;

use bevy::prelude::World;
use js_sys::{Function, Object, Reflect, Uint8Array, WebAssembly};
use kalpa_abi::{HostCtx, KalpaHostApi, KalpaResult, LoadCtx, ModCtx};
use wasm_bindgen::closure::Closure;
use wasm_bindgen::prelude::*;

use crate::types::{ModId, ModLoadError};

use super::lifecycle_ffi::{ModuleBackend, is_lifecycle_safe_now, run_module_init_with_and_commit};

const GUEST_STACK_BYTES: usize = 64 * 1024;

static PENDING_HOT_PATCHES: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

/// Queues a `.kratu` live hot-patch from browser JS for execution at the next [`ModLifecycleFlush`].
#[cfg(feature = "kratu-jit")]
#[wasm_bindgen]
pub fn kalpa_hot_patch_kratu(path: &str, source: &str) {
    if let Ok(mut q) = PENDING_HOT_PATCHES.lock() {
        q.push((path.to_owned(), source.to_owned()));
    }
}

/// Drains browser JS hot-patch submissions queued via [`kalpa_hot_patch_kratu`].
#[cfg(feature = "kratu-jit")]
pub(crate) fn drain_wasm_hot_patches() -> Vec<(String, String)> {
    match PENDING_HOT_PATCHES.lock() {
        Ok(mut q) => core::mem::take(&mut *q),
        Err(_) => Vec::new(),
    }
}

/// Wrapper allowing JS `WebAssembly.Instance` and `Closure` handles inside Bevy `Send + Sync` resources
/// on single-threaded `wasm32` (enforced at compile time by the `atomics` guard above).
struct SendSyncJs<T>(T);

// SAFETY: Compiled only when `target_arch == "wasm32"` and `not(target_feature = "atomics")`, so all
// access occurs strictly on the single browser main thread.
unsafe impl<T> Send for SendSyncJs<T> {}
// SAFETY: Same single-threaded `wasm32` browser invariant as `Send`.
unsafe impl<T> Sync for SendSyncJs<T> {}

type UnaryF32Closure = Closure<dyn FnMut(f32) -> f32>;
type QuatEulerClosure = Closure<dyn FnMut(f32, f32, f32, u32)>;

/// Live WebAssembly instance + pinned linear memory/stack slabs kept alive until `ModLifecycleFlush` eviction.
pub(crate) struct WasmModuleHandle {
    _instance: SendSyncJs<WebAssembly::Instance>,
    _data_slab: Vec<u8>,
    _stack_slab: Vec<u8>,
    _host_closures: Vec<SendSyncJs<UnaryF32Closure>>,
    _quat_closure: SendSyncJs<QuatEulerClosure>,
}

impl WasmModuleHandle {
    pub(crate) fn free(self) {
        drop(self);
    }
}

/// Parses `(mem_size, table_size)` from a binary WASM module's `"dylink.0"` custom section (`WASM_DYLINK_MEM_INFO = 1`).
fn parse_dylink0_info(bytes: &[u8]) -> Result<(u32, u32), ModLoadError> {
    if bytes.len() < 8 || &bytes[..8] != b"\0asm\x01\0\0\0" {
        return Err(ModLoadError::Library("invalid WebAssembly header".into()));
    }
    let read_uleb = |pos: &mut usize| -> Result<u64, ModLoadError> {
        let mut res = 0u64;
        let mut shift = 0u32;
        loop {
            let b = *bytes
                .get(*pos)
                .ok_or_else(|| ModLoadError::Library("truncated LEB128 in WASM".into()))?;
            *pos += 1;
            res |= u64::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return Ok(res);
            }
            shift = shift
                .checked_add(7)
                .filter(|&s| s < 64)
                .ok_or_else(|| ModLoadError::Library("overflowed LEB128 in WASM".into()))?;
        }
    };

    let mut pos = 8usize;
    while pos < bytes.len() {
        let sec_id = bytes[pos];
        pos += 1;
        let sec_len = read_uleb(&mut pos)? as usize;
        let sec_end = pos
            .checked_add(sec_len)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| ModLoadError::Library("truncated WASM section".into()))?;
        if sec_id == 0 {
            let mut sp = pos;
            let nlen = read_uleb(&mut sp)? as usize;
            let name_end = sp
                .checked_add(nlen)
                .filter(|&e| e <= sec_end)
                .ok_or_else(|| ModLoadError::Library("truncated WASM custom name".into()))?;
            if &bytes[sp..name_end] == b"dylink.0" && name_end < sec_end {
                let mut sub = name_end;
                let sub_id = bytes[sub];
                sub += 1;
                if sub_id == 1 {
                    let _sub_len = read_uleb(&mut sub)?;
                    let mem_size = read_uleb(&mut sub)? as u32;
                    let _mem_align = read_uleb(&mut sub)?;
                    let table_size = read_uleb(&mut sub)? as u32;
                    return Ok((mem_size, table_size));
                }
            }
        }
        pos = sec_end;
    }
    Ok((0, 0))
}

fn aligned_alloc_slab(bytes: usize) -> (Vec<u8>, u32) {
    let mut slab = vec![0u8; bytes.saturating_add(16)];
    let raw = slab.as_mut_ptr() as usize;
    let aligned = (raw + 15) & !15;
    (slab, aligned as u32)
}

fn make_i32_global(value: u32, mutable: bool) -> Result<WebAssembly::Global, ModLoadError> {
    let desc = Object::new();
    Reflect::set(
        &desc,
        &JsValue::from_str("value"),
        &JsValue::from_str("i32"),
    )
    .map_err(|e| ModLoadError::Library(format!("global desc value: {e:?}")))?;
    Reflect::set(
        &desc,
        &JsValue::from_str("mutable"),
        &JsValue::from_bool(mutable),
    )
    .map_err(|e| ModLoadError::Library(format!("global desc mutable: {e:?}")))?;
    WebAssembly::Global::new(&desc, &JsValue::from_f64(f64::from(value)))
        .map_err(|e| ModLoadError::Library(format!("WebAssembly.Global::new: {e:?}")))
}

fn instantiate_wasm_module(
    wasm_bytes: &[u8],
    data_size: u32,
    table_size: u32,
) -> Result<(WasmModuleHandle, Function), ModLoadError> {
    let (data_slab, mem_base) = aligned_alloc_slab(data_size as usize);
    let (mut stack_slab, stack_base) = aligned_alloc_slab(GUEST_STACK_BYTES);
    let _ = &mut stack_slab;
    let stack_top = stack_base.saturating_add(GUEST_STACK_BYTES as u32) & !15;

    let table: WebAssembly::Table = wasm_bindgen::function_table()
        .dyn_into()
        .map_err(|_| ModLoadError::Library("missing __indirect_function_table".into()))?;
    let table_base = if table_size > 0 {
        table
            .grow(table_size)
            .map_err(|e| ModLoadError::Library(format!("function_table.grow: {e:?}")))?
    } else {
        table.length()
    };

    let g_mem_base = make_i32_global(mem_base, false)?;
    let g_table_base = make_i32_global(table_base, false)?;
    let g_stack_ptr = make_i32_global(stack_top, true)?;

    let sin_closure = Closure::wrap(Box::new(|x: f32| x.sin()) as Box<dyn FnMut(f32) -> f32>);
    let cos_closure = Closure::wrap(Box::new(|x: f32| x.cos()) as Box<dyn FnMut(f32) -> f32>);
    let quat_closure = Closure::wrap(Box::new(|x: f32, y: f32, z: f32, out_ptr: u32| {
        if out_ptr == 0 {
            return;
        }
        let arr = bevy::math::Quat::from_euler(bevy::math::EulerRot::XYZ, x, y, z).to_array();
        // SAFETY: `out_ptr` is a valid linear-memory address passed by guest WASM for `[f32; 4]`.
        unsafe { core::ptr::write_unaligned(out_ptr as *mut [f32; 4], arr) };
    }) as Box<dyn FnMut(f32, f32, f32, u32)>);

    let env = Object::new();
    let set_env = |key: &str, val: &JsValue| -> Result<(), ModLoadError> {
        Reflect::set(&env, &JsValue::from_str(key), val)
            .map(|_| ())
            .map_err(|e| ModLoadError::Library(format!("env.{key}: {e:?}")))
    };
    set_env("memory", &wasm_bindgen::memory())?;
    set_env("__indirect_function_table", table.as_ref())?;
    set_env("__memory_base", g_mem_base.as_ref())?;
    set_env("__table_base", g_table_base.as_ref())?;
    set_env("__stack_pointer", g_stack_ptr.as_ref())?;
    set_env("host_sinf", sin_closure.as_ref().unchecked_ref())?;
    set_env("host_cosf", cos_closure.as_ref().unchecked_ref())?;
    set_env(
        "host_quat_from_euler",
        quat_closure.as_ref().unchecked_ref(),
    )?;

    let imports = Object::new();
    Reflect::set(&imports, &JsValue::from_str("env"), &env)
        .map_err(|e| ModLoadError::Library(format!("imports.env: {e:?}")))?;

    let bytes_u8 = Uint8Array::from(wasm_bytes);
    let module = WebAssembly::Module::new(bytes_u8.as_ref())
        .map_err(|e| ModLoadError::Library(format!("WebAssembly.Module::new: {e:?}")))?;
    let instance = WebAssembly::Instance::new(&module, &imports)
        .map_err(|e| ModLoadError::Library(format!("WebAssembly.Instance::new: {e:?}")))?;
    let exports = instance.exports();

    if let Ok(reloc_val) = Reflect::get(&exports, &JsValue::from_str("__wasm_apply_data_relocs"))
        && let Ok(reloc_fn) = reloc_val.dyn_into::<Function>()
    {
        reloc_fn
            .call0(&JsValue::NULL)
            .map_err(|e| ModLoadError::Library(format!("__wasm_apply_data_relocs: {e:?}")))?;
    }

    let init_fn = Reflect::get(&exports, &JsValue::from_str("kalpa_module_init"))
        .map_err(|_| ModLoadError::Library("missing kalpa_module_init export".into()))?
        .dyn_into::<Function>()
        .map_err(|_| ModLoadError::Library("kalpa_module_init is not a Function".into()))?;

    let handle = WasmModuleHandle {
        _instance: SendSyncJs(instance),
        _data_slab: data_slab,
        _stack_slab: stack_slab,
        _host_closures: vec![SendSyncJs(sin_closure), SendSyncJs(cos_closure)],
        _quat_closure: SendSyncJs(quat_closure),
    };
    Ok((handle, init_fn))
}

fn invoke_wasm_init(
    world: &mut World,
    handle: WasmModuleHandle,
    init_fn: Function,
    heap_limit_bytes: usize,
) -> Result<ModId, ModLoadError> {
    run_module_init_with_and_commit(
        world,
        heap_limit_bytes,
        ModuleBackend::Wasm(Box::new(handle)),
        |api: *const KalpaHostApi,
         load_ctx: *mut LoadCtx,
         host_ctx: *const HostCtx,
         mod_ctx: *mut ModCtx| {
            let a0 = JsValue::from_f64(f64::from(api as u32));
            let a1 = JsValue::from_f64(f64::from(load_ctx as u32));
            let a2 = JsValue::from_f64(f64::from(host_ctx as u32));
            let a3 = JsValue::from_f64(f64::from(mod_ctx as u32));
            let res = js_sys::Reflect::apply(
                &init_fn,
                &JsValue::NULL,
                &js_sys::Array::of4(&a0, &a1, &a2, &a3),
            );
            match res.ok().and_then(|v| v.as_f64()) {
                Some(code) => KalpaResult(code as i32 as u32),
                None => KalpaResult::ERR_FAULT,
            }
        },
    )
}

/// Loads an external precompiled `wasm32` `dylink.0` `.wasm` helper module into `world`.
pub(crate) fn load_wasm_dll_impl(
    world: &mut World,
    wasm_bytes: &[u8],
    heap_limit_bytes: usize,
) -> Result<ModId, ModLoadError> {
    if !is_lifecycle_safe_now(world) {
        return Err(ModLoadError::ScheduleLeased);
    }
    let (data_size, table_size) = parse_dylink0_info(wasm_bytes)?;
    let (handle, init_fn) = instantiate_wasm_module(wasm_bytes, data_size, table_size)?;
    invoke_wasm_init(world, handle, init_fn, heap_limit_bytes)
}

/// Loads a Kratu-emitted [`kratu::CompiledKratuWasm`] module into `world` at a safe point.
#[cfg(feature = "kratu-jit")]
pub(crate) fn load_compiled_kratu_wasm_impl(
    world: &mut World,
    module: kratu::CompiledKratuWasm,
    heap_limit_bytes: usize,
) -> Result<ModId, ModLoadError> {
    let trust_mode = crate::trust::current_trust_mode(world);
    if !matches!(trust_mode, crate::types::TrustMode::Normal)
        && !world.contains_resource::<crate::trust::VerifiedLoadToken>()
    {
        return Err(ModLoadError::InvalidSignature);
    }
    if !is_lifecycle_safe_now(world) {
        return Err(ModLoadError::ScheduleLeased);
    }
    let (handle, init_fn) =
        instantiate_wasm_module(&module.wasm_bytes, module.data_size, module.table_size)?;
    invoke_wasm_init(world, handle, init_fn, heap_limit_bytes)
}
