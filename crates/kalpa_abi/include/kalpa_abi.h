/*
 * ============================================================================
 * kalpa_abi.h — Frozen 13-Slot C99/C11 Narrow-Waist ABI for Kalpa
 * ============================================================================
 *
 * INTENT:
 *   Provides the exact C99/C11 counterpart of `crates/kalpa_abi/src/{lib,cmd}.rs`
 *   so native helper DLLs written in C, C++, or Zig can register ECS metadata,
 *   process chunked archetype columns, and emit deferred commands without linking
 *   Rust `std` or Bevy.
 *
 * HOW IT DELIVERS:
 *   Every struct is zero-implicit-padding `#[repr(C)]` in Rust and verified at
 *   compile time on both sides (`assert_abi_layouts!` in Rust, `KALPA_STATIC_ASSERT`
 *   at the bottom of this header).
 *
 * CONSTRAINTS & ORDER OF OPERATIONS:
 *   1. Target assumptions: 64-bit little-endian (`sizeof(void *) == 8`,
 *      `sizeof(size_t) == 8`), platform C calling convention, strictly `nounwind`
 *      (never throw C++ exceptions or `longjmp` across any callback).
 *   2. Handshake: Verify `api->struct_size == sizeof(KalpaHostApi)` and
 *      `api->abi_version == KALPA_ABI_VERSION` before calling any slot.
 *   3. Load/Init: Call Slot 0 (`register_module`) with a static/persistent
 *      `KalpaModuleDesc`, then Slot 1 (`resolve_handle`) to cache `KalpaHandleId`s.
 *   4. Hot Frame Loop: Bevy invokes `KalpaSystemEntryFn`. Call Slot 2
 *      (`for_each_chunk`) to receive 64 B `KalpaChunkView` + 32 B `KalpaColView`
 *      batches (`KALPA_FOR_EACH_SEQ` or `KALPA_FOR_EACH_PAR`), Slot 4 (`res_ptr`)
 *      for POD singletons, Slot 5 (`entity_get`) for O(1) random lookup, and
 *      Slot 6 (`cmd_flush_or_grow`) when appending 16-byte-aligned commands to
 *      `chunk->cmd_buf`.
 *   5. Isolation & Unload: Stateful helper DLLs allocate strictly inside their
 *      ModHeap (Slots 7..=9); host reclaims all slabs in O(1) at `ModLifecycleFlush`.
 *
 * MINIMAL C99 GUEST WALKTHROUGH:
 *   static const KalpaHostApi *g_api = NULL;
 *   static KalpaHandleId g_transform_layout_res = 0;
 *
 *   static uint64_t move_chunk(const KalpaChunkView *chunk, void *user_data) {
 *       (void)user_data;
 *       const KalpaTransformLayout *tl = (const KalpaTransformLayout *)
 *           g_api->res_ptr(chunk->sys_ctx, 0, 0);
 *       const KalpaColView *t_col = &chunk->cols[0];
 *       for (size_t i = 0; i < chunk->len; ++i) {
 *           uint8_t *elem = t_col->ptr + i * tl->size;
 *           float *pos = (float *)(elem + tl->translation_offset);
 *           pos[1] += 0.01f;
 *           if (t_col->changed_ticks) {
 *               t_col->changed_ticks[i] = chunk->this_run_tick;
 *           }
 *       }
 *       return UINT64_C(1) << 0; // Column 0 dirty -> host bumps summary tick once.
 *   }
 */

#ifndef KALPA_ABI_H
#define KALPA_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Portable compile-time assertion working cleanly under both C99 and C11+. */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define KALPA_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define KALPA_CAT_IMPL(a, b) a##b
#define KALPA_CAT(a, b) KALPA_CAT_IMPL(a, b)
#define KALPA_STATIC_ASSERT(cond, msg) \
    typedef char KALPA_CAT(kalpa_static_assert_, __LINE__)[(cond) ? 1 : -1]
#endif

/* ============================================================================
 * 1. ABI Version, Status Codes & Opaque Host Context Pointers
 * ============================================================================ */

#define KALPA_ABI_VERSION           UINT32_C(0x00010000) /* Major 1, Minor 0 */
#define KALPA_HOST_API_SLOT_COUNT   13u                  /* Frozen slots 0..=12 */
/* Set on intra-module indices inside `KalpaComponentDesc.required_comps`. */
#define KALPA_LOCAL_COMP_HANDLE_BIT (UINT32_C(1) << 31)

typedef uint32_t KalpaResult;
enum {
    KALPA_OK                    = 0, /* Operation succeeded */
    KALPA_ERR_INVALID_ARG       = 1, /* Bad argument, alignment, or wire payload */
    KALPA_ERR_NULL_PTR          = 2, /* Unexpected null or misaligned pointer */
    KALPA_ERR_NOT_FOUND         = 3, /* Handle, symbol, or component not found */
    KALPA_ERR_OUT_OF_MEMORY     = 4, /* CmdBuf slab or ModHeap limit reached */
    KALPA_ERR_SCHEMA_MISMATCH   = 5, /* Component layout mismatch on live reload */
    KALPA_ERR_SCHEDULE_LEASED   = 6, /* Target schedule is currently executing */
    KALPA_ERR_UNSUPPORTED       = 7, /* Reserved or currently unsupported slot */
    KALPA_ERR_SIGNATURE_INVALID = 8, /* Ed25519 signature verification failed */
    KALPA_ERR_FAULT             = 9  /* Guest module triggered a runtime fault */
};

/* Opaque host-owned contexts: never dereference or persist beyond the active callback. */
typedef struct KalpaLoadCtx KalpaLoadCtx; /* Slot 0 (`register_module`) */
typedef struct KalpaHostCtx KalpaHostCtx; /* Slots 1 (`resolve_handle`) & 12 (`log_or_fault`) */
typedef struct KalpaSysCtx  KalpaSysCtx;  /* Slots 2..=6 & 11 (per-system / per-worker) */
typedef struct KalpaModCtx  KalpaModCtx;  /* Slots 7..=10 (per-module heap & tasks) */

/* ============================================================================
 * 2. Core POD Wire Primitives
 * ============================================================================ */

/* Borrowed UTF-8 byte slice (NOT NUL-terminated; `ptr` may be NULL only when `len == 0`). */
typedef struct KalpaStrView {
    const uint8_t *ptr;
    size_t len;
} KalpaStrView;

/* Fixed-capacity POD UTF-8 string (`N` MUST be a multiple of 4 so size == 4 + N, 0 padding). */
#define KALPA_DEFINE_INLINE_STR(N) \
    typedef struct KalpaInlineStr##N { \
        uint32_t len; \
        uint8_t bytes[N]; \
    } KalpaInlineStr##N

KALPA_DEFINE_INLINE_STR(32);
KALPA_DEFINE_INLINE_STR(64);
KALPA_DEFINE_INLINE_STR(128);

typedef uint32_t KalpaHandleId;   /* 1-based dense handle; 0 = invalid */
typedef uint64_t KalpaEntityBits; /* Exact Bevy `Entity::to_bits()`; 0 = invalid sentinel */

/*
 * WHY `struct Transform` IS INTENTIONALLY OMITTED FROM `kalpa_abi.h`:
 *   Bevy's `bevy::transform::components::Transform` is `#[repr(Rust)]` (NOT `#[repr(C)]`),
 *   so rustc reorders `Quat` (16-byte aligned) ahead of `Vec3` (4-byte aligned), and
 *   `-Zrandomize-layout` may permute fields arbitrarily across compiler builds.
 *   Hardcoding a C `struct Transform` would silently corrupt memory.
 *
 * HOW TO ACCESS `Transform` SAFELY FROM C/C++/ZIG/DLL GUESTS:
 *   1. Resolve the built-in read-only resource `"TransformLayout"` via Slot 1
 *      (`KALPA_RESOLVE_KIND_RES`) and declare it in `SystemDesc.resources`.
 *   2. Fetch `const KalpaTransformLayout *tl` via Slot 4 (`res_ptr(..., is_mut = 0)`).
 *   3. Read/write `translation` (`float[3]`), `rotation` (`float[4]` xyzw), and `scale`
 *      (`float[3]`) at `col_ptr + i * tl->size + tl->{translation,rotation,scale}_offset`.
 */
typedef struct KalpaTransformLayout {
    uint32_t size;               /* `sizeof(Transform)` in bytes (typically 48) */
    uint32_t align;              /* `alignof(Transform)` in bytes (typically 16) */
    uint32_t translation_offset; /* Byte offset of `Vec3 translation` */
    uint32_t rotation_offset;    /* Byte offset of `Quat rotation` */
    uint32_t scale_offset;       /* Byte offset of `Vec3 scale` */
    uint32_t _pad;               /* Explicit zero padding (`24 B`) */
} KalpaTransformLayout;

/* Fixed 8-byte header placed at offset 0 of every host `KalpaSysCtx` (`8 B`, align `4`). */
typedef struct KalpaSysCtxHeader {
    uint32_t obs_flags; /* `KALPA_OBS_CTX_STOP_PROPAGATE` */
    uint32_t _pad;      /* Explicit zero padding (`8 B`) */
} KalpaSysCtxHeader;

/* ============================================================================
 * 3. Query, Column, Execution, Registration & Log Bitflags
 * ============================================================================ */

/* Column access & storage flags (`KalpaColView.flags`, `KalpaQueryTermDesc.flags`). */
#define KALPA_COL_FLAG_READ      (UINT32_C(1) << 0)
#define KALPA_COL_FLAG_WRITE     (UINT32_C(1) << 1)
#define KALPA_COL_FLAG_UNTRACKED (UINT32_C(1) << 2)
#define KALPA_COL_FLAG_SPARSE    (UINT32_C(1) << 3) /* `ptr` is `uint8_t * const *` gather array */
#define KALPA_COL_FLAG_OPTIONAL  (UINT32_C(1) << 4) /* `ptr` is NULL when absent on archetype */

/* Query filter flags (upper bits, orthogonal to `KALPA_COL_FLAG_*`). */
#define KALPA_TERM_FILTER_WITH    (UINT32_C(1) << 8)
#define KALPA_TERM_FILTER_WITHOUT (UINT32_C(1) << 9)
#define KALPA_TERM_FILTER_CHANGED (UINT32_C(1) << 10)
#define KALPA_TERM_FILTER_ADDED   (UINT32_C(1) << 11)

/* Query kind (`KalpaQueryDesc.flags` & `KalpaChunkView.flags`). */
#define KALPA_QUERY_KIND_ECS             UINT32_C(0)
#define KALPA_QUERY_KIND_MESSAGE         (UINT32_C(1) << 0) /* Contiguous `DynamicMessageQueue` slice */
#define KALPA_QUERY_KIND_RELATION_TARGET (UINT32_C(1) << 1) /* Target-side relationship traversal */

/* Slot 2 (`for_each_chunk`) execution flags & `KalpaChunkCallbackFn` stop bit. */
#define KALPA_FOR_EACH_SEQ UINT32_C(0)        /* Sequential push on calling thread */
#define KALPA_FOR_EACH_PAR (UINT32_C(1) << 0) /* Parallel push across Bevy `ComputeTaskPool` */
#define KALPA_CHUNK_STOP   (UINT64_C(1) << 63)/* Bit 63 early-exit; bits 0..=62 stay dirty mask */

/* Component / declaration kind flags (`KalpaComponentDesc.flags`). */
#define KALPA_COMP_FLAG_DENSE        UINT32_C(0)
#define KALPA_COMP_FLAG_SPARSE       (UINT32_C(1) << 0)
#define KALPA_COMP_FLAG_RESOURCE     (UINT32_C(1) << 1)
#define KALPA_COMP_FLAG_GLOBAL_EVENT (UINT32_C(1) << 2)
#define KALPA_COMP_FLAG_MESSAGE      (UINT32_C(1) << 3)
#define KALPA_COMP_FLAG_RELATION     (UINT32_C(1) << 4)
#define KALPA_COMP_FLAG_STATE        (UINT32_C(1) << 5)
#define KALPA_COMP_FLAG_ENTITY_EVENT (UINT32_C(1) << 6)
#define KALPA_COMP_FLAG_OPAQUE_RES   (UINT32_C(1) << 7) /* Non-POD opaque host resource (Slot 4 only) */

/* Handle namespace passed to Slot 1 (`resolve_handle`). */
#define KALPA_RESOLVE_KIND_COMP  UINT32_C(0)
#define KALPA_RESOLVE_KIND_RES   UINT32_C(1)
#define KALPA_RESOLVE_KIND_EVENT UINT32_C(2)
#define KALPA_RESOLVE_KIND_MSG   UINT32_C(3)
#define KALPA_RESOLVE_KIND_REL   UINT32_C(4)
#define KALPA_RESOLVE_KIND_STATE UINT32_C(5)
#define KALPA_RESOLVE_KIND_FN    UINT32_C(6)

/* Log severity or fault signal passed to Slot 12 (`log_or_fault`). */
#define KALPA_LOG_LEVEL_TRACE UINT32_C(0)
#define KALPA_LOG_LEVEL_DEBUG UINT32_C(1)
#define KALPA_LOG_LEVEL_INFO  UINT32_C(2)
#define KALPA_LOG_LEVEL_WARN  UINT32_C(3)
#define KALPA_LOG_LEVEL_ERROR UINT32_C(4)
#define KALPA_LOG_LEVEL_FAULT UINT32_C(0xFF) /* Disarms faulting guest cleanly */

/* Complete POD field type tags (`0..=21`, paired with recursive FNV-1a `type_hash`). */
#define KALPA_FIELD_TYPE_BOOL       UINT32_C(0)
#define KALPA_FIELD_TYPE_U8         UINT32_C(1)
#define KALPA_FIELD_TYPE_I8         UINT32_C(2)
#define KALPA_FIELD_TYPE_U16        UINT32_C(3)
#define KALPA_FIELD_TYPE_I16        UINT32_C(4)
#define KALPA_FIELD_TYPE_U32        UINT32_C(5)
#define KALPA_FIELD_TYPE_I32        UINT32_C(6)
#define KALPA_FIELD_TYPE_U64        UINT32_C(7)
#define KALPA_FIELD_TYPE_I64        UINT32_C(8)
#define KALPA_FIELD_TYPE_F32        UINT32_C(9)
#define KALPA_FIELD_TYPE_F64        UINT32_C(10)
#define KALPA_FIELD_TYPE_VEC2       UINT32_C(11)
#define KALPA_FIELD_TYPE_VEC3       UINT32_C(12)
#define KALPA_FIELD_TYPE_VEC4       UINT32_C(13)
#define KALPA_FIELD_TYPE_QUAT       UINT32_C(14)
#define KALPA_FIELD_TYPE_MAT4       UINT32_C(15)
#define KALPA_FIELD_TYPE_ENTITY     UINT32_C(16)
#define KALPA_FIELD_TYPE_INLINE_STR UINT32_C(17)
#define KALPA_FIELD_TYPE_ARRAY      UINT32_C(18)
#define KALPA_FIELD_TYPE_STRUCT     UINT32_C(19)
#define KALPA_FIELD_TYPE_ENUM       UINT32_C(20)
#define KALPA_FIELD_TYPE_OPTION     UINT32_C(21)

/* System scheduling flags (`KalpaSystemDesc.flags`). */
#define KALPA_SYS_FLAG_PARALLEL  (UINT32_C(1) << 0)
#define KALPA_SYS_FLAG_ONCE_POST (UINT32_C(1) << 1) /* Permanent `OncePost` anchor */
#define KALPA_SYS_FLAG_ONCE_PRE  (UINT32_C(1) << 2) /* Permanent `OncePre` anchor */

/* Observer trigger flags (`KalpaObserverDesc.flags`). */
#define KALPA_OBS_FLAG_TEMPLATE  (UINT32_C(1) << 0) /* Per-entity observer template (`CmdOpcode::Observe`) */
#define KALPA_OBS_FLAG_ON_ADD    (UINT32_C(1) << 1) /* Bevy `Add<C>` lifecycle hook */
#define KALPA_OBS_FLAG_ON_REMOVE (UINT32_C(1) << 2) /* Bevy `Remove<C>` lifecycle hook */
#define KALPA_OBS_CTX_STOP_PROPAGATE (UINT32_C(1) << 0) /* Written to `KalpaSysCtxHeader.obs_flags` */

/* CmdBuf entity target encodings (`KalpaCmdHeader.flags` or payload `*_kind` bytes). */
#define KALPA_ENTITY_REF_ROOT     UINT8_C(0) /* No parent / global target */
#define KALPA_ENTITY_REF_EXISTING UINT8_C(1) /* Existing `KalpaEntityBits` */
#define KALPA_ENTITY_REF_TEMP     UINT8_C(2) /* 1-based `temp_slot` from earlier `SPAWN` */

/* Debug gizmo primitive discriminants (`KALPA_CMD_DEBUG_GIZMO`). */
#define KALPA_GIZMO_KIND_LINE   UINT8_C(0)
#define KALPA_GIZMO_KIND_SPHERE UINT8_C(1)
#define KALPA_GIZMO_KIND_AABB   UINT8_C(2)

/* ============================================================================
 * 4. Hot-Path Chunk & Command Buffer Views (Cache-Line Aligned)
 * ============================================================================ */

/*
 * Single query column view (`32 B` = half cache line, align `8`).
 *
 * Indexing element `i` (`0 <= i < chunk->len`):
 *   - Dense (`!(col->flags & KALPA_COL_FLAG_SPARSE)`):
 *       `uint8_t *elem = col->ptr + i * col->stride;`
 *   - Sparse (`col->flags & KALPA_COL_FLAG_SPARSE`):
 *       `uint8_t * const *gather = (uint8_t * const *)col->ptr;`
 *       `uint8_t *elem = gather[i];`
 *   - Optional (`col->flags & KALPA_COL_FLAG_OPTIONAL`):
 *       Check `col->ptr != NULL` before reading/writing this chunk.
 */
typedef struct KalpaColView {
    uint8_t *ptr;                /* Dense base ptr, or sparse gather array; NULL if absent optional */
    const uint32_t *added_ticks; /* Added-tick slice (NULL unless `KALPA_TERM_FILTER_ADDED`) */
    uint32_t *changed_ticks;     /* Changed-tick slice (NULL unless WRITE or FILTER_CHANGED) */
    uint32_t stride;             /* Element byte size */
    uint32_t flags;              /* `KALPA_COL_FLAG_* | KALPA_TERM_FILTER_*` */
} KalpaColView;

/*
 * 16-byte-aligned host-arena command buffer slab (`24 B`, align `8`).
 *
 * Before writing a record of `total_bytes` (a multiple of 16), verify
 * `cmd_buf->cap - cmd_buf->cursor >= total_bytes`; otherwise call Slot 6
 * (`cmd_flush_or_grow(chunk->sys_ctx, cmd_buf, total_bytes)`) and re-read
 * `ptr`, `cursor`, and `cap`.
 */
typedef struct KalpaCmdBuf {
    uint8_t *ptr;  /* 16-byte-aligned slab base pointer */
    size_t cursor; /* Bytes written (always 16-byte aligned between records) */
    size_t cap;    /* Total slab capacity in bytes */
} KalpaCmdBuf;

/*
 * Cache-line-sized query chunk pushed to `KalpaChunkCallbackFn` (`64 B`, align `8`).
 *
 * Covers one contiguous Bevy archetype table slice (or message queue slice
 * when `flags & KALPA_QUERY_KIND_MESSAGE`). `col_count` never exceeds 63
 * because bit 63 of the callback return value is `KALPA_CHUNK_STOP`.
 */
typedef struct KalpaChunkView {
    KalpaSysCtx *sys_ctx;            /* Per-worker context for nested Slot 4/5/6/11/12 calls */
    const KalpaEntityBits *entities; /* Contiguous `Table::entities()` slice (NULL for messages) */
    const KalpaColView *cols;        /* Array of `col_count` columns (`col_count <= 63`) */
    KalpaCmdBuf *cmd_buf;            /* Worker-local 16B-aligned deferred command slab */
    size_t len;                      /* Row count in this chunk */
    uint32_t col_count;              /* Column count (`<= 63`; bit 63 is `KALPA_CHUNK_STOP`) */
    uint32_t last_run_tick;          /* Bevy system `last_run` tick */
    uint32_t this_run_tick;          /* Bevy system `this_run` tick */
    uint32_t flags;                  /* `KALPA_QUERY_KIND_*` */
#if UINTPTR_MAX == UINT32_MAX
    uint32_t _wasm_pad;              /* Explicit 32-bit padding before 8 B `dirty_col_mask` */
#endif
    uint64_t dirty_col_mask;         /* Reserved pull-path dirty mask */
} KalpaChunkView;

/* ============================================================================
 * 5. Guest Callback Function Pointer Typedefs (All Strictly `nounwind`)
 * ============================================================================ */

/*
 * Invoked per chunk during Slot 2 (`for_each_chunk`).
 * Return bits `0..=62` for every column written (the host bumps Bevy's
 * `Column::get_summary_tick()` once per chunk), optionally OR'd with
 * `KALPA_CHUNK_STOP` (bit 63) to halt iteration early without losing dirty bits.
 */
typedef uint64_t (*KalpaChunkCallbackFn)(const KalpaChunkView *chunk, void *user_data);
/* Background task callback reserved for Slot 10 (`spawn_task`). */
typedef void (*KalpaTaskFn)(KalpaModCtx *mod_ctx, const uint8_t *args_ptr, size_t args_len);
/* System entry point invoked by the Bevy scheduler (`sys_ctx` scoped to call). */
typedef void (*KalpaSystemEntryFn)(KalpaSysCtx *sys_ctx);
/* Synchronous observer callback (`target == 0` for global events; `Add`/`Remove`/EntityEvent). */
typedef void (*KalpaObserverEntryFn)(
    KalpaSysCtx *sys_ctx,
    KalpaEntityBits target,
    const uint8_t *event_ptr,
    size_t event_len
);
/* Cross-module / helper DLL function invoked via Slot 11 (`call_exported`). */
typedef KalpaResult (*KalpaExportedEntryFn)(
    KalpaSysCtx *sys_ctx,
    const uint8_t *args_ptr,
    size_t args_len,
    uint8_t *ret_ptr,
    size_t ret_cap,
    size_t *out_ret_len
);

/* ============================================================================
 * 6. Declarative Module Registration Descriptors (Slot 0)
 * ============================================================================ */

/* Single POD field metadata (`40 B`, align `8`). Used for schema hashes and live resource migration. */
typedef struct KalpaFieldDesc {
    KalpaStrView name;
    uint64_t type_hash; /* FNV-1a 64-bit hash of canonical recursive type */
    uint32_t type_tag;  /* `KALPA_FIELD_TYPE_*` (`0..=21`) */
    uint32_t offset;
    uint32_t size;
    uint32_t align;
} KalpaFieldDesc;

/*
 * Component, resource, event, message, or relation descriptor (`64 B`, align `8`).
 * Note: Changing an existing `component` size/schema during hot-reload returns
 * `KALPA_ERR_SCHEMA_MISMATCH`; changing a `resource` schema migrates matching fields.
 */
typedef struct KalpaComponentDesc {
    KalpaStrView name;
    uint64_t schema_hash;
    const KalpaFieldDesc *fields;
    const uint8_t *default_bytes;        /* `size` bytes, or NULL for zero-init / ZST */
    const KalpaHandleId *required_comps; /* Local indices set `KALPA_LOCAL_COMP_HANDLE_BIT` */
    uint32_t size;
    uint32_t align;
    uint32_t flags;                      /* `KALPA_COMP_FLAG_*` */
    uint16_t field_count;
    uint16_t required_count;
#if UINTPTR_MAX == UINT32_MAX
    uint32_t _wasm_pad;
#endif
} KalpaComponentDesc;

/* Dynamic root state or substate descriptor (`48 B`, align `8`). */
typedef struct KalpaStateDesc {
    KalpaStrView name;
    KalpaStrView parent_state; /* Empty for root states; non-empty for substates */
    uint32_t parent_variant;
    uint32_t variant_count;
    uint32_t default_variant;
    uint32_t _pad;
} KalpaStateDesc;

/* Single query term (`8 B`, align `4`). */
typedef struct KalpaQueryTermDesc {
    KalpaHandleId component;
    uint32_t flags; /* `KALPA_COL_FLAG_* | KALPA_TERM_FILTER_*` */
} KalpaQueryTermDesc;

/* Declarative query (`16 B`, align `8`). Registered upfront for Bevy `FilteredAccessSet` soundness. */
typedef struct KalpaQueryDesc {
    const KalpaQueryTermDesc *terms;
    uint32_t term_count;
    uint32_t flags; /* `KALPA_QUERY_KIND_ECS`, `KALPA_QUERY_KIND_MESSAGE`, or `KALPA_QUERY_KIND_RELATION_TARGET` */
} KalpaQueryDesc;

/* User-data envelope passed to Slot 2 (`for_each_chunk`) for `KALPA_QUERY_KIND_RELATION_TARGET` (`16 B`, align `8`). */
typedef struct KalpaRelationTargetQueryEnv {
    KalpaEntityBits target_entity;
    void *inner_user_data;
#if UINTPTR_MAX == UINT32_MAX
    uint32_t _wasm_pad;
#endif
} KalpaRelationTargetQueryEnv;

/* Declarative resource read/write access (`8 B`, align `4`). */
typedef struct KalpaResourceAccessDesc {
    KalpaHandleId handle;
    uint32_t flags; /* `KALPA_COL_FLAG_READ` or `KALPA_COL_FLAG_WRITE` */
} KalpaResourceAccessDesc;

/*
 * Dynamic system descriptor (`128 B`, align `8`).
 * `schedule_name` accepts `"Startup"`, `"PreUpdate"`, `"Update"`, `"FixedUpdate"`,
 * `"PostUpdate"`, `"Last"`, `"OnEnter"`, or `"OnExit"`.
 */
typedef struct KalpaSystemDesc {
    KalpaStrView name;
    KalpaStrView schedule_name; /* Startup/PreUpdate/Update/FixedUpdate/PostUpdate/Last/OnEnter/OnExit */
    KalpaStrView set_name;
    KalpaStrView before_set;
    KalpaStrView after_set;
    KalpaSystemEntryFn entry_fn;
    const KalpaQueryDesc *queries;
    const KalpaResourceAccessDesc *resources;
    KalpaHandleId schedule_state_handle; /* Non-zero for OnEnter/OnExit */
    uint32_t schedule_state_variant;
    KalpaHandleId when_state_handle;     /* Non-zero for `run_if(in_state)` */
    uint32_t when_state_variant;
    uint16_t query_count;
    uint16_t res_count;
    uint32_t flags;                      /* `KALPA_SYS_FLAG_*` */
} KalpaSystemDesc;

/* Dynamic observer descriptor (`64 B`, align `8`). */
typedef struct KalpaObserverDesc {
    KalpaStrView name;
    KalpaHandleId event_handle;    /* Event handle (or component handle for ON_ADD / ON_REMOVE) */
    uint32_t query_count;
    KalpaEntityBits target_entity; /* 0 = global observer; non-zero = entity-targeted */
    KalpaObserverEntryFn entry_fn;
    const KalpaQueryDesc *queries;
    const KalpaResourceAccessDesc *resources;
    uint32_t res_count;
    uint32_t flags;                /* `KALPA_OBS_FLAG_*` */
#if UINTPTR_MAX == UINT32_MAX
    uint32_t _wasm_pad;
#endif
} KalpaObserverDesc;

/* Cross-module exported function descriptor (`32 B` on 64-bit, `24 B` on 32-bit, align `8`). */
typedef struct KalpaExportedFnDesc {
    KalpaStrView name;
    uint64_t sig_hash;
    KalpaExportedEntryFn func;
#if UINTPTR_MAX == UINT32_MAX
    uint32_t _wasm_pad;
#endif
} KalpaExportedFnDesc;

/* Top-level module manifest passed to Slot 0 (`88 B` on 64-bit, `56 B` on 32-bit). */
typedef struct KalpaModuleDesc {
    uint32_t struct_size; /* Must equal `sizeof(KalpaModuleDesc)` */
    uint32_t abi_version; /* Must equal `KALPA_ABI_VERSION` */
    KalpaStrView name;
    const KalpaComponentDesc *components;
    uint32_t component_count;
    uint32_t state_count;
    const KalpaStateDesc *states;
    const KalpaSystemDesc *systems;
    uint32_t system_count;
    uint32_t observer_count;
    const KalpaObserverDesc *observers;
    const KalpaExportedFnDesc *exports;
    uint32_t export_count;
#if UINTPTR_MAX != UINT32_MAX
    uint32_t _pad;
#endif
} KalpaModuleDesc;

/* ============================================================================
 * 7. Frozen 13-Slot Host API Table (Slots 0..=12, 112 B on 64-bit)
 * ============================================================================ */

typedef struct KalpaHostApi {
    uint32_t struct_size; /* Must equal `sizeof(KalpaHostApi)` (`112`) */
    uint32_t abi_version; /* Must equal `KALPA_ABI_VERSION` */

    /* Slot 0: Declarative module registration (init-time only). */
    KalpaResult (*register_module)(KalpaLoadCtx *load_ctx, const KalpaModuleDesc *desc);

    /* Slot 1: Init-time name/hash -> dense `KalpaHandleId` lookup (`KALPA_RESOLVE_KIND_*`). */
    KalpaResult (*resolve_handle)(
        const KalpaHostCtx *host_ctx,
        uint32_t kind,
        KalpaStrView name,
        uint64_t expected_hash,
        KalpaHandleId *out_id
    );

    /* Slot 2: Unified sequential (`FOR_EACH_SEQ`) & parallel (`FOR_EACH_PAR`) chunk push. */
    KalpaResult (*for_each_chunk)(
        KalpaSysCtx *sys_ctx,
        uint32_t query_idx,
        uint32_t flags,
        KalpaChunkCallbackFn cb,
        void *user_data
    );

    /* Slot 3: Reserved pull-iterator slot (returns `KALPA_ERR_UNSUPPORTED`). */
    KalpaResult (*iter_next_chunk)(
        KalpaSysCtx *sys_ctx,
        uint32_t query_idx,
        KalpaChunkView *out_chunk
    );

    /* Slot 4: Declared POD singleton resource pointer (`is_mut = 1` bumps change tick). */
    uint8_t *(*res_ptr)(KalpaSysCtx *sys_ctx, uint32_t res_idx, uint8_t is_mut);

    /* Slot 5: O(1) random entity component lookup (`is_mut = 1` stamps changed + summary tick). */
    uint8_t *(*entity_get)(
        KalpaSysCtx *sys_ctx,
        uint32_t query_idx,
        KalpaEntityBits entity,
        uint32_t term_idx,
        uint8_t is_mut
    );

    /* Slot 6: Grow or flush a worker-local 16B-aligned `KalpaCmdBuf` slab. */
    KalpaResult (*cmd_flush_or_grow)(
        KalpaSysCtx *sys_ctx,
        KalpaCmdBuf *cmd_buf,
        size_t min_bytes
    );

    /* Slots 7..=9: Per-module isolated heap (reclaimed in O(1) at `ModLifecycleFlush`). */
    uint8_t *(*mem_alloc)(KalpaModCtx *mod_ctx, size_t size, size_t align);
    uint8_t *(*mem_realloc)(
        KalpaModCtx *mod_ctx,
        uint8_t *ptr,
        size_t old_size,
        size_t align,
        size_t new_size
    );
    void (*mem_dealloc)(KalpaModCtx *mod_ctx, uint8_t *ptr, size_t size, size_t align);

    /* Slot 10: Reserved async task-pool slot (returns `KALPA_ERR_UNSUPPORTED`). */
    KalpaResult (*spawn_task)(
        KalpaModCtx *mod_ctx,
        uint32_t pool_kind,
        KalpaTaskFn task_fn,
        const uint8_t *args_ptr,
        size_t args_len
    );

    /* Slot 11: Synchronous cross-module / helper DLL call (zero per-call atomics). */
    KalpaResult (*call_exported)(
        KalpaSysCtx *sys_ctx,
        KalpaHandleId fn_handle,
        const uint8_t *args_ptr,
        size_t args_len,
        uint8_t *ret_ptr,
        size_t ret_cap,
        size_t *out_ret_len
    );

    /* Slot 12: Structured tracing log (`KALPA_LOG_LEVEL_*`) or fault trigger (`0xFF`). */
    void (*log_or_fault)(
        const KalpaHostCtx *host_ctx,
        uint32_t level,
        KalpaStrView target,
        KalpaStrView msg
    );
} KalpaHostApi;

/* ============================================================================
 * 8. 16-Byte-Aligned Command Buffer Framing & Opcodes (1..=14)
 * ============================================================================
 *
 * WIRE FRAME LAYOUT (every record starts at `offset % 16 == 0`):
 *   +0   KalpaCmdHeader (16 B): [opcode:u8, flags:u8, reserved:u16, payload_len:u32, aux:u64]
 *   +16  Opcode payload (`payload_len` bytes, padded to next 16-byte boundary with zeros)
 *
 * COMPONENT BLOCK LAYOUT (inside SPAWN, INSERT, INSERT_RES):
 *   +0   KalpaCmdCompHeader (16 B): [comp:u32, byte_len:u32, align:u32, _pad:u32]
 *   +16  Raw POD bytes (`byte_len` bytes, padded to next 16-byte boundary with zeros)
 *   Note: For SPAWN_BATCH, `byte_len == count * stride` (packed tightly at `stride`
 *   with 16-byte padding ONLY at the end of the whole column array).
 */

typedef struct KalpaCmdHeader {
    uint8_t opcode;       /* `KALPA_CMD_*` (`1..=14`) */
    uint8_t flags;        /* Opcode-specific flags (e.g. `KALPA_ENTITY_REF_*` or force bit) */
    uint16_t reserved;    /* Must be 0 */
    uint32_t payload_len; /* Exact payload length excluding trailing 16 B alignment pad */
    uint64_t aux;         /* Auxiliary metadata (0 when unused) */
} KalpaCmdHeader;

typedef struct KalpaCmdCompHeader {
    KalpaHandleId comp; /* Component or resource handle */
    uint32_t byte_len;  /* Exact byte length (`count * stride` for `KALPA_CMD_SPAWN_BATCH`) */
    uint32_t align;     /* Required component alignment */
    uint32_t _pad;      /* Explicit zero padding (`16 B`) */
} KalpaCmdCompHeader;

typedef struct KalpaCmdObservePayload {
    uint64_t target_ref;   /* `EntityBits` or 1-based `temp_slot` */
    uint32_t observer_idx; /* Module-local `KalpaObserverDesc` index */
    uint8_t target_kind;   /* `KALPA_ENTITY_REF_*` */
    uint8_t _pad[3];       /* Explicit zero padding (`16 B`) */
} KalpaCmdObservePayload;

enum {
    KALPA_CMD_SPAWN           = 1,  /* [parent_ref:u64, temp_slot:u32, comp_count:u32] + comps */
    KALPA_CMD_SPAWN_BATCH     = 2,  /* [count:u32, comp_count:u32, _pad:u64] + packed columns */
    KALPA_CMD_DESPAWN         = 3,  /* [entity_ref:u64, _pad:u64] (flags = ref_kind) */
    KALPA_CMD_INSERT          = 4,  /* [entity_ref:u64, comp_count:u32, _pad:u32] + comps */
    KALPA_CMD_REMOVE          = 5,  /* [entity_ref:u64, comp:u32, _pad:u32] */
    KALPA_CMD_INSERT_RES      = 6,  /* [KalpaCmdCompHeader (16 B), raw_bytes...] */
    KALPA_CMD_REMOVE_RES      = 7,  /* [res:u32, _pad:u32[3]] */
    KALPA_CMD_SET_STATE       = 8,  /* [state:u32, next_variant:u32, _pad:u64] (flags: force) */
    KALPA_CMD_TRIGGER         = 9,  /* [target_ref:u64, event:u32, byte_len:u32] + raw_bytes */
    KALPA_CMD_SEND_MSG        = 10, /* [msg:u32, byte_len:u32, _pad:u64] + raw_bytes */
    KALPA_CMD_OBSERVE         = 11, /* [target_ref:u64, observer_idx:u32, target_kind:u8, pad] */
    KALPA_CMD_ADD_RELATION    = 12, /* [src:u64, dst:u64, rel:u32, src_k:u8, dst_k:u8, pad] */
    KALPA_CMD_REMOVE_RELATION = 13, /* [src:u64, dst:u64, rel:u32, src_k:u8, dst_k:u8, pad] */
    KALPA_CMD_DEBUG_GIZMO     = 14  /* [kind:u8, pad[3], radius:f32, p0:f32[3], p1:f32[3], rgba] */
};

/* ============================================================================
 * 9. Compile-Time Size Parity Assertions (Must Match `crates/kalpa_abi`)
 * ============================================================================ */

#if UINTPTR_MAX == UINT32_MAX
KALPA_STATIC_ASSERT(sizeof(KalpaStrView) == 8, "KalpaStrView must be 8 B on 32-bit");
KALPA_STATIC_ASSERT(sizeof(KalpaColView) == 20, "KalpaColView must be 20 B on 32-bit");
KALPA_STATIC_ASSERT(sizeof(KalpaCmdBuf) == 12, "KalpaCmdBuf must be 12 B on 32-bit");
KALPA_STATIC_ASSERT(sizeof(KalpaChunkView) == 48, "KalpaChunkView must be 48 B on 32-bit");
KALPA_STATIC_ASSERT(sizeof(KalpaFieldDesc) == 32, "KalpaFieldDesc must be 32 B on 32-bit");
KALPA_STATIC_ASSERT(sizeof(KalpaComponentDesc) == 48, "KalpaComponentDesc must be 48 B on 32-bit");
KALPA_STATIC_ASSERT(sizeof(KalpaStateDesc) == 32, "KalpaStateDesc must be 32 B on 32-bit");
KALPA_STATIC_ASSERT(sizeof(KalpaQueryDesc) == 12, "KalpaQueryDesc must be 12 B on 32-bit");
KALPA_STATIC_ASSERT(sizeof(KalpaSystemDesc) == 76, "KalpaSystemDesc must be 76 B on 32-bit");
KALPA_STATIC_ASSERT(sizeof(KalpaObserverDesc) == 48, "KalpaObserverDesc must be 48 B on 32-bit");
KALPA_STATIC_ASSERT(sizeof(KalpaExportedFnDesc) == 24, "KalpaExportedFnDesc must be 24 B on 32-bit");
KALPA_STATIC_ASSERT(sizeof(KalpaModuleDesc) == 56, "KalpaModuleDesc must be 56 B on 32-bit");
KALPA_STATIC_ASSERT(sizeof(KalpaHostApi) == 60, "KalpaHostApi must be 60 B on 32-bit");
#else
KALPA_STATIC_ASSERT(sizeof(KalpaStrView) == 16, "KalpaStrView must be 16 B");
KALPA_STATIC_ASSERT(sizeof(KalpaColView) == 32, "KalpaColView must be 32 B");
KALPA_STATIC_ASSERT(sizeof(KalpaCmdBuf) == 24, "KalpaCmdBuf must be 24 B");
KALPA_STATIC_ASSERT(sizeof(KalpaChunkView) == 64, "KalpaChunkView must be 64 B");
KALPA_STATIC_ASSERT(sizeof(KalpaFieldDesc) == 40, "KalpaFieldDesc must be 40 B");
KALPA_STATIC_ASSERT(sizeof(KalpaComponentDesc) == 64, "KalpaComponentDesc must be 64 B");
KALPA_STATIC_ASSERT(sizeof(KalpaStateDesc) == 48, "KalpaStateDesc must be 48 B");
KALPA_STATIC_ASSERT(sizeof(KalpaQueryDesc) == 16, "KalpaQueryDesc must be 16 B");
KALPA_STATIC_ASSERT(sizeof(KalpaSystemDesc) == 128, "KalpaSystemDesc must be 128 B");
KALPA_STATIC_ASSERT(sizeof(KalpaObserverDesc) == 64, "KalpaObserverDesc must be 64 B");
KALPA_STATIC_ASSERT(sizeof(KalpaExportedFnDesc) == 32, "KalpaExportedFnDesc must be 32 B");
KALPA_STATIC_ASSERT(sizeof(KalpaModuleDesc) == 88, "KalpaModuleDesc must be 88 B");
KALPA_STATIC_ASSERT(sizeof(KalpaHostApi) == 112, "KalpaHostApi must be 112 B");
#endif
KALPA_STATIC_ASSERT(sizeof(KalpaInlineStr32) == 36, "KalpaInlineStr32 must be 36 B");
KALPA_STATIC_ASSERT(sizeof(KalpaInlineStr64) == 68, "KalpaInlineStr64 must be 68 B");
KALPA_STATIC_ASSERT(sizeof(KalpaInlineStr128) == 132, "KalpaInlineStr128 must be 132 B");
KALPA_STATIC_ASSERT(sizeof(KalpaTransformLayout) == 24, "KalpaTransformLayout must be 24 B");
KALPA_STATIC_ASSERT(sizeof(KalpaSysCtxHeader) == 8, "KalpaSysCtxHeader must be 8 B");
KALPA_STATIC_ASSERT(sizeof(KalpaQueryTermDesc) == 8, "KalpaQueryTermDesc must be 8 B");
KALPA_STATIC_ASSERT(sizeof(KalpaRelationTargetQueryEnv) == 16, "KalpaRelationTargetQueryEnv must be 16 B");
KALPA_STATIC_ASSERT(sizeof(KalpaResourceAccessDesc) == 8, "KalpaResourceAccessDesc must be 8 B");
KALPA_STATIC_ASSERT(sizeof(KalpaCmdHeader) == 16, "KalpaCmdHeader must be 16 B");
KALPA_STATIC_ASSERT(sizeof(KalpaCmdCompHeader) == 16, "KalpaCmdCompHeader must be 16 B");
KALPA_STATIC_ASSERT(sizeof(KalpaCmdObservePayload) == 16, "KalpaCmdObservePayload must be 16 B");

#ifdef __cplusplus
}
#endif

#endif /* KALPA_ABI_H */
