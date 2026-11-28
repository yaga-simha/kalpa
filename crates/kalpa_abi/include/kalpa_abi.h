/*
 * ============================================================================
 * kalpa_abi.h — Frozen 13-Slot C99/C11 Narrow-Waist ABI for Kalpa
 * ============================================================================
 *
 * This header is the exact C99/C11 counterpart of `crates/kalpa_abi/src/{lib,cmd}.rs`.
 * Every struct has zero implicit padding and is verified by compile-time assertions
 * in both Rust (`assert_abi_layouts!`) and C (`KALPA_STATIC_ASSERT`).
 *
 * Target Assumptions:
 *   - 64-bit little-endian platform (`sizeof(void *) == 8`, `sizeof(size_t) == 8`).
 *   - All callbacks and host slots use the platform C calling convention and MUST NOT
 *     unwind / throw exceptions across the ABI boundary.
 *
 * Lifecycle Overview:
 *   1. Host loads module and supplies a `KalpaHostApi` (13 frozen slots, 0..=12).
 *   2. Module calls Slot 0 (`register_module`) with its declarative `KalpaModuleDesc`
 *      and Slot 1 (`resolve_handle`) to bind host/external handles.
 *   3. During frames, Bevy invokes registered `KalpaSystemEntryFn` callbacks:
 *        - Slot 2 (`for_each_chunk`) pushes 64 B `KalpaChunkView` + 32 B `KalpaColView`
 *          batches sequentially (`KALPA_FOR_EACH_SEQ`) or in parallel (`KALPA_FOR_EACH_PAR`).
 *        - Slot 4 (`res_ptr`) and Slot 5 (`entity_get`) expose declared resources & O(1) lookups.
 *        - Deferred structural edits (spawn/insert/despawn/state/events/messages) are
 *          written into 16-byte-aligned `KalpaCmdBuf` slabs (grown via Slot 6).
 *   4. Stateful helper DLLs allocate strictly inside their isolated ModHeap (Slots 7..=9);
 *      the host reclaims all slabs in O(1) at `ModLifecycleFlush` on unload.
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
    KALPA_ERR_UNSUPPORTED       = 7, /* Reserved/disabled slot in Run 1 */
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
#define KALPA_QUERY_KIND_ECS     UINT32_C(0)
#define KALPA_QUERY_KIND_MESSAGE (UINT32_C(1) << 0) /* Contiguous `DynamicMessageQueue` slice */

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
#define KALPA_OBS_FLAG_TEMPLATE  (UINT32_C(1) << 0) /* Reserved for future entity templates */
#define KALPA_OBS_FLAG_ON_ADD    (UINT32_C(1) << 1) /* Bevy `Add<C>` lifecycle hook */
#define KALPA_OBS_FLAG_ON_REMOVE (UINT32_C(1) << 2) /* Bevy `Remove<C>` lifecycle hook */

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

/* Single query column view (`32 B` = half cache line, align `8`). */
typedef struct KalpaColView {
    uint8_t *ptr;                /* Dense base ptr, or sparse gather array; NULL if absent optional */
    const uint32_t *added_ticks; /* Added-tick slice (NULL unless `KALPA_TERM_FILTER_ADDED`) */
    uint32_t *changed_ticks;     /* Changed-tick slice (NULL unless WRITE or FILTER_CHANGED) */
    uint32_t stride;             /* Element byte size */
    uint32_t flags;              /* `KALPA_COL_FLAG_* | KALPA_TERM_FILTER_*` */
} KalpaColView;

/* 16-byte-aligned host-arena command buffer slab (`24 B`, align `8`). */
typedef struct KalpaCmdBuf {
    uint8_t *ptr;  /* 16-byte-aligned slab base pointer */
    size_t cursor; /* Bytes written (always 16-byte aligned between records) */
    size_t cap;    /* Total slab capacity in bytes */
} KalpaCmdBuf;

/* Cache-line-sized query chunk pushed to `KalpaChunkCallbackFn` (`64 B`, align `8`). */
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
    uint64_t dirty_col_mask;         /* Reserved pull-path dirty mask */
} KalpaChunkView;

/* ============================================================================
 * 5. Guest Callback Function Pointer Typedefs (All Strictly `nounwind`)
 * ============================================================================ */

/* Returns dirty column mask in bits `0..=62`, optionally OR'd with `KALPA_CHUNK_STOP` (bit 63). */
typedef uint64_t (*KalpaChunkCallbackFn)(const KalpaChunkView *chunk, void *user_data);
typedef void (*KalpaTaskFn)(KalpaModCtx *mod_ctx, const uint8_t *args_ptr, size_t args_len);
typedef void (*KalpaSystemEntryFn)(KalpaSysCtx *sys_ctx);
typedef void (*KalpaObserverEntryFn)(
    KalpaSysCtx *sys_ctx,
    KalpaEntityBits target,
    const uint8_t *event_ptr,
    size_t event_len
);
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

/* Single POD field metadata (`40 B`, align `8`). */
typedef struct KalpaFieldDesc {
    KalpaStrView name;
    uint64_t type_hash; /* FNV-1a 64-bit hash of canonical recursive type */
    uint32_t type_tag;  /* `KALPA_FIELD_TYPE_*` (`0..=21`) */
    uint32_t offset;
    uint32_t size;
    uint32_t align;
} KalpaFieldDesc;

/* Component, resource, event, message, or relation descriptor (`64 B`, align `8`). */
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

/* Declarative query (`16 B`, align `8`). */
typedef struct KalpaQueryDesc {
    const KalpaQueryTermDesc *terms;
    uint32_t term_count;
    uint32_t flags; /* `KALPA_QUERY_KIND_ECS` or `KALPA_QUERY_KIND_MESSAGE` */
} KalpaQueryDesc;

/* Declarative resource read/write access (`8 B`, align `4`). */
typedef struct KalpaResourceAccessDesc {
    KalpaHandleId handle;
    uint32_t flags; /* `KALPA_COL_FLAG_READ` or `KALPA_COL_FLAG_WRITE` */
} KalpaResourceAccessDesc;

/* Dynamic system descriptor (`128 B`, align `8`). */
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
} KalpaObserverDesc;

/* Cross-module exported function descriptor (`32 B`, align `8`). */
typedef struct KalpaExportedFnDesc {
    KalpaStrView name;
    uint64_t sig_hash;
    KalpaExportedEntryFn func;
} KalpaExportedFnDesc;

/* Top-level module manifest passed to Slot 0 (`88 B`, align `8`). */
typedef struct KalpaModuleDesc {
    uint32_t struct_size; /* Must equal `sizeof(KalpaModuleDesc)` (`88`) */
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
    uint32_t _pad;
} KalpaModuleDesc;

/* ============================================================================
 * 7. Frozen 13-Slot Host API Table (Slots 0..=12, 112 B on 64-bit)
 * ============================================================================ */

typedef struct KalpaHostApi {
    uint32_t struct_size; /* Must equal `sizeof(KalpaHostApi)` (`112`) */
    uint32_t abi_version; /* Must equal `KALPA_ABI_VERSION` */

    /* Slot 0: Declarative module registration. */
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

    /* Slot 3: Reserved pull-iterator slot (returns `KALPA_ERR_UNSUPPORTED` in Run 1). */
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

    /* Slot 10: Reserved async task-pool slot (returns `KALPA_ERR_UNSUPPORTED` in Run 1). */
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
 * Every command record starts on a 16-byte offset with `KalpaCmdHeader` (16 B),
 * followed by `payload_len` bytes padded up to the next 16-byte boundary.
 * Component payloads inside SPAWN / SPAWN_BATCH / INSERT / INSERT_RES each start
 * after a 16 B `KalpaCmdCompHeader`, guaranteeing 16-byte alignment for zero-copy
 * Bevy insertion.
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

KALPA_STATIC_ASSERT(sizeof(KalpaStrView) == 16, "KalpaStrView must be 16 B");
KALPA_STATIC_ASSERT(sizeof(KalpaInlineStr32) == 36, "KalpaInlineStr32 must be 36 B");
KALPA_STATIC_ASSERT(sizeof(KalpaInlineStr64) == 68, "KalpaInlineStr64 must be 68 B");
KALPA_STATIC_ASSERT(sizeof(KalpaInlineStr128) == 132, "KalpaInlineStr128 must be 132 B");
KALPA_STATIC_ASSERT(sizeof(KalpaTransformLayout) == 24, "KalpaTransformLayout must be 24 B");
KALPA_STATIC_ASSERT(sizeof(KalpaColView) == 32, "KalpaColView must be 32 B");
KALPA_STATIC_ASSERT(sizeof(KalpaCmdBuf) == 24, "KalpaCmdBuf must be 24 B");
KALPA_STATIC_ASSERT(sizeof(KalpaChunkView) == 64, "KalpaChunkView must be 64 B");
KALPA_STATIC_ASSERT(sizeof(KalpaFieldDesc) == 40, "KalpaFieldDesc must be 40 B");
KALPA_STATIC_ASSERT(sizeof(KalpaComponentDesc) == 64, "KalpaComponentDesc must be 64 B");
KALPA_STATIC_ASSERT(sizeof(KalpaStateDesc) == 48, "KalpaStateDesc must be 48 B");
KALPA_STATIC_ASSERT(sizeof(KalpaQueryTermDesc) == 8, "KalpaQueryTermDesc must be 8 B");
KALPA_STATIC_ASSERT(sizeof(KalpaQueryDesc) == 16, "KalpaQueryDesc must be 16 B");
KALPA_STATIC_ASSERT(sizeof(KalpaResourceAccessDesc) == 8, "KalpaResourceAccessDesc must be 8 B");
KALPA_STATIC_ASSERT(sizeof(KalpaSystemDesc) == 128, "KalpaSystemDesc must be 128 B");
KALPA_STATIC_ASSERT(sizeof(KalpaObserverDesc) == 64, "KalpaObserverDesc must be 64 B");
KALPA_STATIC_ASSERT(sizeof(KalpaExportedFnDesc) == 32, "KalpaExportedFnDesc must be 32 B");
KALPA_STATIC_ASSERT(sizeof(KalpaModuleDesc) == 88, "KalpaModuleDesc must be 88 B");
KALPA_STATIC_ASSERT(sizeof(KalpaHostApi) == 112, "KalpaHostApi must be 112 B");
KALPA_STATIC_ASSERT(sizeof(KalpaCmdHeader) == 16, "KalpaCmdHeader must be 16 B");
KALPA_STATIC_ASSERT(sizeof(KalpaCmdCompHeader) == 16, "KalpaCmdCompHeader must be 16 B");

#ifdef __cplusplus
}
#endif

#endif /* KALPA_ABI_H */
