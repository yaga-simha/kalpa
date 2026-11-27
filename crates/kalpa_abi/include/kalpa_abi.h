#ifndef KALPA_ABI_H
#define KALPA_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define KALPA_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define KALPA_CAT_IMPL(a, b) a##b
#define KALPA_CAT(a, b) KALPA_CAT_IMPL(a, b)
#define KALPA_STATIC_ASSERT(cond, msg) typedef char KALPA_CAT(kalpa_static_assert_, __LINE__)[(cond) ? 1 : -1]
#endif

#define KALPA_ABI_VERSION UINT32_C(0x00010000)
#define KALPA_HOST_API_SLOT_COUNT 13u
#define KALPA_LOCAL_COMP_HANDLE_BIT (UINT32_C(1) << 31)

typedef uint32_t KalpaResult;
enum {
    KALPA_OK = 0,
    KALPA_ERR_INVALID_ARG = 1,
    KALPA_ERR_NULL_PTR = 2,
    KALPA_ERR_NOT_FOUND = 3,
    KALPA_ERR_OUT_OF_MEMORY = 4,
    KALPA_ERR_SCHEMA_MISMATCH = 5,
    KALPA_ERR_SCHEDULE_LEASED = 6,
    KALPA_ERR_UNSUPPORTED = 7,
    KALPA_ERR_SIGNATURE_INVALID = 8,
    KALPA_ERR_FAULT = 9
};

typedef struct KalpaLoadCtx KalpaLoadCtx;
typedef struct KalpaHostCtx KalpaHostCtx;
typedef struct KalpaSysCtx KalpaSysCtx;
typedef struct KalpaModCtx KalpaModCtx;

typedef struct KalpaStrView {
    const uint8_t *ptr;
    size_t len;
} KalpaStrView;

#define KALPA_DEFINE_INLINE_STR(N) \
    typedef struct KalpaInlineStr##N { \
        uint32_t len; \
        uint8_t bytes[N]; \
    } KalpaInlineStr##N

KALPA_DEFINE_INLINE_STR(32);
KALPA_DEFINE_INLINE_STR(64);
KALPA_DEFINE_INLINE_STR(128);

typedef uint32_t KalpaHandleId;
typedef uint64_t KalpaEntityBits;

/* Runtime layout descriptor for host-native #[repr(Rust)] Transform (never hardcode Transform in C99). */
typedef struct KalpaTransformLayout {
    uint32_t size;
    uint32_t align;
    uint32_t translation_offset;
    uint32_t rotation_offset;
    uint32_t scale_offset;
    uint32_t _pad;
} KalpaTransformLayout;

#define KALPA_COL_FLAG_READ      (UINT32_C(1) << 0)
#define KALPA_COL_FLAG_WRITE     (UINT32_C(1) << 1)
#define KALPA_COL_FLAG_UNTRACKED (UINT32_C(1) << 2)
#define KALPA_COL_FLAG_SPARSE    (UINT32_C(1) << 3)
#define KALPA_COL_FLAG_OPTIONAL  (UINT32_C(1) << 4)

#define KALPA_TERM_FILTER_WITH    (UINT32_C(1) << 8)
#define KALPA_TERM_FILTER_WITHOUT (UINT32_C(1) << 9)
#define KALPA_TERM_FILTER_CHANGED (UINT32_C(1) << 10)
#define KALPA_TERM_FILTER_ADDED   (UINT32_C(1) << 11)

#define KALPA_QUERY_KIND_ECS     UINT32_C(0)
#define KALPA_QUERY_KIND_MESSAGE (UINT32_C(1) << 0)

#define KALPA_FOR_EACH_SEQ UINT32_C(0)
#define KALPA_FOR_EACH_PAR (UINT32_C(1) << 0)
#define KALPA_CHUNK_STOP   (UINT64_C(1) << 63)

#define KALPA_COMP_FLAG_DENSE        UINT32_C(0)
#define KALPA_COMP_FLAG_SPARSE       (UINT32_C(1) << 0)
#define KALPA_COMP_FLAG_RESOURCE     (UINT32_C(1) << 1)
#define KALPA_COMP_FLAG_GLOBAL_EVENT (UINT32_C(1) << 2)
#define KALPA_COMP_FLAG_MESSAGE      (UINT32_C(1) << 3)
#define KALPA_COMP_FLAG_RELATION     (UINT32_C(1) << 4)
#define KALPA_COMP_FLAG_STATE        (UINT32_C(1) << 5)
#define KALPA_COMP_FLAG_ENTITY_EVENT (UINT32_C(1) << 6)

#define KALPA_RESOLVE_KIND_COMP  UINT32_C(0)
#define KALPA_RESOLVE_KIND_RES   UINT32_C(1)
#define KALPA_RESOLVE_KIND_EVENT UINT32_C(2)
#define KALPA_RESOLVE_KIND_MSG   UINT32_C(3)
#define KALPA_RESOLVE_KIND_REL   UINT32_C(4)
#define KALPA_RESOLVE_KIND_STATE UINT32_C(5)
#define KALPA_RESOLVE_KIND_FN    UINT32_C(6)

#define KALPA_LOG_LEVEL_TRACE UINT32_C(0)
#define KALPA_LOG_LEVEL_DEBUG UINT32_C(1)
#define KALPA_LOG_LEVEL_INFO  UINT32_C(2)
#define KALPA_LOG_LEVEL_WARN  UINT32_C(3)
#define KALPA_LOG_LEVEL_ERROR UINT32_C(4)
#define KALPA_LOG_LEVEL_FAULT UINT32_C(0xFF)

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

#define KALPA_SYS_FLAG_PARALLEL  (UINT32_C(1) << 0)
#define KALPA_SYS_FLAG_ONCE_POST (UINT32_C(1) << 1)
#define KALPA_SYS_FLAG_ONCE_PRE  (UINT32_C(1) << 2)

#define KALPA_OBS_FLAG_TEMPLATE  (UINT32_C(1) << 0)
#define KALPA_OBS_FLAG_ON_ADD    (UINT32_C(1) << 1)
#define KALPA_OBS_FLAG_ON_REMOVE (UINT32_C(1) << 2)

#define KALPA_ENTITY_REF_ROOT     UINT8_C(0)
#define KALPA_ENTITY_REF_EXISTING UINT8_C(1)
#define KALPA_ENTITY_REF_TEMP     UINT8_C(2)

#define KALPA_GIZMO_KIND_LINE   UINT8_C(0)
#define KALPA_GIZMO_KIND_SPHERE UINT8_C(1)
#define KALPA_GIZMO_KIND_AABB   UINT8_C(2)

typedef struct KalpaColView {
    uint8_t *ptr;
    const uint32_t *added_ticks;
    uint32_t *changed_ticks;
    uint32_t stride;
    uint32_t flags;
} KalpaColView;

typedef struct KalpaCmdBuf {
    uint8_t *ptr;
    size_t cursor;
    size_t cap;
} KalpaCmdBuf;

typedef struct KalpaChunkView {
    KalpaSysCtx *sys_ctx;
    const KalpaEntityBits *entities;
    const KalpaColView *cols;
    KalpaCmdBuf *cmd_buf;
    size_t len;
    uint32_t col_count;
    uint32_t last_run_tick;
    uint32_t this_run_tick;
    uint32_t flags;
    uint64_t dirty_col_mask;
} KalpaChunkView;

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

typedef struct KalpaFieldDesc {
    KalpaStrView name;
    uint64_t type_hash;
    uint32_t type_tag;
    uint32_t offset;
    uint32_t size;
    uint32_t align;
} KalpaFieldDesc;

typedef struct KalpaComponentDesc {
    KalpaStrView name;
    uint64_t schema_hash;
    const KalpaFieldDesc *fields;
    const uint8_t *default_bytes;
    const KalpaHandleId *required_comps;
    uint32_t size;
    uint32_t align;
    uint32_t flags;
    uint16_t field_count;
    uint16_t required_count;
} KalpaComponentDesc;

typedef struct KalpaStateDesc {
    KalpaStrView name;
    KalpaStrView parent_state;
    uint32_t parent_variant;
    uint32_t variant_count;
    uint32_t default_variant;
    uint32_t _pad;
} KalpaStateDesc;

typedef struct KalpaQueryTermDesc {
    KalpaHandleId component;
    uint32_t flags;
} KalpaQueryTermDesc;

typedef struct KalpaQueryDesc {
    const KalpaQueryTermDesc *terms;
    uint32_t term_count;
    uint32_t flags;
} KalpaQueryDesc;

typedef struct KalpaResourceAccessDesc {
    KalpaHandleId handle;
    uint32_t flags;
} KalpaResourceAccessDesc;

typedef struct KalpaSystemDesc {
    KalpaStrView name;
    KalpaStrView schedule_name;
    KalpaStrView set_name;
    KalpaStrView before_set;
    KalpaStrView after_set;
    KalpaSystemEntryFn entry_fn;
    const KalpaQueryDesc *queries;
    const KalpaResourceAccessDesc *resources;
    KalpaHandleId schedule_state_handle;
    uint32_t schedule_state_variant;
    KalpaHandleId when_state_handle;
    uint32_t when_state_variant;
    uint16_t query_count;
    uint16_t res_count;
    uint32_t flags;
} KalpaSystemDesc;

typedef struct KalpaObserverDesc {
    KalpaStrView name;
    KalpaHandleId event_handle;
    uint32_t query_count;
    KalpaEntityBits target_entity;
    KalpaObserverEntryFn entry_fn;
    const KalpaQueryDesc *queries;
    const KalpaResourceAccessDesc *resources;
    uint32_t res_count;
    uint32_t flags;
} KalpaObserverDesc;

typedef struct KalpaExportedFnDesc {
    KalpaStrView name;
    uint64_t sig_hash;
    KalpaExportedEntryFn func;
} KalpaExportedFnDesc;

typedef struct KalpaModuleDesc {
    uint32_t struct_size;
    uint32_t abi_version;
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

typedef struct KalpaHostApi {
    uint32_t struct_size;
    uint32_t abi_version;
    KalpaResult (*register_module)(KalpaLoadCtx *load_ctx, const KalpaModuleDesc *desc);
    KalpaResult (*resolve_handle)(
        const KalpaHostCtx *host_ctx,
        uint32_t kind,
        KalpaStrView name,
        uint64_t expected_hash,
        KalpaHandleId *out_id
    );
    KalpaResult (*for_each_chunk)(
        KalpaSysCtx *sys_ctx,
        uint32_t query_idx,
        uint32_t flags,
        KalpaChunkCallbackFn cb,
        void *user_data
    );
    KalpaResult (*iter_next_chunk)(
        KalpaSysCtx *sys_ctx,
        uint32_t query_idx,
        KalpaChunkView *out_chunk
    );
    uint8_t *(*res_ptr)(KalpaSysCtx *sys_ctx, uint32_t res_idx, uint8_t is_mut);
    uint8_t *(*entity_get)(
        KalpaSysCtx *sys_ctx,
        uint32_t query_idx,
        KalpaEntityBits entity,
        uint32_t term_idx,
        uint8_t is_mut
    );
    KalpaResult (*cmd_flush_or_grow)(
        KalpaSysCtx *sys_ctx,
        KalpaCmdBuf *cmd_buf,
        size_t min_bytes
    );
    uint8_t *(*mem_alloc)(KalpaModCtx *mod_ctx, size_t size, size_t align);
    uint8_t *(*mem_realloc)(
        KalpaModCtx *mod_ctx,
        uint8_t *ptr,
        size_t old_size,
        size_t align,
        size_t new_size
    );
    void (*mem_dealloc)(KalpaModCtx *mod_ctx, uint8_t *ptr, size_t size, size_t align);
    KalpaResult (*spawn_task)(
        KalpaModCtx *mod_ctx,
        uint32_t pool_kind,
        KalpaTaskFn task_fn,
        const uint8_t *args_ptr,
        size_t args_len
    );
    KalpaResult (*call_exported)(
        KalpaSysCtx *sys_ctx,
        KalpaHandleId fn_handle,
        const uint8_t *args_ptr,
        size_t args_len,
        uint8_t *ret_ptr,
        size_t ret_cap,
        size_t *out_ret_len
    );
    void (*log_or_fault)(
        const KalpaHostCtx *host_ctx,
        uint32_t level,
        KalpaStrView target,
        KalpaStrView msg
    );
} KalpaHostApi;

typedef struct KalpaCmdHeader {
    uint8_t opcode;
    uint8_t flags;
    uint16_t reserved;
    uint32_t payload_len;
    uint64_t aux;
} KalpaCmdHeader;

typedef struct KalpaCmdCompHeader {
    KalpaHandleId comp;
    uint32_t byte_len;
    uint32_t align;
    uint32_t _pad;
} KalpaCmdCompHeader;

enum {
    KALPA_CMD_SPAWN = 1,
    KALPA_CMD_SPAWN_BATCH = 2,
    KALPA_CMD_DESPAWN = 3,
    KALPA_CMD_INSERT = 4,
    KALPA_CMD_REMOVE = 5,
    KALPA_CMD_INSERT_RES = 6,
    KALPA_CMD_REMOVE_RES = 7,
    KALPA_CMD_SET_STATE = 8,
    KALPA_CMD_TRIGGER = 9,
    KALPA_CMD_SEND_MSG = 10,
    KALPA_CMD_OBSERVE = 11,
    KALPA_CMD_ADD_RELATION = 12,
    KALPA_CMD_REMOVE_RELATION = 13,
    KALPA_CMD_DEBUG_GIZMO = 14
};

KALPA_STATIC_ASSERT(sizeof(KalpaStrView) == 16, "KalpaStrView must be 16 B");
KALPA_STATIC_ASSERT(sizeof(KalpaInlineStr64) == 68, "KalpaInlineStr64 must be 68 B");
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
