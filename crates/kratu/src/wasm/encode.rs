//! Pure-Rust WebAssembly 2.0 binary encoder (`#![forbid(unsafe_code)]`, zero external deps).
//!
//! Emits compact `.wasm` modules targeting the browser's native `WebAssembly.Module` /
//! `WebAssembly.Instance` engine using standard LEB128 encoding, `dylink.0` shared linear memory
//! (`env.memory`) and shared indirect function table (`env.__indirect_function_table`), and
//! non-trapping float-to-int (`0xFC`) opcodes.

/// WebAssembly value type.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum ValType {
    I32 = 0x7F,
    I64 = 0x7E,
    F32 = 0x7D,
    F64 = 0x7C,
}

/// WebAssembly function type signature `(params) -> (results)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FuncType {
    pub(crate) params: Vec<ValType>,
    pub(crate) results: Vec<ValType>,
}

/// Appends an unsigned LEB128 integer to `out`.
pub(crate) fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Appends a signed LEB128 `i32` to `out`.
pub(crate) fn push_sleb128_i32(out: &mut Vec<u8>, mut val: i32) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        out.push(if done { byte } else { byte | 0x80 });
        if done {
            break;
        }
    }
}

/// Appends a signed LEB128 `i64` to `out`.
pub(crate) fn push_sleb128_i64(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        out.push(if done { byte } else { byte | 0x80 });
        if done {
            break;
        }
    }
}

/// Appends a length-prefixed UTF-8 WASM name.
pub(crate) fn push_name(out: &mut Vec<u8>, s: &str) {
    push_uleb128(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

/// Appends a section `(id, payload)` to a WASM module buffer.
fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_uleb128(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

/// Imported symbol kind for the WASM Import Section (`0x02`).
pub(crate) enum WasmImport {
    Func {
        module: String,
        name: String,
        type_idx: u32,
    },
    Memory {
        module: String,
        name: String,
        min_pages: u32,
    },
    Table {
        module: String,
        name: String,
        min_elems: u32,
    },
    Global {
        module: String,
        name: String,
        val_type: ValType,
        mutable: bool,
    },
}

/// Complete WebAssembly binary module builder (`type`, `import`, `function`, `export`, `element`, `code`, `data`).
#[derive(Default)]
pub(crate) struct WasmModuleBuilder {
    pub(crate) types: Vec<FuncType>,
    pub(crate) imports: Vec<WasmImport>,
    pub(crate) func_type_indices: Vec<u32>,
    pub(crate) exports: Vec<(String, u8, u32)>,
    pub(crate) elem_table_base_global: u32,
    pub(crate) elem_func_indices: Vec<u32>,
    pub(crate) codes: Vec<Vec<u8>>,
    pub(crate) data_mem_base_global: u32,
    pub(crate) data_bytes: Vec<u8>,
    pub(crate) dylink_mem_size: u32,
    pub(crate) dylink_table_size: u32,
}

impl WasmModuleBuilder {
    /// Interns a [`FuncType`] and returns its type index.
    pub(crate) fn intern_type(&mut self, params: &[ValType], results: &[ValType]) -> u32 {
        let ft = FuncType {
            params: params.to_vec(),
            results: results.to_vec(),
        };
        if let Some(idx) = self.types.iter().position(|t| t == &ft) {
            return idx as u32;
        }
        let idx = self.types.len() as u32;
        self.types.push(ft);
        idx
    }

    /// Serializes the module to a valid WebAssembly 2.0 binary byte vector.
    pub(crate) fn finish(self) -> Vec<u8> {
        let code_est: usize = self.codes.iter().map(|b| b.len() + 5).sum();
        let mut out = Vec::with_capacity(code_est + self.data_bytes.len() + 512);
        out.extend_from_slice(b"\0asm\x01\0\0\0");
        let mut sec = Vec::with_capacity(code_est.max(self.data_bytes.len() + 16).max(256));

        // Custom section "dylink.0" (section id 0) advertising mem_size/table_size.
        {
            sec.clear();
            push_name(&mut sec, "dylink.0");
            // WASM_DYLINK_MEM_INFO = 1
            sec.push(1);
            let mut info = Vec::with_capacity(16);
            push_uleb128(&mut info, u64::from(self.dylink_mem_size));
            push_uleb128(&mut info, 4); // alignment log2 (16 B)
            push_uleb128(&mut info, u64::from(self.dylink_table_size));
            push_uleb128(&mut info, 0); // table alignment log2
            push_uleb128(&mut sec, info.len() as u64);
            sec.extend_from_slice(&info);
            push_section(&mut out, 0, &sec);
        }

        // Section 1: Type
        if !self.types.is_empty() {
            sec.clear();
            push_uleb128(&mut sec, self.types.len() as u64);
            for t in &self.types {
                sec.push(0x60);
                push_uleb128(&mut sec, t.params.len() as u64);
                for &p in &t.params {
                    sec.push(p as u8);
                }
                push_uleb128(&mut sec, t.results.len() as u64);
                for &r in &t.results {
                    sec.push(r as u8);
                }
            }
            push_section(&mut out, 1, &sec);
        }

        // Section 2: Import
        if !self.imports.is_empty() {
            sec.clear();
            push_uleb128(&mut sec, self.imports.len() as u64);
            for imp in &self.imports {
                match imp {
                    WasmImport::Func {
                        module,
                        name,
                        type_idx,
                    } => {
                        push_name(&mut sec, module);
                        push_name(&mut sec, name);
                        sec.push(0x00);
                        push_uleb128(&mut sec, u64::from(*type_idx));
                    }
                    WasmImport::Table {
                        module,
                        name,
                        min_elems,
                    } => {
                        push_name(&mut sec, module);
                        push_name(&mut sec, name);
                        sec.push(0x01);
                        sec.push(0x70); // funcref
                        sec.push(0x00); // min only
                        push_uleb128(&mut sec, u64::from(*min_elems));
                    }
                    WasmImport::Memory {
                        module,
                        name,
                        min_pages,
                    } => {
                        push_name(&mut sec, module);
                        push_name(&mut sec, name);
                        sec.push(0x02);
                        sec.push(0x00); // min only
                        push_uleb128(&mut sec, u64::from(*min_pages));
                    }
                    WasmImport::Global {
                        module,
                        name,
                        val_type,
                        mutable,
                    } => {
                        push_name(&mut sec, module);
                        push_name(&mut sec, name);
                        sec.push(0x03);
                        sec.push(*val_type as u8);
                        sec.push(u8::from(*mutable));
                    }
                }
            }
            push_section(&mut out, 2, &sec);
        }

        // Section 3: Function
        if !self.func_type_indices.is_empty() {
            sec.clear();
            push_uleb128(&mut sec, self.func_type_indices.len() as u64);
            for &tidx in &self.func_type_indices {
                push_uleb128(&mut sec, u64::from(tidx));
            }
            push_section(&mut out, 3, &sec);
        }

        // Section 7: Export
        if !self.exports.is_empty() {
            sec.clear();
            push_uleb128(&mut sec, self.exports.len() as u64);
            for (name, kind, idx) in &self.exports {
                push_name(&mut sec, name);
                sec.push(*kind);
                push_uleb128(&mut sec, u64::from(*idx));
            }
            push_section(&mut out, 7, &sec);
        }

        // Section 9: Element (active segment initializing table slots at global.get $__table_base)
        if !self.elem_func_indices.is_empty() {
            sec.clear();
            push_uleb128(&mut sec, 1); // 1 active element segment
            sec.push(0x00); // table 0, active, funcidx vec
            sec.push(0x23); // global.get
            push_uleb128(&mut sec, u64::from(self.elem_table_base_global));
            sec.push(0x0B); // end
            push_uleb128(&mut sec, self.elem_func_indices.len() as u64);
            for &fidx in &self.elem_func_indices {
                push_uleb128(&mut sec, u64::from(fidx));
            }
            push_section(&mut out, 9, &sec);
        }

        // Section 10: Code
        if !self.codes.is_empty() {
            sec.clear();
            push_uleb128(&mut sec, self.codes.len() as u64);
            for body in &self.codes {
                push_uleb128(&mut sec, body.len() as u64);
                sec.extend_from_slice(body);
            }
            push_section(&mut out, 10, &sec);
        }

        // Section 11: Data (1 active segment placed at global.get $__memory_base)
        if !self.data_bytes.is_empty() {
            sec.clear();
            push_uleb128(&mut sec, 1);
            sec.push(0x00); // active, memory 0
            sec.push(0x23); // global.get
            push_uleb128(&mut sec, u64::from(self.data_mem_base_global));
            sec.push(0x0B); // end
            push_uleb128(&mut sec, self.data_bytes.len() as u64);
            sec.extend_from_slice(&self.data_bytes);
            push_section(&mut out, 11, &sec);
        }

        out
    }
}

/// Compact bytecode stream builder for a single WebAssembly function body.
pub(crate) struct FuncBody {
    param_count: u32,
    locals: Vec<ValType>,
    pub(crate) code: Vec<u8>,
}

impl FuncBody {
    pub(crate) fn new(param_count: u32) -> Self {
        Self {
            param_count,
            locals: Vec::with_capacity(16),
            code: Vec::with_capacity(256),
        }
    }

    /// Declares a local variable of `ty` and returns its local index.
    pub(crate) fn local(&mut self, ty: ValType) -> u32 {
        let idx = self.param_count + self.locals.len() as u32;
        self.locals.push(ty);
        idx
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        self.code.push(0x0B); // function end
        let mut out = Vec::with_capacity(self.code.len() + 32);
        // Group consecutive identical local types for compact encoding.
        let mut runs: Vec<(u32, ValType)> = Vec::new();
        for &ty in &self.locals {
            if let Some((cnt, prev)) = runs.last_mut()
                && *prev == ty
            {
                *cnt += 1;
            } else {
                runs.push((1, ty));
            }
        }
        push_uleb128(&mut out, runs.len() as u64);
        for (cnt, ty) in runs {
            push_uleb128(&mut out, u64::from(cnt));
            out.push(ty as u8);
        }
        out.extend_from_slice(&self.code);
        out
    }

    // --- Control Flow ---
    pub(crate) fn block_void(&mut self) {
        self.code.extend_from_slice(&[0x02, 0x40]);
    }
    pub(crate) fn loop_void(&mut self) {
        self.code.extend_from_slice(&[0x03, 0x40]);
    }
    pub(crate) fn if_void(&mut self) {
        self.code.extend_from_slice(&[0x04, 0x40]);
    }
    pub(crate) fn if_val(&mut self, ty: ValType) {
        self.code.extend_from_slice(&[0x04, ty as u8]);
    }
    pub(crate) fn else_(&mut self) {
        self.code.push(0x05);
    }
    pub(crate) fn end(&mut self) {
        self.code.push(0x0B);
    }
    pub(crate) fn br(&mut self, depth: u32) {
        self.code.push(0x0C);
        push_uleb128(&mut self.code, u64::from(depth));
    }
    pub(crate) fn br_if(&mut self, depth: u32) {
        self.code.push(0x0D);
        push_uleb128(&mut self.code, u64::from(depth));
    }
    pub(crate) fn ret(&mut self) {
        self.code.push(0x0F);
    }
    pub(crate) fn call(&mut self, func_idx: u32) {
        self.code.push(0x10);
        push_uleb128(&mut self.code, u64::from(func_idx));
    }
    pub(crate) fn call_indirect(&mut self, type_idx: u32) {
        self.code.push(0x11);
        push_uleb128(&mut self.code, u64::from(type_idx));
        self.code.push(0x00); // table 0
    }
    pub(crate) fn drop_(&mut self) {
        self.code.push(0x1A);
    }

    // --- Locals & Globals ---
    pub(crate) fn local_get(&mut self, idx: u32) {
        self.code.push(0x20);
        push_uleb128(&mut self.code, u64::from(idx));
    }
    pub(crate) fn local_set(&mut self, idx: u32) {
        self.code.push(0x21);
        push_uleb128(&mut self.code, u64::from(idx));
    }
    pub(crate) fn local_tee(&mut self, idx: u32) {
        self.code.push(0x22);
        push_uleb128(&mut self.code, u64::from(idx));
    }
    pub(crate) fn global_get(&mut self, idx: u32) {
        self.code.push(0x23);
        push_uleb128(&mut self.code, u64::from(idx));
    }
    pub(crate) fn global_set(&mut self, idx: u32) {
        self.code.push(0x24);
        push_uleb128(&mut self.code, u64::from(idx));
    }

    // --- Memory (align=0 -> unaligned-safe byte access; WASM linear memory supports unaligned loads/stores) ---
    fn mem_op(&mut self, op: u8, offset: u32) {
        self.code.push(op);
        self.code.push(0x00); // align 2^0 = 1 (always safe for any pointer offset)
        push_uleb128(&mut self.code, u64::from(offset));
    }
    pub(crate) fn i32_load(&mut self, offset: u32) {
        self.mem_op(0x28, offset);
    }
    pub(crate) fn i64_load(&mut self, offset: u32) {
        self.mem_op(0x29, offset);
    }
    pub(crate) fn f32_load(&mut self, offset: u32) {
        self.mem_op(0x2A, offset);
    }
    pub(crate) fn f64_load(&mut self, offset: u32) {
        self.mem_op(0x2B, offset);
    }
    pub(crate) fn i32_load8_s(&mut self, offset: u32) {
        self.mem_op(0x2C, offset);
    }
    pub(crate) fn i32_load8_u(&mut self, offset: u32) {
        self.mem_op(0x2D, offset);
    }
    pub(crate) fn i32_load16_s(&mut self, offset: u32) {
        self.mem_op(0x2E, offset);
    }
    pub(crate) fn i32_load16_u(&mut self, offset: u32) {
        self.mem_op(0x2F, offset);
    }
    pub(crate) fn i32_store(&mut self, offset: u32) {
        self.mem_op(0x36, offset);
    }
    pub(crate) fn i64_store(&mut self, offset: u32) {
        self.mem_op(0x37, offset);
    }
    pub(crate) fn f32_store(&mut self, offset: u32) {
        self.mem_op(0x38, offset);
    }
    pub(crate) fn f64_store(&mut self, offset: u32) {
        self.mem_op(0x39, offset);
    }
    pub(crate) fn i32_store8(&mut self, offset: u32) {
        self.mem_op(0x3A, offset);
    }
    pub(crate) fn i32_store16(&mut self, offset: u32) {
        self.mem_op(0x3B, offset);
    }

    // --- Constants ---
    pub(crate) fn i32_const(&mut self, v: i32) {
        self.code.push(0x41);
        push_sleb128_i32(&mut self.code, v);
    }
    pub(crate) fn i64_const(&mut self, v: i64) {
        self.code.push(0x42);
        push_sleb128_i64(&mut self.code, v);
    }
    pub(crate) fn f32_const(&mut self, v: f32) {
        self.code.push(0x43);
        self.code.extend_from_slice(&v.to_le_bytes());
    }
    pub(crate) fn f64_const(&mut self, v: f64) {
        self.code.push(0x44);
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    // --- Scalar Arithmetic / Comparison / Conversions ---
    pub(crate) fn op(&mut self, opcode: u8) {
        self.code.push(opcode);
    }

    /// Emits a `0xFC <subopcode>` misc opcode (used for saturating float-to-int conversions).
    pub(crate) fn op_fc(&mut self, sub: u32) {
        self.code.push(0xFC);
        push_uleb128(&mut self.code, u64::from(sub));
    }
}
