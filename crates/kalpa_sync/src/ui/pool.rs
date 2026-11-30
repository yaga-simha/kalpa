//! Generational host-managed [`UiPool`] (`COMP_FLAG_OPAQUE_RES`) for variable-length UI text
//! and unbounded option/swatch/gradient/shadow slices.
#![forbid(unsafe_code)]

use bevy_ecs::prelude::*;
use kalpa_abi::InlineStr;

use crate::ui::layout::UiVal;

/// POD opaque handle (`4 B`, align `4`) referencing a UTF-8 string slot inside [`UiPool`].
/// `id == 0` represents the null / none handle.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct UiTextHandle {
    /// Packed `(generation << 16) | (index + 1)` identifier (`0` = empty/invalid).
    pub id: u32,
}

impl UiTextHandle {
    /// Null/empty text handle (`0`).
    pub const NONE: Self = Self { id: 0 };

    #[inline]
    pub(crate) fn pack(index: u16, generation: u16) -> Self {
        Self {
            id: ((u32::from(generation.max(1))) << 16) | u32::from(index.wrapping_add(1)),
        }
    }

    #[inline]
    pub(crate) fn unpack(self) -> Option<(usize, u16)> {
        if self.id == 0 {
            return None;
        }
        let low = (self.id & 0xFFFF) as u16;
        if low == 0 {
            return None;
        }
        let index = (low - 1) as usize;
        let slot_gen = (self.id >> 16) as u16;
        Some((index, slot_gen))
    }
}

/// POD opaque handle (`4 B`, align `4`) referencing a dynamic UI slice inside [`UiPool`].
/// `id == 0` represents the null / none handle.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct UiSliceHandle {
    /// Packed `(generation << 16) | (index + 1)` identifier (`0` = empty/invalid).
    pub id: u32,
}

impl UiSliceHandle {
    /// Null/empty slice handle (`0`).
    pub const NONE: Self = Self { id: 0 };

    #[inline]
    pub(crate) fn pack(index: u16, generation: u16) -> Self {
        Self {
            id: ((u32::from(generation.max(1))) << 16) | u32::from(index.wrapping_add(1)),
        }
    }

    #[inline]
    pub(crate) fn unpack(self) -> Option<(usize, u16)> {
        if self.id == 0 {
            return None;
        }
        let low = (self.id & 0xFFFF) as u16;
        if low == 0 {
            return None;
        }
        let index = (low - 1) as usize;
        let slot_gen = (self.id >> 16) as u16;
        Some((index, slot_gen))
    }
}

/// POD gradient stop descriptor (`24 B`, align `4`) stored inside [`UiPool`] slices.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct UiGradientStop {
    /// Linear RGBA stop color.
    pub color: [f32; 4],
    /// Normalized stop position (`[0.0, 1.0]`, `< 0.0` = automatic).
    pub point: f32,
    /// Color-hint midpoint (`0.5` = uniform).
    pub hint: f32,
}

/// POD box-shadow layer descriptor (`48 B`, align `4`) stored inside [`UiPool`] slices.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct UiShadowSpec {
    /// Linear RGBA shadow color.
    pub color: [f32; 4],
    /// Horizontal offset (`UiVal`).
    pub x_offset: UiVal,
    /// Vertical offset (`UiVal`).
    pub y_offset: UiVal,
    /// Spread radius (`UiVal`).
    pub spread_radius: UiVal,
    /// Blur radius (`UiVal`).
    pub blur_radius: UiVal,
}

const _: () = {
    assert!(core::mem::size_of::<UiTextHandle>() == 4);
    assert!(core::mem::align_of::<UiTextHandle>() == 4);
    assert!(core::mem::size_of::<UiSliceHandle>() == 4);
    assert!(core::mem::align_of::<UiSliceHandle>() == 4);
    assert!(core::mem::size_of::<UiGradientStop>() == 24);
    assert!(core::mem::align_of::<UiGradientStop>() == 4);
    assert!(core::mem::size_of::<UiShadowSpec>() == 48);
    assert!(core::mem::align_of::<UiShadowSpec>() == 4);
};

#[derive(Clone, Debug)]
struct TextSlot {
    generation: u16,
    occupied: bool,
    value: String,
    revision: u64,
}

/// Typed dynamically-sized slice variants stored inside [`UiPool`].
#[derive(Clone, Debug)]
pub enum UiSliceData {
    /// Option strings (`FeathersSelect` / dropdown choices).
    Options(Vec<InlineStr<64>>),
    /// Linear RGBA swatch colors (`FeathersColorSwatchGrid`).
    Swatches(Vec<[f32; 4]>),
    /// Gradient color stops.
    GradientStops(Vec<UiGradientStop>),
    /// Drop-shadow stack.
    Shadows(Vec<UiShadowSpec>),
}

#[derive(Clone, Debug)]
struct SliceSlot {
    generation: u16,
    occupied: bool,
    data: UiSliceData,
    revision: u64,
}

/// Generational host-managed pool resource backing variable-length UI text and dynamic slices.
#[derive(Resource, Default, Debug)]
pub struct UiPool {
    texts: Vec<TextSlot>,
    free_texts: Vec<u16>,
    slices: Vec<SliceSlot>,
    free_slices: Vec<u16>,
    revision_counter: u64,
}

impl UiPool {
    #[inline]
    fn bump_revision(&mut self) -> u64 {
        self.revision_counter = self.revision_counter.wrapping_add(1).max(1);
        self.revision_counter
    }

    /// Allocates an empty string slot and returns its generational handle.
    pub fn alloc_text(&mut self) -> UiTextHandle {
        let rev = self.bump_revision();
        if let Some(idx) = self.free_texts.pop()
            && let Some(slot) = self.texts.get_mut(idx as usize)
        {
            slot.occupied = true;
            slot.value.clear();
            slot.revision = rev;
            return UiTextHandle::pack(idx, slot.generation);
        }
        let Ok(idx) = u16::try_from(self.texts.len()) else {
            return UiTextHandle::NONE;
        };
        let slot_gen = 1u16;
        self.texts.push(TextSlot {
            generation: slot_gen,
            occupied: true,
            value: String::new(),
            revision: rev,
        });
        UiTextHandle::pack(idx, slot_gen)
    }

    /// Replaces the text stored in `handle` (no-op if unchanged).
    pub fn set_text(&mut self, handle: UiTextHandle, s: &str) -> bool {
        let Some((idx, slot_gen)) = handle.unpack() else {
            return false;
        };
        let Some(slot) = self.texts.get_mut(idx) else {
            return false;
        };
        if !slot.occupied || slot.generation != slot_gen {
            return false;
        }
        if slot.value == s {
            return true;
        }
        slot.value.clear();
        slot.value.push_str(s);
        slot.revision = self.revision_counter.wrapping_add(1).max(1);
        self.revision_counter = slot.revision;
        true
    }

    /// Appends `s` to the text slot referenced by `handle`.
    pub fn push_str(&mut self, handle: UiTextHandle, s: &str) -> bool {
        let Some((idx, slot_gen)) = handle.unpack() else {
            return false;
        };
        let Some(slot) = self.texts.get_mut(idx) else {
            return false;
        };
        if !slot.occupied || slot.generation != slot_gen {
            return false;
        }
        slot.value.push_str(s);
        slot.revision = self.revision_counter.wrapping_add(1).max(1);
        self.revision_counter = slot.revision;
        true
    }

    /// Clears the text stored in `handle`.
    pub fn clear_text(&mut self, handle: UiTextHandle) -> bool {
        self.set_text(handle, "")
    }

    /// Returns the text slice and monotonically increasing revision for `handle`.
    #[inline]
    pub fn text_with_revision(&self, handle: UiTextHandle) -> Option<(&str, u64)> {
        let (idx, slot_gen) = handle.unpack()?;
        let slot = self.texts.get(idx)?;
        (slot.occupied && slot.generation == slot_gen).then_some((slot.value.as_str(), slot.revision))
    }

    /// Borrows the UTF-8 string stored at `handle`, if live.
    #[inline]
    pub fn get_text(&self, handle: UiTextHandle) -> Option<&str> {
        self.text_with_revision(handle).map(|(s, _)| s)
    }

    /// Frees `handle`, advancing its generation to invalidate stale holders.
    pub fn free_text(&mut self, handle: UiTextHandle) {
        let Some((idx, slot_gen)) = handle.unpack() else {
            return;
        };
        if let Some(slot) = self.texts.get_mut(idx)
            && slot.occupied
            && slot.generation == slot_gen
        {
            slot.occupied = false;
            slot.value.clear();
            slot.generation = slot.generation.wrapping_add(1).max(1);
            if let Ok(short) = u16::try_from(idx) {
                self.free_texts.push(short);
            }
        }
    }

    fn alloc_slice_inner(&mut self, data: UiSliceData) -> UiSliceHandle {
        let rev = self.bump_revision();
        if let Some(idx) = self.free_slices.pop()
            && let Some(slot) = self.slices.get_mut(idx as usize)
        {
            slot.occupied = true;
            slot.data = data;
            slot.revision = rev;
            return UiSliceHandle::pack(idx, slot.generation);
        }
        let Ok(idx) = u16::try_from(self.slices.len()) else {
            return UiSliceHandle::NONE;
        };
        let slot_gen = 1u16;
        self.slices.push(SliceSlot {
            generation: slot_gen,
            occupied: true,
            data,
            revision: rev,
        });
        UiSliceHandle::pack(idx, slot_gen)
    }

    /// Allocates an empty option-string slice (`UiSliceData::Options`).
    pub fn alloc_options(&mut self) -> UiSliceHandle {
        self.alloc_slice_inner(UiSliceData::Options(Vec::new()))
    }

    /// Appends one `InlineStr<64>` label to an options slice.
    pub fn push_option(&mut self, handle: UiSliceHandle, label: InlineStr<64>) -> bool {
        let Some((idx, slot_gen)) = handle.unpack() else {
            return false;
        };
        let Some(slot) = self.slices.get_mut(idx) else {
            return false;
        };
        if !slot.occupied || slot.generation != slot_gen {
            return false;
        }
        if let UiSliceData::Options(vec) = &mut slot.data {
            vec.push(label);
            slot.revision = self.revision_counter.wrapping_add(1).max(1);
            self.revision_counter = slot.revision;
            true
        } else {
            false
        }
    }

    /// Allocates an empty color-swatch slice (`UiSliceData::Swatches`).
    pub fn alloc_swatches(&mut self) -> UiSliceHandle {
        self.alloc_slice_inner(UiSliceData::Swatches(Vec::new()))
    }

    /// Appends an RGBA color (negative alpha denotes empty grid cell) to a swatch slice.
    pub fn push_swatch(&mut self, handle: UiSliceHandle, rgba: [f32; 4]) -> bool {
        let Some((idx, slot_gen)) = handle.unpack() else {
            return false;
        };
        let Some(slot) = self.slices.get_mut(idx) else {
            return false;
        };
        if !slot.occupied || slot.generation != slot_gen {
            return false;
        }
        if let UiSliceData::Swatches(vec) = &mut slot.data {
            vec.push(rgba);
            slot.revision = self.revision_counter.wrapping_add(1).max(1);
            self.revision_counter = slot.revision;
            true
        } else {
            false
        }
    }

    /// Allocates a gradient-stop slice.
    pub fn alloc_gradient_stops(&mut self) -> UiSliceHandle {
        self.alloc_slice_inner(UiSliceData::GradientStops(Vec::new()))
    }

    /// Appends a [`UiGradientStop`] to a gradient-stop slice.
    pub fn push_gradient_stop(&mut self, handle: UiSliceHandle, stop: UiGradientStop) -> bool {
        let Some((idx, slot_gen)) = handle.unpack() else {
            return false;
        };
        let Some(slot) = self.slices.get_mut(idx) else {
            return false;
        };
        if !slot.occupied || slot.generation != slot_gen {
            return false;
        }
        if let UiSliceData::GradientStops(vec) = &mut slot.data {
            vec.push(stop);
            slot.revision = self.revision_counter.wrapping_add(1).max(1);
            self.revision_counter = slot.revision;
            true
        } else {
            false
        }
    }

    /// Allocates a drop-shadow slice.
    pub fn alloc_shadows(&mut self) -> UiSliceHandle {
        self.alloc_slice_inner(UiSliceData::Shadows(Vec::new()))
    }

    /// Appends a shadow spec to a shadow slice.
    pub fn push_shadow(&mut self, handle: UiSliceHandle, spec: UiShadowSpec) -> bool {
        let Some((idx, slot_gen)) = handle.unpack() else {
            return false;
        };
        let Some(slot) = self.slices.get_mut(idx) else {
            return false;
        };
        if !slot.occupied || slot.generation != slot_gen {
            return false;
        }
        if let UiSliceData::Shadows(vec) = &mut slot.data {
            vec.push(spec);
            slot.revision = self.revision_counter.wrapping_add(1).max(1);
            self.revision_counter = slot.revision;
            true
        } else {
            false
        }
    }

    /// Returns slice data and monotonically increasing revision if live.
    #[inline]
    pub fn slice_with_revision(&self, handle: UiSliceHandle) -> Option<(&UiSliceData, u64)> {
        let (idx, slot_gen) = handle.unpack()?;
        let slot = self.slices.get(idx)?;
        (slot.occupied && slot.generation == slot_gen).then_some((&slot.data, slot.revision))
    }

    /// Borrows gradient stops from `handle` (empty slice if null/stale/wrong variant).
    #[inline]
    pub fn get_gradient_stops(&self, handle: UiSliceHandle) -> &[UiGradientStop] {
        match self.slice_with_revision(handle) {
            Some((UiSliceData::GradientStops(stops), _)) => stops.as_slice(),
            _ => &[],
        }
    }

    /// Borrows drop-shadow specs from `handle` (empty slice if null/stale/wrong variant).
    #[inline]
    pub fn get_shadows(&self, handle: UiSliceHandle) -> &[UiShadowSpec] {
        match self.slice_with_revision(handle) {
            Some((UiSliceData::Shadows(shadows), _)) => shadows.as_slice(),
            _ => &[],
        }
    }

    /// Borrows option labels from `handle` (empty slice if null/stale/wrong variant).
    #[inline]
    pub fn get_options(&self, handle: UiSliceHandle) -> &[InlineStr<64>] {
        match self.slice_with_revision(handle) {
            Some((UiSliceData::Options(opts), _)) => opts.as_slice(),
            _ => &[],
        }
    }

    /// Borrows swatch colors from `handle` (empty slice if null/stale/wrong variant).
    #[inline]
    pub fn get_swatches(&self, handle: UiSliceHandle) -> &[[f32; 4]] {
        match self.slice_with_revision(handle) {
            Some((UiSliceData::Swatches(swatches), _)) => swatches.as_slice(),
            _ => &[],
        }
    }

    /// Frees a slice handle, advancing its generation.
    pub fn free_slice(&mut self, handle: UiSliceHandle) {
        let Some((idx, slot_gen)) = handle.unpack() else {
            return;
        };
        if let Some(slot) = self.slices.get_mut(idx)
            && slot.occupied
            && slot.generation == slot_gen
        {
            slot.occupied = false;
            slot.generation = slot.generation.wrapping_add(1).max(1);
            match &mut slot.data {
                UiSliceData::Options(v) => v.clear(),
                UiSliceData::Swatches(v) => v.clear(),
                UiSliceData::GradientStops(v) => v.clear(),
                UiSliceData::Shadows(v) => v.clear(),
            }
            if let Ok(short) = u16::try_from(idx) {
                self.free_slices.push(short);
            }
        }
    }
}

/// Safe Rust functions mirroring `extern fn ui_pool::*` for graduated `transpile_rust` modules.
#[allow(missing_docs)]
pub mod ui_pool {
    use kalpa_abi::InlineStr;

    use super::{UiPool, UiSliceHandle, UiTextHandle};

    #[inline]
    pub fn alloc_text(pool: &mut UiPool) -> UiTextHandle {
        pool.alloc_text()
    }

    #[inline]
    pub fn set_text(pool: &mut UiPool, h: UiTextHandle, s: InlineStr<128>) {
        let _ = pool.set_text(h, s.as_str());
    }

    #[inline]
    pub fn push_str(pool: &mut UiPool, h: UiTextHandle, s: InlineStr<128>) {
        let _ = pool.push_str(h, s.as_str());
    }

    #[inline]
    pub fn clear_text(pool: &mut UiPool, h: UiTextHandle) {
        let _ = pool.clear_text(h);
    }

    #[inline]
    pub fn free_text(pool: &mut UiPool, h: UiTextHandle) {
        pool.free_text(h);
    }

    #[inline]
    pub fn alloc_options(pool: &mut UiPool) -> UiSliceHandle {
        pool.alloc_options()
    }

    #[inline]
    pub fn push_option(pool: &mut UiPool, h: UiSliceHandle, label: InlineStr<64>) {
        let _ = pool.push_option(h, label);
    }

    #[inline]
    pub fn alloc_swatches(pool: &mut UiPool) -> UiSliceHandle {
        pool.alloc_swatches()
    }

    #[inline]
    pub fn push_swatch(pool: &mut UiPool, h: UiSliceHandle, color: bevy_math::Vec4) {
        let _ = pool.push_swatch(h, color.to_array());
    }

    #[inline]
    pub fn alloc_gradient_stops(pool: &mut UiPool) -> UiSliceHandle {
        pool.alloc_gradient_stops()
    }

    #[inline]
    pub fn push_gradient_stop(pool: &mut UiPool, h: UiSliceHandle, stop: super::UiGradientStop) {
        let _ = pool.push_gradient_stop(h, stop);
    }

    #[inline]
    pub fn alloc_shadows(pool: &mut UiPool) -> UiSliceHandle {
        pool.alloc_shadows()
    }

    #[inline]
    pub fn push_shadow(pool: &mut UiPool, h: UiSliceHandle, spec: super::UiShadowSpec) {
        let _ = pool.push_shadow(h, spec);
    }

    #[inline]
    pub fn free_slice(pool: &mut UiPool, h: UiSliceHandle) {
        pool.free_slice(h);
    }
}

/// C-ABI direct-linked JIT leaf: `ui_pool::alloc_text(&mut UiPool) -> UiTextHandle`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_alloc_text(pool: &mut UiPool, out: &mut UiTextHandle) {
    *out = pool.alloc_text();
}

/// C-ABI direct-linked JIT leaf: `ui_pool::set_text(&mut UiPool, h: UiTextHandle, s: InlineStr<128>)`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_set_text(
    pool: &mut UiPool,
    h: &UiTextHandle,
    s: &InlineStr<128>,
) {
    let _ = pool.set_text(*h, s.as_str());
}

/// C-ABI direct-linked JIT leaf: `ui_pool::push_str(&mut UiPool, h: UiTextHandle, s: InlineStr<128>)`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_push_str(
    pool: &mut UiPool,
    h: &UiTextHandle,
    s: &InlineStr<128>,
) {
    let _ = pool.push_str(*h, s.as_str());
}

/// C-ABI direct-linked JIT leaf: `ui_pool::clear_text(&mut UiPool, h: UiTextHandle)`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_clear_text(pool: &mut UiPool, h: &UiTextHandle) {
    let _ = pool.clear_text(*h);
}

/// C-ABI direct-linked JIT leaf: `ui_pool::free_text(&mut UiPool, h: UiTextHandle)`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_free_text(pool: &mut UiPool, h: &UiTextHandle) {
    pool.free_text(*h);
}

/// C-ABI direct-linked JIT leaf: `ui_pool::alloc_options(&mut UiPool) -> UiSliceHandle`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_alloc_options(pool: &mut UiPool, out: &mut UiSliceHandle) {
    *out = pool.alloc_options();
}

/// C-ABI direct-linked JIT leaf: `ui_pool::push_option(&mut UiPool, h: UiSliceHandle, label: InlineStr<64>)`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_push_option(
    pool: &mut UiPool,
    h: &UiSliceHandle,
    label: &InlineStr<64>,
) {
    let _ = pool.push_option(*h, *label);
}

/// C-ABI direct-linked JIT leaf: `ui_pool::alloc_swatches(&mut UiPool) -> UiSliceHandle`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_alloc_swatches(pool: &mut UiPool, out: &mut UiSliceHandle) {
    *out = pool.alloc_swatches();
}

/// C-ABI direct-linked JIT leaf: `ui_pool::push_swatch(&mut UiPool, h: UiSliceHandle, color: vec4)`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_push_swatch(
    pool: &mut UiPool,
    h: &UiSliceHandle,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
) {
    let _ = pool.push_swatch(*h, [r, g, b, a]);
}

/// C-ABI direct-linked JIT leaf: `ui_pool::alloc_gradient_stops(&mut UiPool) -> UiSliceHandle`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_alloc_gradient_stops(pool: &mut UiPool, out: &mut UiSliceHandle) {
    *out = pool.alloc_gradient_stops();
}

/// C-ABI direct-linked JIT leaf: `ui_pool::push_gradient_stop(&mut UiPool, h: UiSliceHandle, stop: UiGradientStop)`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_push_gradient_stop(
    pool: &mut UiPool,
    h: &UiSliceHandle,
    stop: &UiGradientStop,
) {
    let _ = pool.push_gradient_stop(*h, *stop);
}

/// C-ABI direct-linked JIT leaf: `ui_pool::alloc_shadows(&mut UiPool) -> UiSliceHandle`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_alloc_shadows(pool: &mut UiPool, out: &mut UiSliceHandle) {
    *out = pool.alloc_shadows();
}

/// C-ABI direct-linked JIT leaf: `ui_pool::push_shadow(&mut UiPool, h: UiSliceHandle, spec: UiShadowSpec)`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_push_shadow(
    pool: &mut UiPool,
    h: &UiSliceHandle,
    spec: &UiShadowSpec,
) {
    let _ = pool.push_shadow(*h, *spec);
}

/// C-ABI direct-linked JIT leaf: `ui_pool::free_slice(&mut UiPool, h: UiSliceHandle)`.
#[allow(improper_ctypes_definitions)]
pub extern "C" fn kalpa_ui_pool_free_slice(pool: &mut UiPool, h: &UiSliceHandle) {
    pool.free_slice(*h);
}
