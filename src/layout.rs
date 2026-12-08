use serde::{Deserialize, Serialize};
use thiserror::Error;
use crate::spec::FieldSpec;
use crate::types::{GpuScalarType, GpuType};

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum Std140Error {
    #[error("Struct '{struct_name}' size {rust_size} bytes is smaller than required std140 size {std140_size} bytes (needs {padding_needed} bytes padding)")]
    SizeMismatch {
        struct_name: String,
        rust_size: usize,
        std140_size: usize,
        padding_needed: usize,
    },
    #[error("Field '{field_name}' in '{struct_name}' at byte offset {actual_offset} violates std140 alignment requirement {required_align} (expected offset {expected_offset})")]
    AlignmentMismatch {
        struct_name: String,
        field_name: String,
        actual_offset: usize,
        expected_offset: usize,
        required_align: usize,
    },
}

/// Detailed layout calculation for an individual struct field under WGSL std140 rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Std140FieldLayout {
    pub name: String,
    pub data_type: GpuType,
    pub offset: usize,
    pub size: usize,
    pub align: usize,
    pub padding_before: usize,
}

/// Complete computed std140 memory layout for a GPU struct.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Std140Layout {
    pub fields: Vec<Std140FieldLayout>,
    pub total_size: usize,
    pub struct_alignment: usize,
}

impl Std140Layout {
    /// Computes std140 layout according to WebGPU / WGSL uniform address space specifications.
    pub fn from_fields(fields: &[FieldSpec]) -> Self {
        let mut field_layouts = Vec::new();
        let mut current_offset = 0;
        let mut max_align = 16; // WGSL uniform buffers minimum struct alignment

        for f in fields {
            let align = f.data_type.alignment();
            max_align = max_align.max(align);
            let padding_before = if current_offset % align == 0 {
                0
            } else {
                align - (current_offset % align)
            };
            let offset = current_offset + padding_before;
            let size = f.data_type.byte_size();

            field_layouts.push(Std140FieldLayout {
                name: f.name.clone(),
                data_type: f.data_type.clone(),
                offset,
                size,
                align,
                padding_before,
            });

            current_offset = offset + size;
        }

        let tail_padding = if current_offset % max_align == 0 {
            0
        } else {
            max_align - (current_offset % max_align)
        };
        let total_size = current_offset + tail_padding;

        Self {
            fields: field_layouts,
            total_size,
            struct_alignment: max_align,
        }
    }

    /// Formats a visual layout table showing field offsets, sizes, alignment, and padding.
    pub fn format_table(&self, struct_name: &str) -> String {
        let mut out = format!("Layout for '{}' (Total Size: {} bytes, Align: {}):\n", struct_name, self.total_size, self.struct_alignment);
        out.push_str(&format!("{:<20} {:<15} {:<8} {:<8} {:<8}\n", "Field", "Type", "Offset", "Size", "Align"));
        out.push_str(&"-".repeat(65));
        out.push('\n');

        for f in &self.fields {
            if f.padding_before > 0 {
                out.push_str(&format!("{:<20} {:<15} {:<8} {:<8} {:<8}\n", "[padding]", "--", f.offset - f.padding_before, f.padding_before, "--"));
            }
            out.push_str(&format!(
                "{:<20} {:<15} {:<8} {:<8} {:<8}\n",
                f.name,
                f.data_type.wgsl_name(),
                f.offset,
                f.size,
                f.align
            ));
        }
        out
    }
}

/// Trait for types whose GPU layout and field structure can be automatically discovered.
pub trait GpuLayout {
    fn fields() -> Vec<FieldSpec>;

    /// Computes the std140 uniform buffer layout for this struct (offsets, padding, total size).
    fn std140_layout() -> Std140Layout {
        Std140Layout::from_fields(&Self::fields())
    }

    /// Validates whether a Rust struct's memory size is safe for std140 uniform buffer usage.
    fn validate_std140<T: 'static>() -> Result<Std140Layout, Std140Error> {
        let layout = Self::std140_layout();
        let rust_size = std::mem::size_of::<T>();
        if rust_size < layout.total_size {
            return Err(Std140Error::SizeMismatch {
                struct_name: std::any::type_name::<T>().to_string(),
                rust_size,
                std140_size: layout.total_size,
                padding_needed: layout.total_size - rust_size,
            });
        }
        Ok(layout)
    }
}

/// Primitive single-value types
impl GpuLayout for f32 {
    fn fields() -> Vec<FieldSpec> {
        vec![FieldSpec::new("value", GpuType::F32)]
    }
}

impl GpuLayout for i32 {
    fn fields() -> Vec<FieldSpec> {
        vec![FieldSpec::new("value", GpuType::I32)]
    }
}

impl GpuLayout for u32 {
    fn fields() -> Vec<FieldSpec> {
        vec![FieldSpec::new("value", GpuType::U32)]
    }
}

impl GpuLayout for [f32; 2] {
    fn fields() -> Vec<FieldSpec> {
        vec![FieldSpec::new("value", GpuType::VEC2_F32)]
    }
}

impl GpuLayout for [f32; 3] {
    fn fields() -> Vec<FieldSpec> {
        vec![FieldSpec::new("value", GpuType::VEC3_F32)]
    }
}

impl GpuLayout for [f32; 4] {
    fn fields() -> Vec<FieldSpec> {
        vec![FieldSpec::new("value", GpuType::VEC4_F32)]
    }
}

impl GpuLayout for [i32; 2] {
    fn fields() -> Vec<FieldSpec> {
        vec![FieldSpec::new("value", GpuType::Vec2(GpuScalarType::I32))]
    }
}

impl GpuLayout for [i32; 4] {
    fn fields() -> Vec<FieldSpec> {
        vec![FieldSpec::new("value", GpuType::Vec4(GpuScalarType::I32))]
    }
}

impl GpuLayout for [u32; 2] {
    fn fields() -> Vec<FieldSpec> {
        vec![FieldSpec::new("value", GpuType::Vec2(GpuScalarType::U32))]
    }
}

impl GpuLayout for [u32; 4] {
    fn fields() -> Vec<FieldSpec> {
        vec![FieldSpec::new("value", GpuType::Vec4(GpuScalarType::U32))]
    }
}

/// Declarative macro to define a GPU struct with automatic Pod, Zeroable, and GpuLayout inference.
#[macro_export]
macro_rules! gpu_struct {
    (
        $(#[$meta:meta])*
        struct $struct_name:ident {
            $( $field_name:ident : $field_type:ty ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[repr(C)]
        #[derive(Copy, Clone, $crate::bytemuck::Pod, $crate::bytemuck::Zeroable)]
        pub struct $struct_name {
            $( pub $field_name : $field_type ),*
        }

        impl $crate::layout::GpuLayout for $struct_name {
            fn fields() -> ::std::vec::Vec<$crate::spec::FieldSpec> {
                let mut fields = ::std::vec::Vec::new();
                $(
                    let type_spec = $crate::layout::type_to_gpu_type::<$field_type>();
                    fields.push($crate::spec::FieldSpec::new(stringify!($field_name), type_spec));
                )*
                fields
            }
        }
    };
}

/// Helper function to map basic Rust primitive types to `GpuType`.
pub fn type_to_gpu_type<T: 'static>() -> GpuType {
    let type_id = std::any::TypeId::of::<T>();
    if type_id == std::any::TypeId::of::<f32>() {
        GpuType::F32
    } else if type_id == std::any::TypeId::of::<i32>() {
        GpuType::I32
    } else if type_id == std::any::TypeId::of::<u32>() {
        GpuType::U32
    } else if type_id == std::any::TypeId::of::<[f32; 2]>() {
        GpuType::VEC2_F32
    } else if type_id == std::any::TypeId::of::<[f32; 3]>() {
        GpuType::VEC3_F32
    } else if type_id == std::any::TypeId::of::<[f32; 4]>() {
        GpuType::VEC4_F32
    } else if type_id == std::any::TypeId::of::<[i32; 2]>() {
        GpuType::Vec2(GpuScalarType::I32)
    } else if type_id == std::any::TypeId::of::<[i32; 3]>() {
        GpuType::Vec3(GpuScalarType::I32)
    } else if type_id == std::any::TypeId::of::<[i32; 4]>() {
        GpuType::Vec4(GpuScalarType::I32)
    } else if type_id == std::any::TypeId::of::<[u32; 2]>() {
        GpuType::Vec2(GpuScalarType::U32)
    } else if type_id == std::any::TypeId::of::<[u32; 3]>() {
        GpuType::Vec3(GpuScalarType::U32)
    } else if type_id == std::any::TypeId::of::<[u32; 4]>() {
        GpuType::Vec4(GpuScalarType::U32)
    } else if type_id == std::any::TypeId::of::<[f32; 9]>() || type_id == std::any::TypeId::of::<[[f32; 3]; 3]>() {
        GpuType::Mat3x3
    } else if type_id == std::any::TypeId::of::<[f32; 16]>() || type_id == std::any::TypeId::of::<[[f32; 4]; 4]>() {
        GpuType::Mat4x4
    } else if type_id == std::any::TypeId::of::<bool>() {
        GpuType::Scalar(GpuScalarType::Bool)
    } else {
        GpuType::F32
    }
}
