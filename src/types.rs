use serde::{Deserialize, Serialize};

/// Supported GPU scalar primitive types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuScalarType {
    F32,
    I32,
    U32,
    Bool,
}

impl GpuScalarType {
    pub fn wgsl_name(&self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::Bool => "bool",
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::Bool => 4, // WGSL boolean in uniform/storage is 4 bytes
        }
    }
}

/// Rich GPU Data Types covering scalars, vectors, matrices, and arrays.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuType {
    Scalar(GpuScalarType),
    Vec2(GpuScalarType),
    Vec3(GpuScalarType),
    Vec4(GpuScalarType),
    Mat2x2,
    Mat3x3,
    Mat4x4,
    Array(Box<GpuType>, Option<usize>),
    CustomStruct(String),
}

impl GpuType {
    pub const F32: Self = Self::Scalar(GpuScalarType::F32);
    pub const I32: Self = Self::Scalar(GpuScalarType::I32);
    pub const U32: Self = Self::Scalar(GpuScalarType::U32);
    pub const VEC2_F32: Self = Self::Vec2(GpuScalarType::F32);
    pub const VEC3_F32: Self = Self::Vec3(GpuScalarType::F32);
    pub const VEC4_F32: Self = Self::Vec4(GpuScalarType::F32);

    pub fn wgsl_name(&self) -> String {
        match self {
            Self::Scalar(s) => s.wgsl_name().to_string(),
            Self::Vec2(s) => format!("vec2<{}>", s.wgsl_name()),
            Self::Vec3(s) => format!("vec3<{}>", s.wgsl_name()),
            Self::Vec4(s) => format!("vec4<{}>", s.wgsl_name()),
            Self::Mat2x2 => "mat2x2<f32>".to_string(),
            Self::Mat3x3 => "mat3x3<f32>".to_string(),
            Self::Mat4x4 => "mat4x4<f32>".to_string(),
            Self::Array(elem, Some(len)) => format!("array<{}, {}>", elem.wgsl_name(), len),
            Self::Array(elem, None) => format!("array<{}>", elem.wgsl_name()),
            Self::CustomStruct(name) => name.clone(),
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            Self::Scalar(s) => s.byte_size(),
            Self::Vec2(s) => s.byte_size() * 2,
            Self::Vec3(s) => s.byte_size() * 3,
            Self::Vec4(s) => s.byte_size() * 4,
            Self::Mat2x2 => 16,
            Self::Mat3x3 => 48, // 3 x vec4 alignment in std140
            Self::Mat4x4 => 64,
            Self::Array(elem, Some(len)) => elem.byte_size() * len,
            Self::Array(_, None) => 0,
            Self::CustomStruct(_) => 0,
        }
    }

    pub fn alignment(&self) -> usize {
        match self {
            Self::Scalar(s) => s.byte_size(),
            Self::Vec2(s) => s.byte_size() * 2,
            Self::Vec3(s) => s.byte_size() * 4, // vec3 has 16-byte alignment
            Self::Vec4(s) => s.byte_size() * 4,
            Self::Mat2x2 => 8,
            Self::Mat3x3 => 16,
            Self::Mat4x4 => 16,
            Self::Array(elem, _) => elem.alignment(),
            Self::CustomStruct(_) => 16,
        }
    }
}

impl From<&GpuType> for wgpu::VertexFormat {
    fn from(data_type: &GpuType) -> Self {
        match data_type {
            GpuType::Scalar(GpuScalarType::F32) => wgpu::VertexFormat::Float32,
            GpuType::Scalar(GpuScalarType::I32) => wgpu::VertexFormat::Sint32,
            GpuType::Scalar(GpuScalarType::U32) => wgpu::VertexFormat::Uint32,
            GpuType::Vec2(GpuScalarType::F32) => wgpu::VertexFormat::Float32x2,
            GpuType::Vec2(GpuScalarType::I32) => wgpu::VertexFormat::Sint32x2,
            GpuType::Vec2(GpuScalarType::U32) => wgpu::VertexFormat::Uint32x2,
            GpuType::Vec3(GpuScalarType::F32) => wgpu::VertexFormat::Float32x3,
            GpuType::Vec3(GpuScalarType::I32) => wgpu::VertexFormat::Sint32x3,
            GpuType::Vec3(GpuScalarType::U32) => wgpu::VertexFormat::Uint32x3,
            GpuType::Vec4(GpuScalarType::F32) => wgpu::VertexFormat::Float32x4,
            GpuType::Vec4(GpuScalarType::I32) => wgpu::VertexFormat::Sint32x4,
            GpuType::Vec4(GpuScalarType::U32) => wgpu::VertexFormat::Uint32x4,
            _ => wgpu::VertexFormat::Float32,
        }
    }
}

impl From<GpuType> for wgpu::VertexFormat {
    fn from(data_type: GpuType) -> Self {
        (&data_type).into()
    }
}
