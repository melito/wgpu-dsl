/// Structured WGSL code generator ensuring consistent syntax formatting, alignment attributes, and scope indentation.
#[derive(Default)]
pub struct WgslEmitter {
    buffer: String,
}

impl WgslEmitter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Emits a structured WGSL struct with optional `@align(N)` annotations on fields.
    pub fn emit_struct<'a, I>(&mut self, name: &str, fields: I)
    where
        I: IntoIterator<Item = (&'a str, &'a str, Option<usize>)>, // (name, type, align)
    {
        self.buffer.push_str(&format!("struct {} {{\n", name));
        for (field_name, field_type, align) in fields {
            if let Some(a) = align {
                self.buffer.push_str(&format!("    @align({}) {}: {},\n", a, field_name, field_type));
            } else {
                self.buffer.push_str(&format!("    {}: {},\n", field_name, field_type));
            }
        }
        self.buffer.push_str("};\n\n");
    }

    /// Emits a resource binding variable declaration (Uniform, Storage, Texture, or Sampler).
    pub fn emit_resource_var(
        &mut self,
        group: u32,
        binding: u32,
        qualifier: Option<&str>, // e.g. "uniform", "storage, read", "storage, read_write"
        name: &str,
        ty: &str,
    ) {
        if let Some(q) = qualifier {
            self.buffer.push_str(&format!(
                "@group({}) @binding({}) var<{}> {}: {};\n\n",
                group, binding, q, name, ty
            ));
        } else {
            self.buffer.push_str(&format!(
                "@group({}) @binding({}) var {}: {};\n\n",
                group, binding, name, ty
            ));
        }
    }

    /// Emits a function declaration with attributes, parameters, return type, and body.
    pub fn emit_function(
        &mut self,
        attributes: &[&str],
        name: &str,
        params: &[(&str, &str)],
        return_type: Option<&str>,
        body: &str,
    ) {
        for attr in attributes {
            self.buffer.push_str(&format!("@{}\n", attr));
        }

        let param_str = params
            .iter()
            .map(|(pname, ptype)| format!("{}: {}", pname, ptype))
            .collect::<Vec<_>>()
            .join(", ");

        if let Some(ret) = return_type {
            self.buffer.push_str(&format!("fn {}({}) -> {} {{\n", name, param_str, ret));
        } else {
            self.buffer.push_str(&format!("fn {}({}) {{\n", name, param_str));
        }

        for line in body.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                self.buffer.push_str(&format!("    {}\n", trimmed));
            }
        }
        self.buffer.push_str("}\n\n");
    }

    /// Appends raw WGSL helper functions or constants.
    pub fn emit_raw(&mut self, raw: &str) {
        self.buffer.push_str(raw.trim());
        self.buffer.push_str("\n\n");
    }

    /// Finalizes and consumes the emitter, returning the generated WGSL source code.
    pub fn finish(self) -> String {
        self.buffer
    }
}
