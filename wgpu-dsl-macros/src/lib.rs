use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, Data, DeriveInput, Fields};

fn implement_gpu_layout(input: DeriveInput) -> TokenStream {
    let name = &input.ident;

    let fields = match &input.data {
        Data::Struct(data_struct) => match &data_struct.fields {
            Fields::Named(fields_named) => &fields_named.named,
            _ => panic!("GpuLayout derive macro only supports structs with named fields"),
        },
        _ => panic!("GpuLayout derive macro only supports structs"),
    };

    let field_specs = fields.iter().map(|f| {
        let field_name = f.ident.as_ref().unwrap();
        let field_name_str = field_name.to_string();
        let ty = &f.ty;
        quote! {
            fields.push(::wgpu_dsl::FieldSpec::new(#field_name_str, ::wgpu_dsl::layout::type_to_gpu_type::<#ty>()));
        }
    });

    let expanded = quote! {
        unsafe impl ::wgpu_dsl::bytemuck::Zeroable for #name {}
        unsafe impl ::wgpu_dsl::bytemuck::Pod for #name {}

        impl ::wgpu_dsl::GpuLayout for #name {
            fn fields() -> ::std::vec::Vec<::wgpu_dsl::FieldSpec> {
                let mut fields = ::std::vec::Vec::new();
                #(#field_specs)*
                fields
            }
        }
    };

    TokenStream::from(expanded)
}

#[proc_macro_derive(GpuData)]
pub fn derive_gpu_data(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    implement_gpu_layout(input)
}

#[proc_macro_derive(GpuLayout)]
pub fn derive_gpu_layout(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    implement_gpu_layout(input)
}
