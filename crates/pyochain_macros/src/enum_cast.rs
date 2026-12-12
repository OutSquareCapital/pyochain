use crate::types::{SynResult, TokensVec};
use itertools::Itertools;
use proc_macro::TokenStream;
use quote::quote;
use syn::{
    Attribute, Data, DeriveInput, Fields, GenericArgument, Ident, Lifetime, LitStr, PathArguments,
    Type, Variant,
};
const BOUND: &str = "Bound";
const BORROWED: &str = "Borrowed";
pub(crate) fn generate_from_input(input: DeriveInput) -> TokenStream {
    match &input.data {
        Data::Enum(data_enum) => {
            let bounded = data_enum
                .variants
                .iter()
                .all(|v| !matches!(Mode::new(&v.attrs), Mode::Extract));
            data_enum
                .variants
                .iter()
                .map(get_arm_and_name)
                .collect::<SynResult<Vec<_>>>()
                .map(|variants| {
                    variants
                        .into_iter()
                        .multiunzip::<(TokensVec, Vec<String>, Vec<Option<Lifetime>>)>()
                })
                .map(|(arms, names, lifetimes)| {
                    gen_impl(
                        input,
                        &arms,
                        &names,
                        lifetimes.into_iter().flatten().next(),
                        bounded,
                    )
                })
        }
        _ => Err(syn::Error::new_spanned(
            &input.ident,
            "BoundFromAny only supports enums",
        )),
    }
    .unwrap_or_else(syn::Error::into_compile_error)
    .into()
}

fn gen_impl(
    input: DeriveInput,
    arms: &TokensVec,
    names: &[String],
    borrowed: Option<Lifetime>,
    bounded: bool,
) -> proc_macro2::TokenStream {
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();
    let ident = input.ident;
    let borrow = borrowed.map_or_else(|| quote!('_), |lifetime| quote!(#lifetime));

    let expected = LitStr::new(
        &format!("expected one of: {}", names.join(" | ")),
        proc_macro2::Span::call_site(),
    );
    let bounded_impl = bounded.then(|| {
        quote! {
            unsafe impl #impl_generics ::pyo3_ext::prelude::BoundedEnum<'py>
                for #ident #ty_generics
            #where_clause
            {}
        }
    });

    quote! {
        #bounded_impl

        impl #impl_generics ::pyo3::conversion::FromPyObject<#borrow, 'py>
            for #ident #ty_generics
        #where_clause
        {
            type Error = ::pyo3::PyErr;

            #[inline]
            fn extract(
                obj: ::pyo3::Borrowed<#borrow, 'py, ::pyo3::PyAny>,
            ) -> ::pyo3::PyResult<Self> {

                #(#arms)*

                Err(::pyo3::exceptions::PyTypeError::new_err(#expected))
            }
        }
    }
}

fn get_arm_and_name(
    variant: &Variant,
) -> SynResult<(proc_macro2::TokenStream, String, Option<Lifetime>)> {
    let field = match &variant.fields {
        Fields::Unnamed(f) if f.unnamed.len() == 1 => Ok(f.unnamed.iter().next().unwrap()),
        _ => Err(syn::Error::new_spanned(
            variant,
            "variants must contain exactly one field",
        )),
    }?;

    let ty = &field.ty;
    let mode = Mode::new(&variant.attrs);

    let (inner, lifetime) = match mode {
        Mode::Extract => (ty, None),
        Mode::Cast | Mode::CastExact => bound_inner(ty)?,
    };

    let name = match inner {
        Type::Path(p) => p.path.segments.last().unwrap().ident.to_string(),
        _ => quote!(#inner).to_string(),
    };
    let arm = mode.gen_arm(&variant.ident, inner, lifetime.is_some());

    Ok((arm, name, lifetime.cloned()))
}
#[derive(Copy, Clone)]
enum Mode {
    Cast,
    CastExact,
    Extract,
}

impl Mode {
    fn new(attrs: &[Attribute]) -> Self {
        attrs
            .iter()
            .map(Attribute::path)
            .find_map(|a| {
                if a.is_ident("cast_exact") {
                    Some(Self::CastExact)
                } else if a.is_ident("extract") {
                    Some(Self::Extract)
                } else {
                    None
                }
            })
            .unwrap_or(Self::Cast)
    }

    fn gen_arm(self, ident: &Ident, inner: &Type, borrowed: bool) -> proc_macro2::TokenStream {
        let value = if borrowed {
            quote! { obj.cast_unchecked::<#inner>() }
        } else {
            quote! { obj.to_owned().cast_into_unchecked::<#inner>() }
        };
        match self {
            Self::Cast => quote! {
                if obj.is_instance_of::<#inner>() {
                    return Ok(Self::#ident(unsafe { #value }));
                }
            },
            Self::CastExact => quote! {
                if obj.is_exact_instance_of::<#inner>() {
                    return Ok(Self::#ident(unsafe { #value }));
                }
            },
            Self::Extract => quote! {
                if let Ok(v) = obj.extract::<#inner>() {
                    return Ok(Self::#ident(v));
                }
            },
        }
    }
}

fn bound_inner(ty: &Type) -> SynResult<(&Type, Option<&Lifetime>)> {
    match ty {
        Type::Path(tp) => tp
            .path
            .segments
            .last()
            .filter(|seg| seg.ident == BOUND || seg.ident == BORROWED)
            .and_then(|seg| match &seg.arguments {
                PathArguments::AngleBracketed(args) => args
                    .args
                    .iter()
                    .filter_map(|a| match a {
                        GenericArgument::Type(t) => Some(t),
                        _ => None,
                    })
                    .next_back()
                    .map(|inner| {
                        let lifetime = args.args.iter().find_map(|a| match a {
                            GenericArgument::Lifetime(lifetime) if seg.ident == BORROWED => {
                                Some(lifetime)
                            }
                            _ => None,
                        });
                        (inner, lifetime)
                    }),
                _ => None,
            })
            .ok_or_else(|| expected_bound_err(ty)),
        _ => Err(expected_bound_err(ty)),
    }
}
fn expected_bound_err(ty: &Type) -> syn::Error {
    syn::Error::new_spanned(ty, "expected Bound<'py, T> or Borrowed<'a, 'py, T>")
}

#[cfg(test)]
mod tests {
    use super::get_arm_and_name;
    use syn::{Variant, parse_quote};

    #[test]
    fn extract_attribute_on_variant_is_honored() {
        let variant: Variant = parse_quote!(
            #[extract]
            Usize(usize)
        );
        let (arm, name, _) = get_arm_and_name(&variant).unwrap();
        assert_eq!(name, "usize");
        assert!(arm.to_string().contains("extract"));
    }

    #[test]
    fn bound_variant_defaults_to_cast() {
        let variant: Variant = parse_quote!(PySlice(Bound<'py, PySlice>));
        let (arm, name, _) = get_arm_and_name(&variant).unwrap();
        assert_eq!(name, "PySlice");
        assert!(arm.to_string().contains("is_instance_of"));
    }

    #[test]
    fn cast_exact_attribute_on_variant_is_honored() {
        let variant: Variant = parse_quote!(#[cast_exact] List(Bound<'py, PyList>));
        let (arm, name, _) = get_arm_and_name(&variant).unwrap();
        assert_eq!(name, "PyList");
        assert!(arm.to_string().contains("is_exact_instance_of"));
    }

    #[test]
    fn borrowed_variant_is_not_owned() {
        let variant: Variant = parse_quote!(List(Borrowed<'a, 'py, PyList>));
        let (arm, name, lifetime) = get_arm_and_name(&variant).unwrap();
        assert_eq!(name, "PyList");
        assert!(!arm.to_string().contains("to_owned"));
        assert_eq!(lifetime.unwrap().ident, "a");
    }

    #[test]
    fn non_bound_type_without_extract_is_rejected() {
        let variant: Variant = parse_quote!(Usize(usize));
        assert!(get_arm_and_name(&variant).is_err());
    }
}
