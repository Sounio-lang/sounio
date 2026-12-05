A private struct field could be read or written from another module by declaring
an inherent impl of the imported struct (`impl Token { fn forge() -> Token {
Token { scope: 99 } } }`): the checker granted private-field access to any impl
whose target had the struct's name, before checking the module. That access now
holds only inside the struct's defining module, so constructor-only values
(capability tokens, sealed force-field models) cannot be forged this way.
Regression: `tests/compile-fail/private_field_forge_via_foreign_impl.sio`.
