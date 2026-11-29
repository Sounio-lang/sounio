New stdlib module `stdlib/molecular/forcefield_typed.sio`: force-field pair
parameters as typed structs, one per sourced pair. A pair with no source in
the table has no type, so it does not compile. A C++ twin and a sha256 of the
pair table (`stdlib/molecular/oracles/`) check the table independently.
