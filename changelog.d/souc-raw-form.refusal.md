The historical positional form `souc <src.sio> <out>` now exits 2 with an
explicit refusal instead of implicitly selecting `lean_single`. Use
`souc compile <src.sio> -o <out>` for normal compilation; bootstrap callers
must explicitly select `SOUNIO_SOUC_ENGINE=lean_single` or invoke
`bin/souc-lean-single-x86_64`.
