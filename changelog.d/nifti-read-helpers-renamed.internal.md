No user-visible effect: nifti.sio's private `read_*` helpers are
renamed `nifti_read_*`. The old private `read_i64(bytes, off, endian)`
collided with the two-argument `read_i64` intrinsic behind
`integer_buffer_at/get`, so any program whose closure included
`fmri::nifti` trapped with SIGILL on the first integer-buffer read
(reproducer and measurements in the B5 receipt). The B1–B4 gates are
green after the rename.
