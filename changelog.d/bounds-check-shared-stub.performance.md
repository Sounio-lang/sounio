With `SOUNIO_NV2_BOUNDS_CHECK=1`, each array bounds check now jumps to one
shared `exit(101)` per function instead of carrying its own 16-byte exit
sequence. A check shrinks from 44 to 28 bytes; the checked compiler's check
code drops from about 3.3 MB to about 2.1 MB. Behaviour is unchanged, and
builds without the flag are byte-identical.
