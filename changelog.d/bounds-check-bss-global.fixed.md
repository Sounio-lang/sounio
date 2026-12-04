With `SOUNIO_NV2_BOUNDS_CHECK=1`, indexing a global array through a reference
no longer reads a length that is not there. A global array has no object
header, so the check read the word before it: below BSS for the first global
(SIGSEGV) and an element of the previous global otherwise (a false exit 101 on
an in-range index). Such accesses now skip the check, as arrays of unknown
length already did. Builds without the flag are byte-identical.
