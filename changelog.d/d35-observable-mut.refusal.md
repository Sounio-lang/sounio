Madaros reports `E035` when a function writes to a global variable or through an
exclusive slice without declaring `Mut`. Local variable reassignment and updates
to local arrays remain effect-free.
