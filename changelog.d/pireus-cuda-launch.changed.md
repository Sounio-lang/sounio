The native D benchmark reuses CUDA driver symbols, timing events and elapsed
time storage across launches. The prepared 1D launch and download operations
are available through `hetero::cuda_exec` and require no Sounio allocation.
