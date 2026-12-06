On Linux x86-64, `bin/souc` uses Madaros directly. Spawned tasks run in child processes with isolated memory, and awaiting a task collects its result.
