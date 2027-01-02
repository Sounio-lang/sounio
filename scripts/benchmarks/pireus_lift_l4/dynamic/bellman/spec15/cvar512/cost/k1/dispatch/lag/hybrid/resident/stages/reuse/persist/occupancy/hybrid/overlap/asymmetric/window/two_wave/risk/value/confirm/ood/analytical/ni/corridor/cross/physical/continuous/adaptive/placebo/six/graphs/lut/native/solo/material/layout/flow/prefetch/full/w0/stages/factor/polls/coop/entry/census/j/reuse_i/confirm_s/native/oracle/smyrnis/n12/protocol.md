# Native PIREUS-12

Replay the p12 pool, three memory modes and all six channel counts.
Compare linear12 and manual12 from the previous CUDA source with native12
emitted by rebuilt Madaros. Use the same checkpoint, event timing,
three warmups, twelve measured rounds and six jobs per GPU.
Rotate and reverse the three arms across jobs. Primary metric is protected
channel steps per second including checkpoint. Use paired 95% log-t
intervals across jobs after geometric aggregation over channel counts.
Verify four CPU images per cell including impulse and selective undo.
