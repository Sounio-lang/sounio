The ownership checker now rejects stale evidence captures with E039. In
`tests/compiler/linear_refill/cbloop.sio`, a callback observes an owner
that the loop consumes and replaces. Reusing the callback on the next
iteration assumes the replacement is the original evidence. Create the
callback inside the loop as in `cblocal.sio` to observe each fresh owner.
