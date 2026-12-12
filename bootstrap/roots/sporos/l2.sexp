; First L2 slice, written in L1.
; Input is exactly "fn main() -> i64 { NN }" and EOF, with two decimal digits
; and the spaces shown. Refusal exits 1 before writing to stdout.
; Success writes a freestanding x86-64 Linux ELF that calls exit(NN).
; bootstrap/model/l2_diff.py checks every value in this grammar.

(text main-prefix "fn main() -> i64 { ")
(text main-suffix " }")

(word expect-byte (expected) 0
  (if (ne (getb) expected) (exit 1)))

(word expect-text (address length) 0
  (local i)
  (set i 0)
  (while (ltu i length)
    (expect-byte (ld8 (add address i)))
    (set i (add i 1))))

(word read-digit () (((u) input))
  (local c)
  (set c (getb))
  (if (bor (ltu c 48) (ltu 57 c)) (exit 1))
  (sub c 48))

(word read-main () (((u) input))
  (local tens ones)
  (expect-text main-prefix)
  (set tens (read-digit))
  (set ones (read-digit))
  (expect-text main-suffix)
  (expect-byte -1)
  (add (mul tens 10) ones))

(word put16 (x) 0
  (putb x)
  (putb (shr x 8)))

(word put32 (x) 0
  (put16 x)
  (put16 (shr x 16)))

(word emit-elf ((status (u) input)) 0
  (local base ehsize phsize entry size)
  (set base 0x400000)
  (set ehsize 64)
  (set phsize 56)
  (set entry (add ehsize phsize))
  (set size (add entry 12))

  ; ELF identification and header.
  (put32 0x464c457f)
  (put32 0x00010102)       ; ELF64, little-endian, current version, System V
  (putn 0)
  (put16 2)               ; ET_EXEC
  (put16 62)              ; EM_X86_64
  (put32 1)               ; EV_CURRENT
  (putn (add base entry))
  (putn ehsize)           ; one program header immediately after this header
  (putn 0)                ; no section table
  (put32 0)               ; flags
  (put16 ehsize)
  (put16 phsize)
  (put16 1)
  (put16 0) (put16 0) (put16 0)

  ; Map the entire file in one readable and executable PT_LOAD.
  (put32 1)
  (put32 5)
  (putn 0)
  (putn base)
  (putn base)
  (putn size)
  (putn size)
  (putn 4096)

  ; mov eax, 60 (SYS_exit); mov edi, status; syscall
  (putb 0xb8) (put32 60)
  (putb 0xbf) (put32 status)
  (putb 0x0f) (putb 0x05))

(word main () 0
  (emit-elf (read-main)))
