; L2 in L1. Compile fn main() -> i64 { expression } to a Linux x86-64 ELF.
; Expressions use decimal i64 literals, parentheses, +, -, and *. Operators
; are left associative; * binds tighter than + and -. Arithmetic checks signed
; i64 overflow. The Linux exit status observes the low eight bits of the result.
; The parser and code buffer complete before stdout receives any bytes.

(text kw-fn "fn")
(text kw-main "main")
(text arrow "->")
(text kw-i64 "i64")
(text overflow-prefix "sounio: integer overflow (i64 ")
(data lookahead i64 1)
(data code-length i64 1)
(data code i8 65536)

(word read-byte () (((u) input)) (getb))

(word advance () 0 (st64 (read-byte) lookahead))

(word whitespace (c) 1
  (bor (eq c 32) (bor (eq c 9) (bor (eq c 10) (eq c 13)))))

(word skip-space () 0
  (while (whitespace (ld64 lookahead)) (advance)))

(word expect-byte (expected) 0
  (if (ne (ld64 lookahead) expected) (exit 1))
  (advance))

(word token-byte (expected) 0
  (skip-space)
  (expect-byte expected))

(word expect-text (address length) 0
  (local i)
  (set i 0)
  (while (ltu i length)
    (expect-byte (ld8 (add address i)))
    (set i (add i 1))))

(word decimal-digit (c) 1
  (band (leu 48 c) (leu c 57)))

(word read-literal () 1
  (local result digit)
  (if (eq (decimal-digit (ld64 lookahead)) 0) (exit 1))
  (set result 0)
  (while (decimal-digit (ld64 lookahead))
    (set digit (sub (ld64 lookahead) 48))
    (if (ltu (divu (sub 0x7fffffffffffffff digit) 10) result) (exit 1))
    (set result (add (mul result 10) digit))
    (advance))
  result)

; Expressions are emitted in postfix order. Each subexpression leaves one
; i64 on the machine stack. pop rcx gets the right operand before pop rax
; gets the left operand, which fixes subtraction direction.
(word code-byte (value) 0
  (local offset)
  (set offset (ld64 code-length))
  (if (leu 65536 offset) (exit 1))
  (st8 value (add code offset))
  (st64 (add offset 1) code-length))

(word emit-literal (value) 0
  (local offset)
  (code-byte 0x48) (code-byte 0xb8) ; mov rax, imm64
  (set offset (ld64 code-length))
  (if (ltu 65536 (add offset 8)) (exit 1))
  (st64 value (add code offset))
  (st64 (add offset 8) code-length)
  (code-byte 0x50))               ; push rax

; Three 69-byte overflow handlers precede the expression code in +, -, *
; order. Near JO displacements are relative to the end of the instruction.
(word overflow-stub-size () 1 69)
(word expression-offset () 1 (mul 3 (overflow-stub-size)))

(word emit-overflow-branch (operator) 0
  (local target offset)
  (set target (mul (overflow-stub-size)
    (if (eq operator 43) 0 (if (eq operator 45) 1 2))))
  (code-byte 0x0f) (code-byte 0x80)
  (set offset (ld64 code-length))
  (if (ltu 65536 (add offset 4)) (exit 1))
  (st32 (sub target (add (expression-offset) (add offset 4))) (add code offset))
  (st64 (add offset 4) code-length))

(word emit-operator (operator) 0
  (code-byte 0x59) (code-byte 0x58) ; pop rcx; pop rax
  (code-byte 0x48)
  (if (eq operator 42)
    (do (code-byte 0x0f) (code-byte 0xaf) (code-byte 0xc1)) ; imul rax, rcx
    (do (code-byte (if (eq operator 43) 0x01 0x29))        ; add/sub rax, rcx
        (code-byte 0xc8)))
  (emit-overflow-branch operator)
  (code-byte 0x50))

(forward expression (depth) 0)

(word primary (depth) 0
  (skip-space)
  (if (eq (ld64 lookahead) 40)
    (do (if (leu 256 depth) (exit 1))
        (advance)
        (expression (add depth 1))
        (token-byte 41))
    (emit-literal (read-literal))))

(word product (depth) 0
  (primary depth)
  (skip-space)
  (while (eq (ld64 lookahead) 42)
    (advance)
    (primary depth)
    (emit-operator 42)
    (skip-space)))

(word expression (depth) 0
  (local operator)
  (product depth)
  (while (bor (eq (ld64 lookahead) 43) (eq (ld64 lookahead) 45))
    (set operator (ld64 lookahead))
    (advance)
    (product depth)
    (emit-operator operator)))

(word read-main () 0
  (advance)
  (skip-space)
  (expect-text kw-fn)
  (if (eq (whitespace (ld64 lookahead)) 0) (exit 1))
  (skip-space)
  (expect-text kw-main)
  (token-byte 40)
  (token-byte 41)
  (skip-space)
  (expect-text arrow)
  (skip-space)
  (expect-text kw-i64)
  (token-byte 123)
  (expression 0)
  (token-byte 125)
  (skip-space)
  (if (ne (ld64 lookahead) -1) (exit 1)))

(word put16 (x) 0
  (putb x)
  (putb (shr x 8)))

(word put32 (x) 0
  (put16 x)
  (put16 (shr x 16)))

(word emit-header (body-length start) 0
  (local base ehsize phsize entry size)
  (set base 0x400000)
  (set ehsize 64)
  (set phsize 56)
  (set entry (add ehsize phsize))
  (set size (add entry body-length))

  ; ELF identification and header.
  (put32 0x464c457f)
  (put32 0x00010102)       ; ELF64, little-endian, current version, System V
  (putn 0)
  (put16 2)               ; ET_EXEC
  (put16 62)              ; EM_X86_64
  (put32 1)               ; EV_CURRENT
  (putn (add base (add entry start)))
  (putn ehsize)           ; one program header immediately after this header
  (putn 0)                ; no section table
  (put32 0)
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
  (putn 4096))

(word put-bytes (address length) 0
  (local i)
  (set i 0)
  (while (ltu i length)
    (putb (ld8 (add address i)))
    (set i (add i 1))))

(word emit-overflow (operator) 0
  (putb 0xb8) (put32 1)          ; mov eax, SYS_write
  (putb 0xbf) (put32 2)          ; mov edi, STDERR_FILENO
  (putb 0x48) (putb 0x8d) (putb 0x35)
  (put32 19)                    ; lea rsi, [rip + 19], address of the message
  (putb 0xba) (put32 33)         ; mov edx, message length
  (putb 0x0f) (putb 0x05)
  (putb 0xb8) (put32 60)         ; mov eax, SYS_exit
  (putb 0xbf) (put32 1)
  (putb 0x0f) (putb 0x05)
  (put-bytes overflow-prefix)
  (putb operator) (putb 41) (putb 10))

(word emit-elf () 0
  (local length status)
  (set length (ld64 code-length))
  ; An 11-byte body is a single mov-imm64 and push. Preserve the first
  ; slice's ELF for small literals, including all original 00–99 fixtures.
  (if (eq length 11)
    (do (set status (ld64 (add code 2)))
        (if (ltu status 100)
          (do (emit-header 12 0)
              (putb 0xb8) (put32 60)
              (putb 0xbf) (put32 status)
              (putb 0x0f) (putb 0x05)
              (ret)))))
  (emit-header (add (expression-offset) (add length 8)) (expression-offset))
  (emit-overflow 43)
  (emit-overflow 45)
  (emit-overflow 42)
  (put-bytes code length)
  ; pop rdi; mov eax, 60 (SYS_exit); syscall.
  (putb 0x5f)
  (putb 0xb8) (put32 60)
  (putb 0x0f) (putb 0x05))

(word main () 0
  (read-main)
  (emit-elf))
