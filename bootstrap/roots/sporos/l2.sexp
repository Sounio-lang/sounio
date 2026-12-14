; L2 in L1. Compile i64 functions with up to 32 parameters to Linux x86-64 ELF.
; Helpers precede main. Collect signatures before emitting any function body.
; let and var bindings become visible after their initializers. Only var is writable.
; Expressions use integer literals, locals, parentheses, checked arithmetic,
; and if-else with signed comparisons. *, / and % bind tighter than + and -. Arithmetic
; checks signed i64 overflow. The Linux exit status observes the low eight bits of the result.
; The parser and code buffer complete before stdout receives any bytes.

(text kw-fn "fn")
(text kw-main "main")
(text arrow "->")
(text kw-i64 "i64")
(text kw-f64 "f64")
(text builtin-f64-to-bits "f64_to_bits")
(text builtin-write-file "write_file")
(text builtin-file-size "file_size")
(text builtin-read-file "read_file")
(text builtin-arg-count "arg_count")
(text builtin-get-arg "get_arg")
(text kw-i8 "i8")
(text kw-string "string")
(text builtin-str-len "str_len")
(text builtin-str-char-at "str_char_at")
(text kw-as "as")
(text kw-usize "usize")
(text kw-bool "bool")
(text kw-true "true")
(text kw-false "false")
(text kw-with "with")
(text effect-mut "Mut")
(text effect-panic "Panic")
(text effect-io "IO")
(text effect-div "Div")
(text kw-print "print")
(text kw-print-int "print_int")
(text kw-print-char "print_char")
(text kw-let "let")
(text kw-var "var")
(text kw-if "if")
(text kw-else "else")
(text kw-while "while")
(text kw-break "break")
(text kw-continue "continue")
(text kw-return "return")
(text overflow-prefix "sounio: integer overflow (i64 ")
(text overflow-add "+")
(text overflow-sub "-")
(text overflow-mul "*")
(text overflow-neg "unary -")
(text overflow-div "/")
(text overflow-rem "%")
(text division-by-zero "sounio: division by zero")
(text remainder-by-zero "sounio: remainder by zero")
(data source-bytes i8 4194304)
(data source-size i64 1)
(data source-position i64 1)
(data lookahead i64 1)
(data following-byte i64 1)
(data line-break i64 1)
(data name-buffer i8 64)
(data name-length i64 1)
(data pending-name i64 1)
(data pending-primary i64 1)
(data local-names i8 16384) ; 256 slots of 64 bytes
(data local-lengths i64 256)
(data local-writable i8 256)
(data local-types i8 256)
(data local-frame-ends i64 256)
(data local-array-shapes i64 256) ; zero for scalar bindings
(data expression-type i64 1) ; 0 = i64, 1 = string, 2 = f64, 3 = bool
(data local-count i64 1)
(data loop-local-base i64 1)
(data function-names i8 131072) ; 2048 slots of 64 bytes
(data function-lengths i64 2048)
(data function-offsets i64 2048)
(data function-arities i64 2048)
(data function-parameter-types i8 65536) ; 2048 rows of 32 bytes
(data function-results i8 2048)
(data function-effects i8 2049) ; includes main at the end
(data function-declared-effects i8 2049)
(data current-function i64 1)
(data call-count i64 1)
; The 4 MiB source buffer bounds the number of calls. Even a() needs
; three bytes, so 2^21 records suffice. Each record has a code offset
; and a packed pair of 12-bit helper slots, including main.
(data call-sites i8 8388608)
(data call-edges i8 8388608)
(data function-count i64 1)
(data parameter-names i8 2048) ; 32 slots of 64 bytes
(data parameter-lengths i64 32)
(data parameter-count i64 1)
(data parameter-types i8 32) ; 0 = i64, 1 = string, 2 = f64, 3 = bool
(data global-names i8 65536) ; 1024 slots of 64 bytes
(data global-name-lengths i64 1024)
(data global-counts i64 1024) ; zero identifies a scalar
(data global-strides i64 1024)
(data global-offsets i64 1024)
(data global-values i64 1024)
(data global-fixups i64 1024)
(data global-source-ends i64 1024)
(data next-global-to-skip i64 1)
(data global-count i64 1)
(data globals-size i64 1)
(data helper-body i64 1)
(data returns-value i64 1)
(data explicit-effects i64 1)
(data declared-effects i64 1)
(data used-effects i64 1)
(data main-offset i64 1)
(data argv-fixups i64 1)
(data argv-offset i64 1)
(data needs-neg-overflow i64 1)
(data division-trap-heads i64 4) ; zero-divisor for / and %, then overflow for / and %
(data return-sites i64 1)
(data command-exits i64 1)
(data code-length i64 1)
(data code i8 33554432)

(word load-source () 0
  (local size byte)
  (set size 0)
  (set byte (getb))
  (while (ne byte -1)
    (if (leu 4194304 size) (exit 1))
    (st8 byte (add source-bytes size))
    (set size (add size 1))
    (set byte (getb)))
  (st64 size source-size))

(word read-byte () 1
  (local position)
  (set position (ld64 source-position))
  (if (eq position (ld64 source-size)) (ret -1))
  (st64 (add position 1) source-position)
  (band (ld8 (add source-bytes position)) 255))

(word newline (c) 1 (bor (eq c 10) (eq c 13)))

(word whitespace (c) 1 (bor (eq c 32) (bor (eq c 9) (newline c))))

; Track whether whitespace since the last token contained a line break.
(word advance () 0
  (local c)
  (set c (ld64 lookahead))
  (if (newline c)
    (st64 1 line-break)
    (if (eq (whitespace c) 0) (st64 0 line-break)))
  (st64 (ld64 following-byte) lookahead)
  (st64 (read-byte) following-byte))

(word byte-pair (first second) 1
  (band (eq (ld64 lookahead) first) (eq (ld64 following-byte) second)))

(word starts-space () 1
  (bor (whitespace (ld64 lookahead)) (bor (byte-pair 47 47) (byte-pair 47 42))))

(word skip-line-comment () 0
  ; Leave the newline for advance to record as a statement separator.
  (while (band (ne (ld64 lookahead) -1) (eq (newline (ld64 lookahead)) 0))
    (advance)))

(word skip-block-comment () 0
  (local depth saw-newline)
  (set depth 1)
  (set saw-newline (ld64 line-break))
  (advance) (advance)
  (while (ne depth 0)
    (if (eq (ld64 lookahead) -1) (exit 1))
    (if (byte-pair 47 42)
      (do (set depth (add depth 1)) (advance) (advance))
      (if (byte-pair 42 47)
        (do (set depth (sub depth 1)) (advance) (advance))
        (do (set saw-newline (bor saw-newline (newline (ld64 lookahead))))
            (advance)))))
  ; Comment contents are whitespace, including any embedded newlines.
  (st64 saw-newline line-break))

(word skip-space () 0
  (while (starts-space)
    (if (byte-pair 47 47)
      (skip-line-comment)
      (if (byte-pair 47 42) (skip-block-comment) (advance)))))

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

(word name-start (c) 1
  (bor (eq c 95)
    (bor (band (leu 65 c) (leu c 90)) (band (leu 97 c) (leu c 122)))))

(word read-name () 0
  (local length c)
  (if (eq (name-start (ld64 lookahead)) 0) (exit 1))
  (set length 0)
  (set c (ld64 lookahead))
  (while (bor (name-start c) (decimal-digit c))
    (if (leu 64 length) (exit 1))
    (st8 c (add name-buffer length))
    (set length (add length 1))
    (advance)
    (set c (ld64 lookahead)))
  (st64 length name-length))

(word let-name () 1 (streq name-buffer (ld64 name-length) kw-let))
(word var-name () 1 (streq name-buffer (ld64 name-length) kw-var))
(word if-name () 1 (streq name-buffer (ld64 name-length) kw-if))
(word else-name () 1 (streq name-buffer (ld64 name-length) kw-else))
(word while-name () 1 (streq name-buffer (ld64 name-length) kw-while))
(word break-name () 1 (streq name-buffer (ld64 name-length) kw-break))
(word continue-name () 1 (streq name-buffer (ld64 name-length) kw-continue))
(word return-name () 1 (streq name-buffer (ld64 name-length) kw-return))
(word print-name () 1 (streq name-buffer (ld64 name-length) kw-print))
(word print-int-name () 1 (streq name-buffer (ld64 name-length) kw-print-int))
(word print-char-name () 1 (streq name-buffer (ld64 name-length) kw-print-char))
(word main-name () 1 (streq name-buffer (ld64 name-length) kw-main))

(word reserved-name () 1
  (bor (bor (let-name) (var-name))
    (bor (bor (if-name) (else-name))
      (bor (bor (while-name) (bor (return-name) (bor (break-name) (continue-name))))
        (bor (bor (print-name) (bor (print-int-name) (print-char-name)))
          (bor (streq name-buffer (ld64 name-length) kw-true)
               (streq name-buffer (ld64 name-length) kw-false)))))))

(word slot-name (slot) 1 (add local-names (shl slot 6)))
(word slot-length-address (slot) 1 (add local-lengths (shl slot 3)))

; Find the innermost binding, including shadows of earlier locals.
(word find-local () 1
  (local slot)
  (set slot (ld64 local-count))
  (while (ne slot 0)
    (set slot (sub slot 1))
    (if (streq name-buffer (ld64 name-length) (slot-name slot)
          (ld64 (slot-length-address slot)))
      (ret slot)))
  -1)

(word parameter-name (slot) 1 (add parameter-names (shl slot 6)))
(word parameter-length-address (slot) 1 (add parameter-lengths (shl slot 3)))

(word find-parameter () 1
  (local slot)
  (set slot 0)
  (while (ltu slot (ld64 parameter-count))
    (if (streq name-buffer (ld64 name-length) (parameter-name slot)
          (ld64 (parameter-length-address slot)))
      (ret slot))
    (set slot (add slot 1)))
  -1)

(word global-name (slot) 1 (add global-names (shl slot 6)))
(word global-field (base slot) 1 (add base (shl slot 3)))
(word find-global () 1
  (local slot)
  (set slot 0)
  (while (ltu slot (ld64 global-count))
    (if (streq name-buffer (ld64 name-length) (global-name slot)
          (ld64 (global-field global-name-lengths slot)))
      (ret slot))
    (set slot (add slot 1)))
  -1)

(word function-name (slot) 1 (add function-names (shl slot 6)))
(word function-length-address (slot) 1 (add function-lengths (shl slot 3)))
(word function-offset-address (slot) 1 (add function-offsets (shl slot 3)))
(word function-arity-address (slot) 1 (add function-arities (shl slot 3)))

(word find-function () 1
  (local slot)
  (set slot 0)
  (while (ltu slot (ld64 function-count))
    (if (streq name-buffer (ld64 name-length) (function-name slot)
          (ld64 (function-length-address slot)))
      (ret slot))
    (set slot (add slot 1)))
  -1)

(word hex-digit (c) 1
  (if (decimal-digit c) (ret (sub c 48)))
  (set c (bor c 32))
  (if (band (leu 97 c) (leu c 102)) (ret (sub c 87)))
  -1)

(word literal-radix (prefix) 1
  (set prefix (bor prefix 32))
  (if (eq prefix 98) (ret 2))
  (if (eq prefix 111) (ret 8))
  (if (eq prefix 120) (ret 16))
  0)

(word number-radix () 1
  (if (eq (ld64 lookahead) 48) (literal-radix (ld64 following-byte)) 0))

; At least one digit has been consumed, so an underscore may precede the next.
(word read-literal-tail (limit radix result) 1
  (local digit separated)
  (while 1
    (set separated (eq (ld64 lookahead) 95))
    (if separated (advance))
    (set digit (hex-digit (ld64 lookahead)))
    (if (leu radix digit)
      (do (if (bor separated (decimal-digit (ld64 lookahead))) (exit 1))
          (ret result)))
    (if (ltu (divu (sub limit digit) radix) result) (exit 1))
    (set result (add (mul result radix) digit))
    (advance))
  result)

(word read-literal-digits (limit radix) 1
  (local digit)
  (set digit (hex-digit (ld64 lookahead)))
  (if (leu radix digit) (exit 1))
  (advance)
  (read-literal-tail limit radix digit))

(word read-literal (limit) 1
  (local radix)
  (if (eq (decimal-digit (ld64 lookahead)) 0) (exit 1))
  (if (eq (ld64 lookahead) 48)
    (do (advance)
        (set radix (literal-radix (ld64 lookahead)))
        (if (ne radix 0)
          (do (advance) (ret (read-literal-digits limit radix))))
        (ret (read-literal-tail limit 10 0))))
  (read-literal-digits limit 10))

; Expressions are emitted in postfix order. Each subexpression leaves one
; i64 on the machine stack. pop rcx gets the right operand before pop rax
; gets the left operand, which fixes subtraction direction.
(word code-capacity () 1 33554432) ; keep in sync with code

(word code-byte (value) 0
  (local offset)
  (set offset (ld64 code-length))
  (if (leu (code-capacity) offset) (exit 1))
  (st8 value (add code offset))
  (st64 (add offset 1) code-length))

(word code-dword (value) 0
  (local offset)
  (set offset (ld64 code-length))
  (if (ltu (code-capacity) (add offset 4)) (exit 1))
  (st32 value (add code offset))
  (st64 (add offset 4) code-length))

(word emit-exit-one () 0
  (code-byte 0xb8) (code-dword 60)
  (code-byte 0xbf) (code-dword 1)
  (code-byte 0x0f) (code-byte 0x05))

(forward link-branch (head) 1)

; The data address depends on the final executable segment length.
; Keep each global's immediate sites linked until the ELF layout is known.
(word emit-global-address (slot) 0
  (local head)
  (set head (global-field global-fixups slot))
  (st64 (link-branch (ld64 head)) head))

(word local-frame-size (bindings) 1
  (if bindings (ld64 (add local-frame-ends (shl (sub bindings 1) 3))) 0))

(word local-displacement (slot) 1 (neg (local-frame-size (add slot 1))))

(word local-array-shape (slot) 1 (ld64 (add local-array-shapes (shl slot 3))))

; Shapes record the element count and whether the elements are i64.
(word array-shape-count (shape) 1 (shr shape 1))
(word array-shape-stride (shape) 1 (if (band shape 1) 8 1))

; Array operands use the global slot number or the complement of the local slot number.
(word indexed-count (slot) 1
  (if (lts slot 0)
    (array-shape-count (local-array-shape (bnot slot)))
    (ld64 (global-field global-counts slot))))

(word indexed-stride (slot) 1
  (if (lts slot 0)
    (array-shape-stride (local-array-shape (bnot slot)))
    (ld64 (global-field global-strides slot))))

(word emit-indexed-base (slot) 0
  (if (lts slot 0)
    (do (code-byte 0x48) (code-byte 0x8d) (code-byte 0x95) ; lea rdx,[rbp+disp32]
        (code-dword (local-displacement (bnot slot))))
    (do (code-byte 0xba) ; mov edx, base address
        (emit-global-address slot))))

(word emit-checked-index (slot) 0
  ; Pop the index and compare unsigned, so a negative index also fails.
  (code-byte 0x58)
  (code-byte 0x48) (code-byte 0x3d) ; cmp rax, imm32
  (code-dword (indexed-count slot))
  (code-byte 0x72) (code-byte 12)   ; jb over exit(1)
  (emit-exit-one)
  (emit-indexed-base slot))

(word emit-indexed-load (slot) 0
  (local stride)
  (set stride (indexed-stride slot))
  (emit-checked-index slot)
  (code-byte 0x48)
  (if (eq stride 1)
    (do (code-byte 0x0f) (code-byte 0xbe) (code-byte 0x04) (code-byte 0x02)) ; movsx rax, [rdx+rax]
    (do (code-byte 0x8b) (code-byte 0x04) (code-byte 0xc2))) ; mov rax, [rdx+rax*8]
  (code-byte 0x50))

(word emit-indexed-store-address (slot) 0
  (emit-checked-index slot)
  (code-byte 0x48) (code-byte 0x8d) (code-byte 0x14) ; lea rdx, [rdx+rax*stride]
  (code-byte (if (eq (indexed-stride slot) 1) 0x02 0xc2))
  (code-byte 0x52))

(word emit-indexed-store (slot) 0
  (code-byte 0x58) (code-byte 0x5a) ; pop value and address
  (if (eq (indexed-stride slot) 1)
    (do (code-byte 0x48) (code-byte 0x83) (code-byte 0xf8) (code-byte 0x80) ; cmp rax, -128
        (code-byte 0x7c) (code-byte 6) ; jl to exit(1)
        (code-byte 0x48) (code-byte 0x83) (code-byte 0xf8) (code-byte 0x7f) ; cmp rax, 127
        (code-byte 0x7e) (code-byte 12) ; jle over exit(1)
        (emit-exit-one)
        (code-byte 0x88) (code-byte 0x02))
    (do (code-byte 0x48) (code-byte 0x89) (code-byte 0x02))))

(word emit-scalar-load (slot) 0
  (code-byte 0xba) (emit-global-address slot) ; mov edx, address
  (code-byte 0xff) (code-byte 0x32)) ; push qword [rdx]

(word emit-scalar-store (slot) 0
  (code-byte 0x58)
  (code-byte 0xba) (emit-global-address slot)
  (code-byte 0x48) (code-byte 0x89) (code-byte 0x02)) ; mov [rdx], rax

(word emit-local (slot) 0
  ; push qword [rbp + disp32].
  (code-byte 0xff) (code-byte 0xb5)
  (code-dword (local-displacement slot)))

(word emit-local-store (slot) 0
  ; Pop the new value and overwrite the slot without growing the stack.
  (code-byte 0x58)                                   ; pop rax
  (code-byte 0x48) (code-byte 0x89) (code-byte 0x85)  ; mov [rbp + disp32], rax
  (code-dword (local-displacement slot)))

(word emit-parameter (slot) 0
  ; The caller pushes left to right. Saved rbp and return address are
  ; followed by the last argument at +16, then earlier arguments.
  (code-byte 0xff) (code-byte 0xb5) ; push qword [rbp + disp32]
  (code-dword (add 16 (shl (sub (sub (ld64 parameter-count) 1) slot) 3))))

(word require-expression-type (type) 0
  (if (ne (ld64 expression-type) type) (exit 1)))

(word emit-call (slot arity) 0
  (local call stack-bytes)
  (set call (ld64 call-count))
  (if (leu 2097152 call) (exit 1))
  (code-byte 0xe8)
  (st32 (ld64 code-length) (add call-sites (shl call 2)))
  (st32 (bor (shl (ld64 current-function) 12) slot) (add call-edges (shl call 2)))
  (st64 (add call 1) call-count)
  (code-dword 0)
  (set stack-bytes (shl arity 3))
  (if stack-bytes
    (do (code-byte 0x48) ; add rsp, arity * 8
        (if (ltu stack-bytes 128)
          (do (code-byte 0x83) (code-byte 0xc4) (code-byte stack-bytes))
          (do (code-byte 0x81) (code-byte 0xc4) (code-dword stack-bytes)))))
  (if (ld8 (add function-results slot)) (code-byte 0x50)))

(word emit-rax-literal (value) 0
  (local offset)
  (code-byte 0x48) (code-byte 0xb8) ; mov rax, imm64
  (set offset (ld64 code-length))
  (if (ltu (code-capacity) (add offset 8)) (exit 1))
  (st64 value (add code offset))
  (st64 (add offset 8) code-length))

(word emit-literal (value) 0
  (emit-rax-literal value)
  (code-byte 0x50))               ; push rax

(word emit-global-initializers () 0
  (local slot value count stride)
  (set slot 0)
  (while (ltu slot (ld64 global-count))
    (set value (ld64 (global-field global-values slot)))
    (if (ne value 0)
      (do (set count (ld64 (global-field global-counts slot)))
          (set stride (ld64 (global-field global-strides slot)))
          (emit-rax-literal value)
          (code-byte 0xbf) (emit-global-address slot) ; mov edi, address
          (code-byte 0xb9) (code-dword (if count count 1)) ; mov ecx, length
          (code-byte 0xfc) ; cld
          (code-byte 0xf3) ; rep
          (if (eq stride 1)
            (code-byte 0xaa) ; stosb
            (do (code-byte 0x48) (code-byte 0xab))))) ; stosq
    (set slot (add slot 1))))

; Each handler has 36 code bytes, then the overflow prefix, operator name
; and two closing bytes. The binary handlers stay adjacent to the body, so
; prepending a unary handler leaves their relative displacements unchanged.
(word overflow-stub-size (operator-length) 1 (add 68 operator-length))
(word binary-stubs-size () 1 (mul 3 (overflow-stub-size 1)))
(word neg-stub-size () 1 (overflow-stub-size 7))

(word emit-overflow-branch (operator) 0
  (local target)
  (set target (mul (overflow-stub-size 1)
    (if (eq operator 43) 0 (if (eq operator 45) 1 2))))
  (code-byte 0x0f) (code-byte 0x80)
  (code-dword (sub target (add (binary-stubs-size) (add (ld64 code-length) 4)))))

(word emit-operator (operator) 0
  (code-byte 0x59) (code-byte 0x58) ; pop rcx; pop rax
  (code-byte 0x48)
  (if (eq operator 42)
    (do (code-byte 0x0f) (code-byte 0xaf) (code-byte 0xc1)) ; imul rax, rcx
    (do (code-byte (if (eq operator 43) 0x01 0x29))        ; add/sub rax, rcx
        (code-byte 0xc8)))
  (emit-overflow-branch operator)
  (code-byte 0x50))

(word emit-negation () 0
  (st64 1 needs-neg-overflow)
  (code-byte 0x58)                                   ; pop rax
  (code-byte 0x48) (code-byte 0xf7) (code-byte 0xd8)   ; neg rax
  (code-byte 0x0f) (code-byte 0x80)                   ; jo unary overflow
  (code-dword (neg (add (neg-stub-size) (add (binary-stubs-size) (add (ld64 code-length) 4)))))
  (code-byte 0x50))

; Until the target is known, each pending disp32 holds the previous
; site in its chain. Code offsets are stored plus one so zero ends a chain.
(word link-branch (head) 1
  (local offset)
  (set offset (ld64 code-length))
  (code-dword head)
  (add offset 1))

(word patch-branch-chain (site target) 0
  (local offset address)
  (while (ne site 0)
    (set offset (sub site 1))
    (set address (add code offset))
    (set site (ld32 address))
    (st32 (sub target (add offset 4)) address)))

(word division-trap-head (slot) 1 (add division-trap-heads (shl slot 3)))

(word branch-to-division-trap (slot) 0
  (local head)
  (set head (division-trap-head slot))
  (code-byte 0x0f) (code-byte 0x84) ; je rel32
  (st64 (link-branch (ld64 head)) head))

(word emit-division (operator) 0
  (local slot)
  (set slot (eq operator 37))
  (code-byte 0x59) (code-byte 0x58)                   ; pop rcx; pop rax
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc9)  ; test rcx, rcx
  (branch-to-division-trap slot)
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xf9) (code-byte 0xff) ; cmp rcx, -1
  (code-byte 0x75) (code-byte 19)                    ; jne over the overflow check
  (code-byte 0x48) (code-byte 0xba)                  ; mov rdx, i64::MIN
  (code-dword 0) (code-dword 0x80000000)
  (code-byte 0x48) (code-byte 0x39) (code-byte 0xd0)  ; cmp rax, rdx
  (branch-to-division-trap (add slot 2))
  (code-byte 0x48) (code-byte 0x99)                  ; cqo
  (code-byte 0x48) (code-byte 0xf7) (code-byte 0xf9)  ; idiv rcx
  (code-byte (if slot 0x52 0x50)))                   ; push remainder or quotient

(forward expression (depth) 0)

; Return the x86-64 condition code for the branch on a false comparison.
; The inequality opcodes use signed flags. The second byte of a two-byte
; comparison must immediately follow the first one.
(word false-comparison () 1
  (local operator)
  (skip-space)
  (set operator (ld64 lookahead))
  (if (bor (eq operator 61) (eq operator 33))
    (do (advance)
        (expect-byte 61)
        (ret (if (eq operator 61) 0x85 0x84))))
  (if (eq (bor (eq operator 60) (eq operator 62)) 0) (exit 1))
  (advance)
  (if (eq (ld64 lookahead) 61)
    (do (advance) (ret (if (eq operator 60) 0x8f 0x8c))))
  (if (eq operator 60) 0x8d 0x8e))

; Branch offsets are relative to the byte after the disp32.
(word reserve-displacement () 1
  (local offset)
  (set offset (ld64 code-length))
  (code-dword 0)
  offset)

(word resolve-branch (offset) 0
  (st32 (sub (ld64 code-length) (add offset 4)) (add code offset)))

(word block-expression (depth) 0
  (token-byte 123)
  (expression depth)
  (token-byte 125))

(forward read-call (slot depth) 0)

(word bool-prefix-level (level) 1
  (skip-space)
  (while (band (eq (ld64 lookahead) 33) (ne (ld64 following-byte) 61))
    (if (leu 256 level) (exit 1))
    (set level (add level 1))
    (advance)
    (skip-space))
  level)

(word flip-bool-if-negated (depth level) 0
  ; xor qword [rsp], 1
  (if (band (sub level depth) 1)
    (do (code-byte 0x48) (code-byte 0x83) (code-byte 0x34) (code-byte 0x24) (code-byte 1))))

(word emit-float-operands () 0
  (code-byte 0x59) (code-byte 0x58) ; pop rcx, then rax
  (code-byte 0x66) (code-byte 0x48) (code-byte 0x0f) (code-byte 0x6e) (code-byte 0xc0)
  (code-byte 0x66) (code-byte 0x48) (code-byte 0x0f) (code-byte 0x6e) (code-byte 0xc9))

(word float-setcc (opcode) 1
  (if (eq opcode 0x85) (ret 0x94))
  (if (eq opcode 0x84) (ret 0x95))
  (if (eq opcode 0x8d) (ret 0x92))
  (if (eq opcode 0x8f) (ret 0x96))
  (if (eq opcode 0x8e) (ret 0x97))
  0x93)

(word emit-float-condition (opcode false-sites) 1
  (local unequal)
  (set unequal (eq opcode 0x84))
  (emit-float-operands)
  (code-byte 0x66) (code-byte 0x0f) (code-byte 0x2e) (code-byte 0xc1) ; ucomisd xmm0,xmm1
  (code-byte 0x0f) (code-byte (float-setcc opcode)) (code-byte 0xc0)
  ; For NaN, only != is true. PF reports unordered.
  (code-byte 0x0f) (code-byte (if unequal 0x9a 0x9b)) (code-byte 0xc1)
  (code-byte (if unequal 0x08 0x20)) (code-byte 0xc8)
  (code-byte 0x84) (code-byte 0xc0)
  (code-byte 0x0f) (code-byte 0x84)
  (link-branch false-sites))

(forward read-inferred-expression (depth) 0)

(word read-group (depth) 0
  (if (leu 256 depth) (exit 1))
  (advance) ; (
  (read-inferred-expression (add depth 1))
  (token-byte 41))

(word emit-integer-comparison (opcode false-sites) 1
  (code-byte 0x59) (code-byte 0x58)                    ; pop rcx; pop rax
  (code-byte 0x48) (code-byte 0x39) (code-byte 0xc8)   ; cmp rax, rcx
  (code-byte 0x0f) (code-byte opcode)
  (link-branch false-sites))

; In an inferred initializer, a plain non-boolean operand is also a value.
; Return -1 with that operand already emitted, before making any branch.
(word condition-branch (depth false-sites allow-value) 1
  (local opcode level right-level type)
  (set level (bool-prefix-level depth))
  (expression level)
  (set type (ld64 expression-type))
  (if (ne type 3)
    (do (if (ne level depth) (exit 1))
        (if (band allow-value
              (eq (bor (bor (byte-pair 61 61) (byte-pair 33 61))
                       (bor (eq (ld64 lookahead) 60) (eq (ld64 lookahead) 62))) 0))
          (ret -1))
        (if (eq type 1) (exit 1))
        (set opcode (false-comparison))
        (expression depth)
        (require-expression-type type)
        (ret (if (eq type 2) (emit-float-condition opcode false-sites)
                             (emit-integer-comparison opcode false-sites)))))
  (skip-space)
  (if (bor (byte-pair 61 61) (byte-pair 33 61))
    (do (set opcode (false-comparison))
        (flip-bool-if-negated depth level)
        (set right-level (bool-prefix-level depth))
        (expression right-level)
        (require-expression-type 3)
        (flip-bool-if-negated depth right-level)
        (skip-space)
        (ret (emit-integer-comparison opcode false-sites))))
  (code-byte 0x58)
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0) ; test rax, rax
  (code-byte 0x0f) (code-byte (if (band (sub level depth) 1) 0x85 0x84))
  (link-branch false-sites))

; Each false comparison skips all subsequent operands of the conjunction.
(word conjunction-branches (depth false-sites) 1
  (while (byte-pair 38 38)
    (advance) (advance)
    (set false-sites (condition-branch depth false-sites 0)))
  false-sites)

(word finish-condition (depth first) 1
  (local false-sites true-sites)
  (set true-sites 0)
  (set false-sites (conjunction-branches depth first))
  (while (byte-pair 124 124)
    (advance) (advance)
    (code-byte 0xe9)
    (set true-sites (link-branch true-sites))
    (patch-branch-chain false-sites (ld64 code-length))
    (set false-sites (conjunction-branches depth (condition-branch depth 0 0))))
  (patch-branch-chain true-sites (ld64 code-length))
  false-sites)

(word condition-branches (depth) 1
  (finish-condition depth (condition-branch depth 0 0)))

(word emit-bool-value (false-sites) 0
  (local end-offset)
  (emit-literal 1)
  (code-byte 0xe9)
  (set end-offset (reserve-displacement))
  (patch-branch-chain false-sites (ld64 code-length))
  (emit-literal 0)
  (resolve-branch end-offset)
  (st64 3 expression-type))

(word read-bool-expression (depth) 0
  (emit-bool-value (condition-branches depth)))

(word read-inferred-expression (depth) 0
  (local first)
  (set first (condition-branch depth 0 1))
  (if (ne first -1) (emit-bool-value (finish-condition depth first))))

(word result-expression (depth) 0
  (if (eq (ld64 returns-value) 2)
    (read-bool-expression depth)
    (do (expression depth)
        (require-expression-type (if (eq (ld64 returns-value) 3) 2 0)))))

(forward conditional (depth) 0)

(word finish-value-if (depth false-sites) 0
  (local end-offset type)
  (set type (ld64 expression-type))
  (code-byte 0xe9)                                   ; jmp after else
  (set end-offset (reserve-displacement))
  (patch-branch-chain false-sites (ld64 code-length))
  (skip-space)
  (read-name)
  (if (eq (else-name) 0) (exit 1))
  (skip-space)
  (if (eq (ld64 lookahead) 123)
    (block-expression depth)
    (do (read-name)
        (if (eq (if-name) 0) (exit 1))
        (conditional depth)))
  (require-expression-type type)
  (resolve-branch end-offset))

(word conditional (depth) 0
  (local false-sites)
  (if (leu 256 depth) (exit 1))
  (set depth (add depth 1))
  (set false-sites (condition-branches depth))
  (block-expression depth)
  (finish-value-if depth false-sites))

(word use-effects (effects) 0
  (if (band (ld64 explicit-effects) (ne (band effects (bnot (ld64 declared-effects))) 0))
    (exit 1))
  (st64 (bor (ld64 used-effects) effects) used-effects))

(forward emit-string-literal () 0)

; The opening parenthesis has already been consumed. Parse exactly the
; declared arity, in lexical order, before emitting the call.
(word read-call (slot depth) 0
  (local arity i types type)
  (set arity (ld64 (function-arity-address slot)))
  (set types (add function-parameter-types (shl slot 5)))
  (if (ne arity 0)
    (do (if (leu 256 depth) (exit 1))
        (set i 0)
        (while (ltu i arity)
          (if (ne i 0) (token-byte 44))
          (set type (ld8 (add types i)))
          (if (eq type 3)
            (read-bool-expression (add depth 1))
            (do (expression (add depth 1)) (require-expression-type type)))
          (set i (add i 1)))))
  (token-byte 41)
  (emit-call slot arity))

(word read-cast-type () 0
  (read-name)
  (if (eq (streq name-buffer (ld64 name-length) kw-as) 0) (exit 1))
  (skip-space)
  (read-name))

(word read-index (depth) 0
  (if (leu 256 depth) (exit 1))
  (token-byte 91)
  (expression (add depth 1))
  (require-expression-type 0)
  (skip-space)
  (if (name-start (ld64 lookahead))
    (do (read-cast-type)
        (if (eq (streq name-buffer (ld64 name-length) kw-usize) 0) (exit 1))))
  ; A Linux x86-64 usize preserves the bits of the i64 index.
  (token-byte 93))

(word emit-string-byte () 0
  (code-byte 0x59) (code-byte 0x58) ; pop rcx (index); pop rax (record)
  (code-byte 0x8b) (code-byte 0x10) ; mov edx,[rax] (length)
  (code-byte 0x48) (code-byte 0x39) (code-byte 0xd1) ; cmp rcx,rdx
  (code-byte 0x72) (code-byte 12) ; unsigned below also rules out negative indices
  (emit-exit-one)
  (code-byte 0x48) (code-byte 0x0f) (code-byte 0xbe)
  (code-byte 0x44) (code-byte 0x08) (code-byte 4) ; movsx rax,byte [rax+rcx+4]
  (code-byte 0x50))

(word read-string-intrinsic (depth) 0
  (local length-only)
  (if (leu 256 depth) (exit 1))
  (set length-only (streq name-buffer (ld64 name-length) builtin-str-len))
  (if (eq (bor length-only (streq name-buffer (ld64 name-length) builtin-str-char-at)) 0)
    (exit 1))
  (advance)
  (expression (add depth 1))
  (require-expression-type 1)
  (if (eq length-only 0)
    (do (token-byte 44)
        (expression (add depth 1))
        (require-expression-type 0)))
  (token-byte 41)
  (st64 0 expression-type)
  (if length-only
    (do (code-byte 0x58) (code-byte 0x8b) (code-byte 0) (code-byte 0x50)) ; pop rax; mov eax,[rax]; push rax
    (emit-string-byte)))

(word read-f64-bits (depth) 0
  (if (leu 256 depth) (exit 1))
  (advance)
  (expression (add depth 1))
  (require-expression-type 2)
  (token-byte 41)
  ; Both types already occupy the same eight-byte stack slot.
  (st64 0 expression-type))

(forward find-indexed-binding () 1)
(forward find-optional-indexed-binding () 1)

(word emit-near-jcc (opcode head) 1
  (code-byte 0x0f) (code-byte opcode)
  (link-branch head))

(word release-file-path-scratch () 0
  (code-byte 0x48) (code-byte 0x81) (code-byte 0xc4) (code-dword 4096)) ; add rsp,4096

; Pop length, byte-array address and string descriptor. Return the full
; byte count on success, or a negative errno on failure.
(word emit-write-file (capacity) 0
  (local invalid empty-path copy-byte bad-path open-file done empty buffer-loop
         write-error stalled close-file keep-result)
  (code-byte 0x41) (code-byte 0x59) ; pop r9 (requested bytes)
  (code-byte 0x41) (code-byte 0x58) ; pop r8 (buffer)
  (code-byte 0x5e) ; pop rsi (path descriptor)
  (code-byte 0x49) (code-byte 0x81) (code-byte 0xf9) (code-dword capacity) ; cmp r9,capacity
  (set invalid (emit-near-jcc 0x87 0)) ; unsigned above also rejects negative lengths
  (code-byte 0x8b) (code-byte 0x0e) ; mov ecx,[rsi]
  (code-byte 0x81) (code-byte 0xf9) (code-dword 4095)
  (set invalid (emit-near-jcc 0x87 invalid))
  ; The Linux pathname is NUL-terminated. Reject interior NUL before open.
  (code-byte 0x48) (code-byte 0x81) (code-byte 0xec) (code-dword 4096)
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xc6) (code-byte 4) ; skip descriptor length
  (code-byte 0x48) (code-byte 0x89) (code-byte 0xe7) ; mov rdi,rsp
  (code-byte 0xfc) ; cld
  (code-byte 0x85) (code-byte 0xc9) ; test ecx,ecx
  (set empty-path (emit-near-jcc 0x84 0))
  (set copy-byte (ld64 code-length))
  (code-byte 0xac) ; lodsb
  (code-byte 0x84) (code-byte 0xc0) ; test al,al
  (set bad-path (emit-near-jcc 0x84 0))
  (code-byte 0xaa) ; stosb
  (code-byte 0xe2) (code-byte (sub copy-byte (add (ld64 code-length) 1))) ; loop
  (patch-branch-chain empty-path (ld64 code-length))
  (code-byte 0xc6) (code-byte 0x07) (code-byte 0) ; terminate path
  (code-byte 0x48) (code-byte 0x89) (code-byte 0xe7) ; mov rdi,rsp
  (code-byte 0xbe) (code-dword 0x241) ; O_WRONLY | O_CREAT | O_TRUNC
  (code-byte 0xba) (code-dword 0x1a4) ; 0644
  (set open-file (ld64 code-length))
  (code-byte 0xb8) (code-dword 2) ; SYS_open
  (code-byte 0x0f) (code-byte 0x05)
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xf8) (code-byte 0xfc) ; EINTR
  (patch-branch-chain (emit-near-jcc 0x84 0) open-file)
  (release-file-path-scratch)
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0)
  (set done (emit-near-jcc 0x88 0))

  (code-byte 0x48) (code-byte 0x89) (code-byte 0xc7) ; mov rdi,rax (fd)
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0xc6) ; mov rsi,r8 (buffer)
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0xca) ; mov rdx,r9 (length)
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xd2)
  (set empty (emit-near-jcc 0x84 0))
  (set buffer-loop (ld64 code-length))
  (code-byte 0xb8) (code-dword 1) ; SYS_write
  (code-byte 0x0f) (code-byte 0x05)
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xf8) (code-byte 0xfc) ; EINTR
  (patch-branch-chain (emit-near-jcc 0x84 0) buffer-loop)
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0)
  (set write-error (emit-near-jcc 0x88 0))
  (set stalled (emit-near-jcc 0x84 0))
  (code-byte 0x48) (code-byte 0x01) (code-byte 0xc6) ; advance the buffer
  (code-byte 0x48) (code-byte 0x29) (code-byte 0xc2) ; decrement remaining bytes
  (patch-branch-chain (emit-near-jcc 0x85 0) buffer-loop)

  (patch-branch-chain empty (ld64 code-length))
  (code-byte 0x4d) (code-byte 0x89) (code-byte 0xc8) ; success: return requested bytes
  (code-byte 0xe9)
  (set close-file (link-branch 0))
  (patch-branch-chain stalled (ld64 code-length))
  (code-byte 0x48) (code-byte 0xc7) (code-byte 0xc0) (code-dword -5) ; EIO
  (patch-branch-chain write-error (ld64 code-length))
  (code-byte 0x49) (code-byte 0x89) (code-byte 0xc0) ; save write error in r8
  (patch-branch-chain close-file (ld64 code-length))
  (code-byte 0xb8) (code-dword 3) ; SYS_close, rdi still holds the descriptor
  (code-byte 0x0f) (code-byte 0x05)
  (code-byte 0x4d) (code-byte 0x85) (code-byte 0xc0) ; test r8,r8
  (set keep-result (emit-near-jcc 0x88 0)) ; preserve the first error
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0)
  (set done (emit-near-jcc 0x88 done))
  (patch-branch-chain keep-result (ld64 code-length))
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0xc0) ; mov rax,r8
  (code-byte 0xe9)
  (set done (link-branch done))
  (patch-branch-chain bad-path (ld64 code-length))
  (release-file-path-scratch)
  (patch-branch-chain invalid (ld64 code-length))
  (code-byte 0x48) (code-byte 0xc7) (code-byte 0xc0) (code-dword -22) ; EINVAL
  (patch-branch-chain done (ld64 code-length))
  (code-byte 0x50))

(word read-write-file (depth) 0
  (local array)
  (use-effects 4)
  (if (leu 256 depth) (exit 1))
  (advance)
  (expression (add depth 1))
  (require-expression-type 1)
  (token-byte 44)
  (skip-space)
  (read-name)
  (set array (find-indexed-binding))
  (if (ne (indexed-stride array) 1) (exit 1))
  (emit-indexed-base array)
  (code-byte 0x52) ; push rdx
  (token-byte 44)
  (expression (add depth 1))
  (require-expression-type 0)
  (token-byte 41)
  (emit-write-file (indexed-count array)))

; A file path is a string descriptor or the address of a named i8 array.
; Leave the pointer on the expression stack and return the array capacity
; (zero denotes a string).
(word read-file-path (depth) 1
  (local array)
  (skip-space)
  (if (name-start (ld64 lookahead))
    (do (read-name)
        (set array (find-optional-indexed-binding))
        (if (ne array 1024)
          (do (if (ne (indexed-stride array) 1) (exit 1))
              (emit-indexed-base array)
              (code-byte 0x52) ; push rdx
              (ret (indexed-count array))))
        (st64 1 pending-name)))
  (expression depth)
  (require-expression-type 1)
  0)

; Emit a NUL-terminated path in rdi. The caller reserves 4096 bytes for strings
; at rsp+scratch-offset and patches the returned chain for invalid paths.
(word emit-file-path (capacity scratch-offset) 1
  (local invalid empty copy-byte)
  (if capacity
    (do (code-byte 0x48) (code-byte 0x89) (code-byte 0xf7) ; mov rdi,rsi
        (code-byte 0xb9) (code-dword (if (ltu capacity 4096) capacity 4096))
        (code-byte 0x31) (code-byte 0xc0) ; xor eax,eax
        (code-byte 0xfc) ; cld
        (code-byte 0xf2) (code-byte 0xae) ; repne scasb, bounded by ecx
        (set invalid (emit-near-jcc 0x85 0))
        (code-byte 0x48) (code-byte 0x89) (code-byte 0xf7) ; restore rdi
        (ret invalid)))
  (code-byte 0x8b) (code-byte 0x0e) ; mov ecx,[rsi] (string length)
  (code-byte 0x81) (code-byte 0xf9) (code-dword 4095)
  (set invalid (emit-near-jcc 0x87 0))
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xc6) (code-byte 4)
  (code-byte 0x48) (code-byte 0x8d) (code-byte 0xbc) (code-byte 0x24) (code-dword scratch-offset)
  (code-byte 0xfc)
  (code-byte 0x85) (code-byte 0xc9) ; test ecx,ecx
  (set empty (emit-near-jcc 0x84 0))
  (set copy-byte (ld64 code-length))
  (code-byte 0xac) ; lodsb
  (code-byte 0x84) (code-byte 0xc0) ; test al,al
  (set invalid (emit-near-jcc 0x84 invalid))
  (code-byte 0xaa) ; stosb
  (code-byte 0xe2) (code-byte (sub copy-byte (add (ld64 code-length) 1)))
  (patch-branch-chain empty (ld64 code-length))
  (code-byte 0xc6) (code-byte 0x07) (code-byte 0) ; terminate the copied path
  (code-byte 0x48) (code-byte 0x8d) (code-byte 0xbc) (code-byte 0x24) (code-dword scratch-offset)
  invalid)

(word emit-file-size (capacity) 0
  (local scratch failed done)
  (set scratch (if capacity 160 4256))
  (code-byte 0x5e) ; pop rsi (path)
  (code-byte 0x48) (code-byte 0x81) (code-byte 0xec) (code-dword scratch)
  (set failed (emit-file-path capacity 160))
  (code-byte 0x48) (code-byte 0x89) (code-byte 0xe6) ; mov rsi,rsp (struct stat)
  (code-byte 0xb8) (code-dword 4) ; SYS_stat
  (code-byte 0x0f) (code-byte 0x05)
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0) ; test rax,rax
  (set failed (emit-near-jcc 0x88 failed))
  (code-byte 0x8b) (code-byte 0x44) (code-byte 0x24) (code-byte 24) ; st_mode
  (code-byte 0x25) (code-dword 0xf000) ; S_IFMT
  (code-byte 0x3d) (code-dword 0x4000) ; S_IFDIR
  (set failed (emit-near-jcc 0x84 failed))
  (code-byte 0x48) (code-byte 0x8b) (code-byte 0x44) (code-byte 0x24) (code-byte 48) ; st_size
  (code-byte 0xe9)
  (set done (link-branch 0))
  (patch-branch-chain failed (ld64 code-length))
  (code-byte 0x48) (code-byte 0xc7) (code-byte 0xc0) (code-dword -1)
  (patch-branch-chain done (ld64 code-length))
  (code-byte 0x48) (code-byte 0x81) (code-byte 0xc4) (code-dword scratch)
  (code-byte 0x50))

; Read a complete descriptor from Linux, preserving bytes verbatim. Each
; nonempty result owns its mapping for the lifetime of the process.
(word emit-read-file (capacity) 0
  (local invalid open-file empty too-large read-next close-file finalize
         empty-record result done)
  (code-byte 0x5e) ; pop rsi (path)
  (if (eq capacity 0)
    (do (code-byte 0x48) (code-byte 0x81) (code-byte 0xec) (code-dword 4096)))
  (set invalid (emit-file-path capacity 0))

  (set open-file (ld64 code-length))
  (code-byte 0x31) (code-byte 0xf6) ; xor esi,esi (O_RDONLY)
  (code-byte 0xb8) (code-dword 2) ; SYS_open
  (code-byte 0x0f) (code-byte 0x05)
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xf8) (code-byte 0xfc) ; EINTR
  (patch-branch-chain (emit-near-jcc 0x84 0) open-file)
  (if (eq capacity 0) (release-file-path-scratch))
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0)
  (set empty (emit-near-jcc 0x88 0))

  ; r12 = descriptor, r13 = mapping, r14 = bytes used including header,
  ; r15 = usable mapping size. Keep these live across syscalls.
  (code-byte 0x41) (code-byte 0x54) ; push r12
  (code-byte 0x41) (code-byte 0x55) ; push r13
  (code-byte 0x41) (code-byte 0x56) ; push r14
  (code-byte 0x41) (code-byte 0x57) ; push r15
  (code-byte 0x49) (code-byte 0x89) (code-byte 0xc4) ; mov r12,rax
  (code-byte 0x41) (code-byte 0xbf) (code-dword 4096)
  (code-byte 0x41) (code-byte 0xbe) (code-dword 4)
  (code-byte 0x31) (code-byte 0xff) ; xor edi,edi
  (code-byte 0x44) (code-byte 0x89) (code-byte 0xfe) ; mov esi,r15d
  (code-byte 0xba) (code-dword 3) ; PROT_READ | PROT_WRITE
  (code-byte 0x41) (code-byte 0xba) (code-dword 0x22) ; MAP_PRIVATE | MAP_ANONYMOUS
  (code-byte 0x49) (code-byte 0xc7) (code-byte 0xc0) (code-dword -1)
  (code-byte 0x45) (code-byte 0x31) (code-byte 0xc9) ; xor r9d,r9d
  (code-byte 0xb8) (code-dword 9) ; SYS_mmap
  (code-byte 0x0f) (code-byte 0x05)
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0)
  (set too-large (emit-near-jcc 0x88 0))
  (code-byte 0x49) (code-byte 0x89) (code-byte 0xc5) ; mov r13,rax

  (set read-next (ld64 code-length))
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0xe7) ; mov rdi,r12
  (code-byte 0x4b) (code-byte 0x8d) (code-byte 0x74) (code-byte 0x35) (code-byte 0)
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0xfa) ; mov rdx,r15
  (code-byte 0x4c) (code-byte 0x29) (code-byte 0xf2) ; sub rdx,r14
  (code-byte 0x31) (code-byte 0xc0) ; SYS_read
  (code-byte 0x0f) (code-byte 0x05)
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xf8) (code-byte 0xfc) ; EINTR
  (patch-branch-chain (emit-near-jcc 0x84 0) read-next)
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0)
  (set close-file (emit-near-jcc 0x8e 0)) ; EOF or error: keep bytes already read
  (code-byte 0x49) (code-byte 0x01) (code-byte 0xc6) ; add r14,rax
  ; Maximum map length is header plus UINT32_MAX bytes plus one overflow byte.
  (code-byte 0x49) (code-byte 0xb8) (code-dword 4) (code-dword 1)
  (code-byte 0x4d) (code-byte 0x39) (code-byte 0xc6) ; cmp r14,r8
  (set too-large (emit-near-jcc 0x84 too-large))
  (code-byte 0x4d) (code-byte 0x39) (code-byte 0xfe) ; cmp r14,r15
  (patch-branch-chain (emit-near-jcc 0x82 0) read-next)

  ; Double the mapping, allowing it to move and clamping the new length.
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0xef) ; mov rdi,r13
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0xfe) ; mov rsi,r15
  (code-byte 0x4b) (code-byte 0x8d) (code-byte 0x14) (code-byte 0x3f) ; lea rdx,[r15+r15]
  (code-byte 0x4c) (code-byte 0x39) (code-byte 0xc2) ; cmp rdx,r8
  (code-byte 0x49) (code-byte 0x0f) (code-byte 0x47) (code-byte 0xd0) ; cmova rdx,r8
  (code-byte 0x41) (code-byte 0xba) (code-dword 1) ; MREMAP_MAYMOVE
  (code-byte 0xb8) (code-dword 25) ; SYS_mremap
  (code-byte 0x0f) (code-byte 0x05)
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0)
  (set too-large (emit-near-jcc 0x88 too-large))
  (code-byte 0x49) (code-byte 0x89) (code-byte 0xc5) ; mov r13,rax
  (code-byte 0x49) (code-byte 0x89) (code-byte 0xd7) ; mov r15,rdx
  (code-byte 0xe9) (patch-branch-chain (link-branch 0) read-next)

  (patch-branch-chain close-file (ld64 code-length))
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0xe7) ; mov rdi,r12
  (code-byte 0xb8) (code-dword 3) ; SYS_close
  (code-byte 0x0f) (code-byte 0x05)
  (code-byte 0x49) (code-byte 0x83) (code-byte 0xee) (code-byte 4)
  (set finalize (emit-near-jcc 0x85 0))
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0xef) ; mov rdi,r13
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0xfe) ; mov rsi,r15
  (code-byte 0xb8) (code-dword 11) ; SYS_munmap for an empty result
  (code-byte 0x0f) (code-byte 0x05)
  (code-byte 0x4c) (code-byte 0x8d) (code-byte 0x2d) ; lea r13,[rip+empty record]
  (set empty-record (link-branch 0))
  (code-byte 0xe9) (set result (link-branch 0))
  (patch-branch-chain finalize (ld64 code-length))
  (code-byte 0x45) (code-byte 0x89) (code-byte 0x75) (code-byte 0) ; mov [r13],r14d
  (patch-branch-chain result (ld64 code-length))
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0xe8) ; mov rax,r13
  (code-byte 0x41) (code-byte 0x5f) ; pop r15
  (code-byte 0x41) (code-byte 0x5e) ; pop r14
  (code-byte 0x41) (code-byte 0x5d) ; pop r13
  (code-byte 0x41) (code-byte 0x5c) ; pop r12
  (code-byte 0xe9) (set done (link-branch 0))

  (patch-branch-chain too-large (ld64 code-length))
  (code-byte 0xbf) (code-dword 42) ; allocation failure or an unrepresentable string length
  (code-byte 0xb8) (code-dword 60) ; SYS_exit
  (code-byte 0x0f) (code-byte 0x05)
  (patch-branch-chain invalid (ld64 code-length))
  (if (eq capacity 0) (release-file-path-scratch))
  (patch-branch-chain empty (ld64 code-length))
  (code-byte 0x48) (code-byte 0x8d) (code-byte 0x05) ; lea rax,[rip+empty record]
  (set empty-record (link-branch empty-record))
  (code-byte 0xe9) (set done (link-branch done))
  (patch-branch-chain empty-record (ld64 code-length))
  (code-dword 0)
  (patch-branch-chain done (ld64 code-length))
  (code-byte 0x50))

(word read-file-intrinsic (depth load-contents) 0
  (local capacity)
  (use-effects 4)
  (if (leu 256 depth) (exit 1))
  (advance)
  (set capacity (read-file-path (add depth 1)))
  (token-byte 41)
  (if load-contents (emit-read-file capacity) (emit-file-size capacity))
  (st64 load-contents expression-type))

(word emit-argv-address () 0
  (st64 (link-branch (ld64 argv-fixups)) argv-fixups))

(word read-argv-intrinsic (depth indexed) 0
  (local absent empty-record done)
  (if (leu 256 depth) (exit 1))
  (advance)
  (if indexed
    (do (expression (add depth 1)) (require-expression-type 0)))
  (token-byte 41)
  (st64 indexed expression-type)
  (code-byte 0xba) (emit-argv-address) ; mov edx, metadata address
  (if (eq indexed 0)
    (do (code-byte 0xff) (code-byte 0x32) (ret))) ; push [rdx] (argc)
  (code-byte 0x59) ; pop rcx (index)
  (code-byte 0x48) (code-byte 0x3b) (code-byte 0x0a) ; cmp rcx,[rdx]
  (set absent (emit-near-jcc 0x83 0)) ; unsigned comparison also rejects negative indices
  (code-byte 0x48) (code-byte 0x8b) (code-byte 0x42) (code-byte 8) ; mov rax,[rdx+8]
  (code-byte 0x48) (code-byte 0x8b) (code-byte 0x04) (code-byte 0xc8) ; mov rax,[rax+rcx*8]
  (code-byte 0xe9) (set done (link-branch 0))
  (patch-branch-chain absent (ld64 code-length))
  (code-byte 0x48) (code-byte 0x8d) (code-byte 0x05) ; lea rax,[rip+empty record]
  (set empty-record (link-branch 0))
  (code-byte 0xe9) (set done (link-branch done))
  (patch-branch-chain empty-record (ld64 code-length))
  (code-dword 0)
  (patch-branch-chain done (ld64 code-length))
  (code-byte 0x50))

; Enter with the Linux process stack untouched. Build one mapping containing
; the argument pointer table followed by length-prefixed copies of its bytes.
(word emit-argv-start () 0
  (local enter start-main measure allocation-failed copy-arg copy-byte end-arg)
  (set start-main (ld64 main-offset))
  (st64 (ld64 code-length) main-offset)
  (code-byte 0xbb) (emit-argv-address) ; mov ebx, metadata address
  (code-byte 0x4c) (code-byte 0x8b) (code-byte 0x24) (code-byte 0x24) ; mov r12,[rsp]
  (code-byte 0x4d) (code-byte 0x85) (code-byte 0xe4) ; test r12,r12
  (set enter (emit-near-jcc 0x84 0))
  (code-byte 0x49) (code-byte 0xff) (code-byte 0xcc) ; dec r12 (exclude executable name)
  (set enter (emit-near-jcc 0x84 enter))
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0x23) ; mov [rbx],r12
  (code-byte 0x4c) (code-byte 0x8d) (code-byte 0x6c) (code-byte 0x24) (code-byte 16) ; argv+1
  (code-byte 0x4e) (code-byte 0x8d) (code-byte 0x34) (code-byte 0xe5) (code-dword 0) ; r14 = 8 * argc
  (code-byte 0x45) (code-byte 0x31) (code-byte 0xff) ; xor r15d,r15d
  (code-byte 0xfc) ; cld

  ; Measure the full table and all argument records before mapping.
  (set measure (ld64 code-length))
  (code-byte 0x4b) (code-byte 0x8b) (code-byte 0x7c) (code-byte 0xfd) (code-byte 0)
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xc9) (code-byte 0xff) ; or rcx,-1
  (code-byte 0x31) (code-byte 0xc0) ; xor eax,eax
  (code-byte 0xf2) (code-byte 0xae) ; repne scasb
  (code-byte 0x48) (code-byte 0xf7) (code-byte 0xd1) ; not rcx (length plus NUL)
  (code-byte 0x4d) (code-byte 0x8d) (code-byte 0x74) (code-byte 0x0e) (code-byte 3)
  (code-byte 0x49) (code-byte 0xff) (code-byte 0xc7) ; inc r15
  (code-byte 0x4d) (code-byte 0x39) (code-byte 0xe7) ; cmp r15,r12
  (patch-branch-chain (emit-near-jcc 0x82 0) measure)

  (code-byte 0x31) (code-byte 0xff)
  (code-byte 0x4c) (code-byte 0x89) (code-byte 0xf6) ; mov rsi,r14
  (code-byte 0xba) (code-dword 3) ; PROT_READ | PROT_WRITE
  (code-byte 0x41) (code-byte 0xba) (code-dword 0x22) ; MAP_PRIVATE | MAP_ANONYMOUS
  (code-byte 0x49) (code-byte 0xc7) (code-byte 0xc0) (code-dword -1)
  (code-byte 0x45) (code-byte 0x31) (code-byte 0xc9)
  (code-byte 0xb8) (code-dword 9) ; SYS_mmap
  (code-byte 0x0f) (code-byte 0x05)
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0)
  (set allocation-failed (emit-near-jcc 0x88 0))
  (code-byte 0x48) (code-byte 0x89) (code-byte 0x43) (code-byte 8) ; store table base
  (code-byte 0x4e) (code-byte 0x8d) (code-byte 0x34) (code-byte 0xe0) ; r14 = first record
  (code-byte 0x45) (code-byte 0x31) (code-byte 0xff)

  (set copy-arg (ld64 code-length))
  (code-byte 0x4b) (code-byte 0x8b) (code-byte 0x74) (code-byte 0xfd) (code-byte 0)
  (code-byte 0x4e) (code-byte 0x89) (code-byte 0x34) (code-byte 0xf8) ; save record pointer
  (code-byte 0x49) (code-byte 0x8d) (code-byte 0x7e) (code-byte 4) ; reserve length
  (code-byte 0x31) (code-byte 0xc9)
  (set copy-byte (ld64 code-length))
  (code-byte 0x8a) (code-byte 0x14) (code-byte 0x0e) ; mov dl,[rsi+rcx]
  (code-byte 0x84) (code-byte 0xd2) ; test dl,dl
  (set end-arg (emit-near-jcc 0x84 0))
  (code-byte 0x88) (code-byte 0x14) (code-byte 0x0f) ; mov [rdi+rcx],dl
  (code-byte 0x48) (code-byte 0xff) (code-byte 0xc1) ; inc rcx
  (code-byte 0xe9) (patch-branch-chain (link-branch 0) copy-byte)
  (patch-branch-chain end-arg (ld64 code-length))
  (code-byte 0x41) (code-byte 0x89) (code-byte 0x0e) ; mov [r14],ecx
  (code-byte 0x4c) (code-byte 0x8d) (code-byte 0x34) (code-byte 0x0f) ; next record
  (code-byte 0x49) (code-byte 0xff) (code-byte 0xc7)
  (code-byte 0x4d) (code-byte 0x39) (code-byte 0xe7)
  (patch-branch-chain (emit-near-jcc 0x82 0) copy-arg)

  (patch-branch-chain enter (ld64 code-length))
  (code-byte 0xe9) (patch-branch-chain (link-branch 0) start-main)
  (patch-branch-chain allocation-failed (ld64 code-length))
  (code-byte 0xbf) (code-dword 42)
  (code-byte 0xb8) (code-dword 60) ; SYS_exit
  (code-byte 0x0f) (code-byte 0x05))

(word named-primary (depth) 0
  (local slot type)
  (if (if-name) (do (conditional depth) (ret)))
  (if (streq name-buffer (ld64 name-length) kw-true)
    (do (st64 3 expression-type) (emit-literal 1) (ret)))
  (if (streq name-buffer (ld64 name-length) kw-false)
    (do (st64 3 expression-type) (emit-literal 0) (ret)))
  (skip-space)
  ; A newline can end a let initializer before the next parenthesized form.
  (if (band (eq (ld64 lookahead) 40) (eq (ld64 line-break) 0))
    (do (set slot (find-function))
        (if (eq slot -1)
          (do (if (streq name-buffer (ld64 name-length) builtin-f64-to-bits)
                (read-f64-bits depth)
                (if (streq name-buffer (ld64 name-length) builtin-write-file)
                  (read-write-file depth)
                  (if (streq name-buffer (ld64 name-length) builtin-file-size)
                    (read-file-intrinsic depth 0)
                    (if (streq name-buffer (ld64 name-length) builtin-read-file)
                      (read-file-intrinsic depth 1)
                      (if (streq name-buffer (ld64 name-length) builtin-arg-count)
                        (read-argv-intrinsic depth 0)
                        (if (streq name-buffer (ld64 name-length) builtin-get-arg)
                          (read-argv-intrinsic depth 1)
                          (read-string-intrinsic depth)))))))
              (ret)))
        (set type (ld8 (add function-results slot)))
        (if (eq type 0) (exit 1))
        (advance)
        (read-call slot depth)
        (st64 (if (eq type 1) 0 (if (eq type 2) 3 2)) expression-type)
        (ret)))
  (set slot (find-local))
  (if (ne slot -1)
    (do (if (local-array-shape slot)
          (do (read-index depth)
              (emit-indexed-load (bnot slot))
              (ret)))
        (set type (ld8 (add local-types slot)))
        (st64 type expression-type)
        (emit-local slot) (ret)))
  (set slot (find-parameter))
  (if (ne slot -1)
    (do (set type (ld8 (add parameter-types slot)))
        (st64 type expression-type)
        (emit-parameter slot)
        (ret)))
  (set slot (find-global))
  (if (eq slot -1) (exit 1))
  (if (eq (ld64 (global-field global-counts slot)) 0)
    (do (emit-scalar-load slot) (ret)))
  (read-index depth)
  (emit-indexed-load slot))

; Round the exact rational as one binary64 value. The denominator is at
; most 10^18, so doubling a remainder never overflows. A rounding carry
; into the exponent is handled by the final integer addition.
(word decimal-float-bits (whole remainder denominator) 1
  (local exponent temp shift mantissa fraction midpoint rounded)
  (if (eq (bor whole remainder) 0) (ret 0))
  (set exponent 0)
  (if whole
    (do (set temp whole)
        (while (ltu 1 temp)
          (set temp (shr temp 1))
          (set exponent (add exponent 1))))
    (do (while (ltu remainder denominator)
          (set remainder (shl remainder 1))
          (set exponent (sub exponent 1)))
        (set remainder (sub remainder denominator))
        (set whole 1)))
  (if (lts 52 exponent)
    (do (set shift (sub exponent 52))
        (set mantissa (shr whole shift))
        (set fraction (sub whole (shl mantissa shift)))
        (set midpoint (shl 1 (sub shift 1)))
        (set rounded (bor (ltu midpoint fraction)
                          (band (eq fraction midpoint)
                                (bor (ne remainder 0) (band mantissa 1))))))
    (do (set shift (if (lts exponent 0) 52 (sub 52 exponent)))
        (set mantissa whole)
        (while shift
          (set remainder (shl remainder 1))
          (set fraction (leu denominator remainder))
          (if fraction (set remainder (sub remainder denominator)))
          (set mantissa (bor (shl mantissa 1) fraction))
          (set shift (sub shift 1)))
        (set remainder (shl remainder 1))
        (set rounded (bor (ltu denominator remainder)
                          (band (eq denominator remainder) (band mantissa 1))))))
  (add (shl (add exponent 1023) 52) (sub (add mantissa rounded) 4503599627370496)))

(word read-number (limit negative) 0
  (local radix whole remainder denominator digit bits)
  (set radix (number-radix))
  ; A based literal without unary minus can spell any i64 bit pattern.
  (if (band (ne radix 0) (eq negative 0)) (set limit -1))
  (set whole (read-literal limit))
  (if (ne (ld64 lookahead) 46)
    (do (emit-literal (if negative (neg whole) whole)) (ret)))
  (if radix (exit 1))
  (advance)
  (if (eq (decimal-digit (ld64 lookahead)) 0) (exit 1))
  (set remainder 0)
  (set denominator 1)
  (while (decimal-digit (ld64 lookahead))
    (if (eq denominator 1000000000000000000) (exit 1))
    (set digit (sub (ld64 lookahead) 48))
    (set remainder (add (mul remainder 10) digit))
    (set denominator (mul denominator 10))
    (advance))
  (if (name-start (ld64 lookahead)) (exit 1))
  (set bits (decimal-float-bits whole remainder denominator))
  (st64 2 expression-type)
  (emit-literal (bor bits (shl negative 63))))

(word primary (depth) 0
  (skip-space)
  (if (ld64 pending-primary) (do (st64 0 pending-primary) (ret)))
  (st64 0 expression-type)
  ; read-statements may already have scanned the first name of the tail.
  (if (ld64 pending-name)
    (do (st64 0 pending-name) (named-primary depth) (ret)))
  (if (eq (ld64 lookahead) 34) (do (emit-string-literal) (ret)))
  (if (eq (ld64 lookahead) 40)
    (read-group depth)
    (if (name-start (ld64 lookahead))
      (do (read-name) (named-primary depth))
      (read-number 0x7fffffffffffffff 0))))

(word postfix (depth) 0
  (primary depth)
  (skip-space)
  (if (eq (ld64 lookahead) 91)
    (do (require-expression-type 1)
        (read-index depth)
        (emit-string-byte))))

(word unary (depth) 0
  (skip-space)
  ; If the statement parser already read the first name, the lookahead
  ; belongs to the token after that operand.
  (if (bor (bor (ld64 pending-name) (ld64 pending-primary)) (ne (ld64 lookahead) 45))
    (do (postfix depth) (ret)))
  (if (leu 256 depth) (exit 1))
  (advance)
  (skip-space)
  ; A literal operand may have magnitude 2^63 only after unary minus.
  (if (decimal-digit (ld64 lookahead))
    (do (st64 0 expression-type) (read-number 0x8000000000000000 1))
    (do (unary (add depth 1))
        (if (band (ld64 expression-type) 1) (exit 1)) ; only i64 and f64 are numeric
        (if (eq (ld64 expression-type) 2)
          (do (code-byte 0x48) (code-byte 0x0f) (code-byte 0xba)
              (code-byte 0x3c) (code-byte 0x24) (code-byte 63)) ; btc qword [rsp],63
          (emit-negation)))))

(word cast-to-f64 () 0
  (if (eq (ld64 expression-type) 2) (ret))
  (require-expression-type 0)
  (code-byte 0x58) ; pop rax
  (code-byte 0xf2) (code-byte 0x48) (code-byte 0x0f) (code-byte 0x2a) (code-byte 0xc0) ; cvtsi2sd xmm0,rax
  (code-byte 0x66) (code-byte 0x48) (code-byte 0x0f) (code-byte 0x7e) (code-byte 0xc0) ; movq rax,xmm0
  (code-byte 0x50)
  (st64 2 expression-type))

(word cast-operand (depth) 0
  (unary depth)
  (skip-space)
  (while (band (eq (ld64 line-break) 0) (byte-pair 97 115))
    (read-cast-type)
    (skip-space)
    (if (streq name-buffer (ld64 name-length) kw-f64)
      (cast-to-f64)
      (if (streq name-buffer (ld64 name-length) kw-i64)
        (do (if (eq (ld64 expression-type) 3)
              (st64 0 expression-type) ; bool uses canonical 0 or 1 on the stack
              (require-expression-type 0)))
        (do (require-expression-type 0)
            (if (streq name-buffer (ld64 name-length) kw-i8)
              (do (code-byte 0x58) (code-byte 0x48) (code-byte 0x0f)
                  (code-byte 0xbe) (code-byte 0xc0) (code-byte 0x50)) ; sign-extend al to rax
              (do (if (eq (streq name-buffer (ld64 name-length) kw-usize) 0) (exit 1))
                  ; usize is supported at the end of a checked index only.
                  (if (ne (ld64 lookahead) 93) (exit 1))
                  (ret))))))))

(word emit-float-arithmetic (operator) 0
  (local opcode)
  (set opcode (if (eq operator 43) 0x58
                (if (eq operator 45) 0x5c
                  (if (eq operator 42) 0x59 0x5e))))
  (emit-float-operands)
  (code-byte 0xf2) (code-byte 0x0f) (code-byte opcode) (code-byte 0xc1)
  (code-byte 0x66) (code-byte 0x48) (code-byte 0x0f) (code-byte 0x7e) (code-byte 0xc0)
  (code-byte 0x50))

(word product (depth) 0
  (local operator type)
  (cast-operand depth)
  (set type (ld64 expression-type))
  (skip-space)
  (set operator (ld64 lookahead))
  (while (bor (eq operator 42) (bor (eq operator 47) (eq operator 37)))
    (if (band type 1) (exit 1))
    (advance)
    (cast-operand depth)
    (require-expression-type type)
    (if type
      (do (if (eq operator 37) (exit 1))
          (emit-float-arithmetic operator))
      (if (eq operator 42) (emit-operator operator) (emit-division operator)))
    (skip-space)
    (set operator (ld64 lookahead))))

(word additive (depth) 0
  (local operator type)
  (product depth)
  (set type (ld64 expression-type))
  (while (bor (eq (ld64 lookahead) 43) (eq (ld64 lookahead) 45))
    (if (band type 1) (exit 1))
    (set operator (ld64 lookahead))
    (advance)
    (product depth)
    (require-expression-type type)
    (if type (emit-float-arithmetic operator) (emit-operator operator))))

(word emit-bitwise (opcode) 0
  (code-byte 0x59) (code-byte 0x58) ; pop rcx; pop rax
  (code-byte 0x48) (code-byte opcode) (code-byte 0xc8)
  (code-byte 0x50)) ; push rax

(word emit-shift (operator) 0
  (code-byte 0x59) (code-byte 0x58) ; pop count, then value
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xf9) (code-byte 64) ; cmp rcx, 64
  (code-byte 0x72) (code-byte 12) ; unsigned count below width
  (emit-exit-one)
  (code-byte 0x48) (code-byte 0xd3)
  (code-byte (if (eq operator 60) 0xe0 0xf8)) ; shl or sar
  (code-byte 0x50))

(word shifts (depth) 0
  (local operator)
  (additive depth)
  (while (bor (byte-pair 60 60) (byte-pair 62 62))
    (set operator (ld64 lookahead))
    (advance) (advance)
    (require-expression-type 0)
    (additive depth)
    (require-expression-type 0)
    (emit-shift operator)))

(word bitwise-and (depth) 0
  (shifts depth)
  (while (band (eq (ld64 lookahead) 38) (ne (ld64 following-byte) 38))
    (advance)
    (require-expression-type 0)
    (shifts depth)
    (require-expression-type 0)
    (emit-bitwise 0x21)))

(word bitwise-xor (depth) 0
  (bitwise-and depth)
  (while (eq (ld64 lookahead) 94)
    (advance)
    (require-expression-type 0)
    (bitwise-and depth)
    (require-expression-type 0)
    (emit-bitwise 0x31)))

(word expression (depth) 0
  (bitwise-xor depth)
  (while (band (eq (ld64 lookahead) 124) (ne (ld64 following-byte) 124))
    (advance)
    (require-expression-type 0)
    (bitwise-xor depth)
    (require-expression-type 0)
    (emit-bitwise 0x09)))

(word end-statement () 0
  (if (eq (ld64 lookahead) 59)
    (advance)
    (if (band (eq (ld64 line-break) 0) (ne (ld64 lookahead) 125)) (exit 1))))

(word read-escaped-byte () 1
  (local c high low)
  (set c (ld64 lookahead))
  (advance)
  (if (eq c 110) (ret 10))
  (if (eq c 114) (ret 13))
  (if (eq c 116) (ret 9))
  (if (eq c 48) (ret 0))
  (if (bor (eq c 34) (eq c 92)) (ret c))
  (if (ne c 120) (exit 1))
  (set high (hex-digit (ld64 lookahead)))
  (advance)
  (set low (hex-digit (ld64 lookahead)))
  (advance)
  (if (bor (eq high -1) (eq low -1)) (exit 1))
  (bor (shl high 4) low))

(word emit-write-all () 0
  (local retry)
  (set retry (ld64 code-length))
  (code-byte 0xb8) (code-dword 1) ; SYS_write
  (code-byte 0x0f) (code-byte 0x05)
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xf8) (code-byte 0xfc) ; cmp rax, -EINTR
  (code-byte 0x0f) (code-byte 0x84)
  (code-dword (sub retry (add (ld64 code-length) 4)))
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0)
  (code-byte 0x7f) (code-byte 12) ; positive write count
  (emit-exit-one)
  (code-byte 0x48) (code-byte 0x01) (code-byte 0xc6) ; advance buffer
  (code-byte 0x48) (code-byte 0x29) (code-byte 0xc2) ; subtract bytes written
  (code-byte 0x0f) (code-byte 0x85)
  (code-dword (sub retry (add (ld64 code-length) 4))))

(word emit-print-write (start length) 0
  (code-byte 0xbf) (code-dword 1) ; stdout
  (code-byte 0x48) (code-byte 0x8d) (code-byte 0x35) ; lea rsi, [rip + disp32]
  (code-dword (sub start (add (ld64 code-length) 4)))
  (code-byte 0xba) (code-dword length)
  (emit-write-all))

; Pop an i64 and format its unsigned magnitude backwards in 24 bytes.
; Unsigned division also handles the magnitude of i64::MIN.
(word emit-print-integer () 0
  (local nonnegative digits positive)
  (code-byte 0x58) ; pop rax
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xec) (code-byte 24) ; reserve buffer
  (code-byte 0x48) (code-byte 0x8d) (code-byte 0x74) (code-byte 0x24) (code-byte 24) ; rsi = end
  (code-byte 0x49) (code-byte 0x89) (code-byte 0xc0) ; preserve original sign in r8
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0)
  (code-byte 0x0f) (code-byte 0x89) ; jns past negation
  (set nonnegative (reserve-displacement))
  (code-byte 0x48) (code-byte 0xf7) (code-byte 0xd8) ; neg rax
  (resolve-branch nonnegative)
  (code-byte 0xb9) (code-dword 10)
  (set digits (ld64 code-length))
  (code-byte 0x31) (code-byte 0xd2) ; xor edx,edx
  (code-byte 0x48) (code-byte 0xf7) (code-byte 0xf1) ; div rcx
  (code-byte 0x80) (code-byte 0xc2) (code-byte 48) ; dl = ASCII digit
  (code-byte 0x48) (code-byte 0xff) (code-byte 0xce) ; dec rsi
  (code-byte 0x88) (code-byte 0x16) ; mov [rsi],dl
  (code-byte 0x48) (code-byte 0x85) (code-byte 0xc0)
  (code-byte 0x0f) (code-byte 0x85)
  (code-dword (sub digits (add (ld64 code-length) 4)))
  (code-byte 0x4d) (code-byte 0x85) (code-byte 0xc0) ; test r8,r8
  (code-byte 0x0f) (code-byte 0x89)
  (set positive (reserve-displacement))
  (code-byte 0x48) (code-byte 0xff) (code-byte 0xce) ; dec rsi
  (code-byte 0xc6) (code-byte 0x06) (code-byte 45) ; prepend '-'
  (resolve-branch positive)
  (code-byte 0x48) (code-byte 0x8d) (code-byte 0x54) (code-byte 0x24) (code-byte 24)
  (code-byte 0x48) (code-byte 0x29) (code-byte 0xf2) ; length = end - rsi
  (code-byte 0xbf) (code-dword 1)
  (emit-write-all)
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xc4) (code-byte 24))

(word emit-print-character () 0
  ; The argument is already on the stack. Write its low byte in place.
  (code-byte 0x48) (code-byte 0x89) (code-byte 0xe6) ; mov rsi,rsp
  (code-byte 0xba) (code-dword 1)
  (code-byte 0xbf) (code-dword 1)
  (emit-write-all)
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xc4) (code-byte 8))

(word read-print-number (depth byte-only) 0
  (use-effects 4)
  (if (leu 256 depth) (exit 1))
  (expression (add depth 1))
  (require-expression-type 0)
  (token-byte 41)
  (if byte-only (emit-print-character) (emit-print-integer)))

(word read-quoted-bytes () 0
  (local c)
  (while (ne (ld64 lookahead) 34)
    (set c (ld64 lookahead))
    (if (bor (eq c -1) (newline c)) (exit 1))
    (advance)
    (if (eq c 92) (set c (read-escaped-byte)))
    (code-byte c))
  (advance))

; A string value occupies one stack slot. It points to a read-only
; record with a 32-bit byte count followed by the exact literal bytes.
(word emit-string-literal () 0
  (local skip-offset start)
  (advance)
  (code-byte 0xe9)
  (set skip-offset (reserve-displacement))
  (set start (ld64 code-length))
  (code-dword 0)
  (read-quoted-bytes)
  (st32 (sub (ld64 code-length) (add start 4)) (add code start))
  (resolve-branch skip-offset)
  (code-byte 0x48) (code-byte 0x8d) (code-byte 0x05) ; lea rax,[rip+disp32]
  (code-dword (sub start (add (ld64 code-length) 4)))
  (code-byte 0x50)
  (st64 1 expression-type))

(word emit-print-string () 0
  (local empty)
  (code-byte 0x5e) ; pop rsi, record pointer
  (code-byte 0x8b) (code-byte 0x16) ; mov edx,[rsi]
  (code-byte 0x48) (code-byte 0x83) (code-byte 0xc6) (code-byte 4) ; skip the length
  (code-byte 0x85) (code-byte 0xd2) ; test edx,edx
  (code-byte 0x0f) (code-byte 0x84)
  (set empty (reserve-displacement))
  (code-byte 0xbf) (code-dword 1)
  (emit-write-all)
  (resolve-branch empty))

; After parsing the literal into the mapped code segment, skip over its
; bytes and write them from that location. No heap or stack data is needed.
(word read-print (depth) 0
  (local start skip-offset length)
  (use-effects 4)
  (skip-space)
  (if (ne (ld64 lookahead) 34)
    (do (if (leu 256 depth) (exit 1))
        (expression (add depth 1))
        (require-expression-type 1)
        (token-byte 41)
        (emit-print-string)
        (ret)))
  (advance)
  (code-byte 0xe9)
  (set skip-offset (reserve-displacement))
  (set start (ld64 code-length))
  (read-quoted-bytes)
  (token-byte 41)
  (set length (sub (ld64 code-length) start))
  (resolve-branch skip-offset)
  (if length (emit-print-write start length)))

(forward skip-delimited (opening closing) 0)

(word lookahead-position () 1
  (sub (ld64 source-position)
       (add (ne (ld64 lookahead) -1) (ne (ld64 following-byte) -1))))

(word end-command (depth) 0
  ; Inside a command block, whitespace can separate adjacent commands.
  (if (band (ne depth 0) (name-start (ld64 lookahead)))
    (if (whitespace (ld8 (add source-bytes (sub (lookahead-position) 1))))
      (ret)))
  (end-statement))

(word next-is-else () 1
  (local position end byte)
  (set position (lookahead-position))
  (set end (add position 4))
  (if (ltu (ld64 source-size) end) (ret 0))
  (if (eq (streq (add source-bytes position) 4 kw-else) 0) (ret 0))
  (if (eq end (ld64 source-size)) (ret 1))
  (set byte (ld8 (add source-bytes end)))
  (eq (bor (name-start byte) (decimal-digit byte)) 0))

; Classify a value call without consuming lexer state or emitting its arguments.
(word call-has-command-terminator (if-arm) 1
  (local position first second newline-after terminates byte)
  (set position (ld64 source-position))
  (set first (ld64 lookahead))
  (set second (ld64 following-byte))
  (set newline-after (ld64 line-break))
  (advance) ; (
  (skip-delimited 40 41)
  (skip-space)
  (set byte (ld64 lookahead))
  (set terminates (bor (eq byte 59)
    (band (ld64 line-break)
      (bor (bor (name-start byte) (decimal-digit byte))
           (bor (eq byte 40) (band (eq byte 33) (ne (ld64 following-byte) 61)))))))
  ; A value if needs an else. Without one, a bare call in the arm
  ; is a command even when the enclosing function returns a value.
  (if (band if-arm (eq byte 125))
    (do (advance)
        (skip-space)
        (set terminates (eq (next-is-else) 0))))
  (st64 position source-position)
  (st64 first lookahead)
  (st64 second following-byte)
  (st64 newline-after line-break)
  terminates)

(word command-call-slot (command-only if-arm) 1
  (local slot)
  (skip-space)
  (if (bor (ne (ld64 lookahead) 40) (ld64 line-break)) (ret -1))
  (if (print-name) (ret -2))
  (if (print-int-name) (ret -3))
  (if (print-char-name) (ret -4))
  (set slot (find-function))
  (if (eq slot -1) (ret -1))
  (if (band (eq command-only 0) (ne (ld8 (add function-results slot)) 0))
    (if (eq (call-has-command-terminator if-arm) 0) (ret -1)))
  slot)

(word try-command-call (depth command-only) 1
  (local slot)
  (set slot (command-call-slot command-only 0))
  (if (eq slot -1) (ret 0))
  (advance)
  (if (eq slot -2)
    (read-print depth)
    (if (bor (eq slot -3) (eq slot -4))
      (read-print-number depth (eq slot -4))
      (do (read-call slot depth)
          (if (ld8 (add function-results slot)) (code-byte 0x58))))) ; pop discarded result
  (skip-space)
  (end-command depth)
  1)

(forward read-array-shape () 1)
(forward read-array-fill (count stride) 1)

(word emit-local-array-fill (size count stride value) 0
  (code-byte 0x48) (code-byte 0x81) (code-byte 0xec) ; sub rsp, imm32
  (code-dword size)
  (emit-rax-literal value)
  (code-byte 0x48) (code-byte 0x89) (code-byte 0xe7) ; mov rdi,rsp
  (code-byte 0xb9) (code-dword count)
  (code-byte 0xfc) (code-byte 0xf3) ; cld; rep
  (if (eq stride 1)
    (code-byte 0xaa) ; stosb
    (do (code-byte 0x48) (code-byte 0xab)))) ; stosq

(word read-binding (writable depth) 0
  (local slot type shape size count stride value frame-end)
  (set slot (ld64 local-count))
  (if (leu 256 slot) (exit 1))
  (if (band (eq slot 0) (eq (ld64 helper-body) 0))
    (do (code-byte 0x48) (code-byte 0x89) (code-byte 0xe5))) ; main: mov rbp, rsp
  (skip-space)
  (read-name)
  (if (reserved-name) (exit 1))
  (copy name-buffer (slot-name slot) (ld64 name-length))
  (st64 (ld64 name-length) (slot-length-address slot))
  (skip-space)
  (set type -1)
  (set shape 0)
  (if (eq (ld64 lookahead) 58)
    (do (advance) (skip-space)
        (if (eq (ld64 lookahead) 91)
          (set shape (read-array-shape))
          (do (read-name)
              (if (streq name-buffer (ld64 name-length) kw-i64)
                (set type 0)
                (if (streq name-buffer (ld64 name-length) kw-f64)
                  (set type 2)
                  (if (streq name-buffer (ld64 name-length) kw-string)
                    (set type 1)
                    (do (if (eq (streq name-buffer (ld64 name-length) kw-bool) 0) (exit 1))
                        (set type 3)))))))))
  (token-byte 61)
  (if shape
    (do (set count (array-shape-count shape))
        (set stride (array-shape-stride shape))
        (set size (band (add (mul count stride) 7) (bnot 7)))
        (set value (read-array-fill count stride))
        (set type 0)
        (skip-space))
    (do (set size 8)
        (if (eq type -1)
          (read-inferred-expression depth)
          (if (eq type 3)
            (read-bool-expression depth)
            (do (expression depth) (require-expression-type type))))
        (set type (ld64 expression-type))))
  (end-statement)
  (set frame-end (add (local-frame-size slot) size))
  (if (ltu 1048576 frame-end) (exit 1))
  (if shape (emit-local-array-fill size count stride value))
  (st64 frame-end (add local-frame-ends (shl slot 3)))
  (st64 shape (add local-array-shapes (shl slot 3)))
  (st8 type (add local-types slot))
  ; Publish the binding only after its initializer has been emitted.
  (st8 writable (add local-writable slot))
  (st64 (add slot 1) local-count))

(word emit-local-cleanup (base) 0
  (local bytes)
  (set bytes (sub (local-frame-size (ld64 local-count)) (local-frame-size base)))
  (if bytes
    (do (code-byte 0x48) (code-byte 0x81) (code-byte 0xc4) ; add rsp, imm32
        (code-dword bytes))))

; The out-of-range global slot 1024 means no visible array.
(word find-optional-indexed-binding () 1
  (local slot)
  (set slot (find-local))
  (if (ne slot -1)
    (ret (if (local-array-shape slot) (bnot slot) 1024)))
  (if (ne (find-parameter) -1) (ret 1024))
  (set slot (find-global))
  (if (eq slot -1) (ret 1024))
  (if (indexed-count slot) slot 1024))

(word find-indexed-binding () 1
  (local slot)
  (set slot (find-optional-indexed-binding))
  (if (eq slot 1024) (exit 1))
  slot)

(word assignment-start () 1
  (band (eq (ld64 lookahead) 61) (ne (ld64 following-byte) 61)))

(word read-indexed-store (slot depth) 0
  (if (lts slot 0)
    (if (eq (ld8 (add local-writable (bnot slot))) 0) (exit 1))
    (use-effects 1))
  (token-byte 61)
  (emit-indexed-store-address slot)
  (expression depth)
  (require-expression-type 0)
  (end-command depth)
  (emit-indexed-store slot))

(word read-assignment (depth) 0
  (local slot global type)
  (skip-space)
  (if (eq (ld64 lookahead) 91)
    (do (set slot (find-indexed-binding))
        (read-index depth)
        (read-indexed-store slot depth)
        (ret)))
  (set slot (find-local))
  (set global (eq slot -1))
  (if global
    (do (if (ne (find-parameter) -1) (exit 1))
        (use-effects 1)
        (set slot (find-global))
        (if (eq slot -1) (exit 1))
        (if (ne (ld64 (global-field global-counts slot)) 0) (exit 1)))
    (if (bor (eq (ld8 (add local-writable slot)) 0) (ne (local-array-shape slot) 0)) (exit 1)))
  (set type (if global 0 (ld8 (add local-types slot))))
  (token-byte 61)
  (if (eq type 3)
    (read-bool-expression depth)
    (do (expression depth) (require-expression-type type)))
  (end-command depth)
  (if global (emit-scalar-store slot) (emit-local-store slot)))

(word jump-to (target) 0
  (code-byte 0xe9)
  (code-dword (sub target (add (ld64 code-length) 4))))

(word read-return (depth) 0
  (if (ld64 returns-value) (result-expression depth) (skip-space))
  (end-statement)
  ; Leave the result on the stack and jump to the function's normal exit.
  (code-byte 0xe9)
  (st64 (link-branch (ld64 return-sites)) return-sites))

(forward read-loop (depth) 0)
(forward read-loop-block (depth start breaks) 1)
(forward read-loop-if (depth start breaks) 1)

(word block-terminator () 0
  (skip-space)
  (if (eq (ld64 lookahead) 59) (advance)))

(word scan-loop-else () 1
  (skip-space)
  (if (eq (ld64 lookahead) 59) (do (advance) (ret 0)))
  (if (eq (name-start (ld64 lookahead)) 0) (ret 0))
  (read-name)
  (if (else-name) (ret 1))
  ; The next command's initial name is already in name-buffer.
  (st64 1 pending-name)
  0)

(word finish-command-if (depth start breaks false-sites) 1
  (local end-offset then-exits)
  (set then-exits (ld64 command-exits))
  (if (scan-loop-else)
    (do (code-byte 0xe9)
        (set end-offset (reserve-displacement))
        (patch-branch-chain false-sites (ld64 code-length))
        (skip-space)
        (if (eq (ld64 lookahead) 123)
          (do (set breaks (read-loop-block depth start breaks))
              (block-terminator))
          (do (read-name)
              (if (eq (if-name) 0) (exit 1))
              (set breaks (read-loop-if depth start breaks))))
        (resolve-branch end-offset)
        (st64 (band then-exits (ld64 command-exits)) command-exits))
    (do (patch-branch-chain false-sites (ld64 code-length))
        (st64 0 command-exits)))
  breaks)

(word read-loop-if (depth start breaks) 1
  (local false-sites)
  (if (leu 256 depth) (exit 1))
  (set depth (add depth 1))
  (set false-sites (condition-branches depth))
  ; A conditional block shares its enclosing loop's control-flow targets.
  (set breaks (read-loop-block depth start breaks))
  (finish-command-if depth start breaks false-sites))

(word read-command-contents (depth start breaks exits) 1
  (local base writable)
  (set base (ld64 local-count))
  (skip-space)
  (while (bor (ld64 pending-name) (ne (ld64 lookahead) 125))
    (if (ld64 pending-name) (st64 0 pending-name) (read-name))
    (set writable (var-name))
    (if (bor (let-name) writable)
      (read-binding writable depth)
      (if (while-name)
        (read-loop depth)
        (if (if-name)
          (do (set breaks (read-loop-if depth start breaks))
              (set exits (bor exits (ld64 command-exits))))
          (if (return-name)
            (do (read-return depth) (set exits 1))
            (if (bor (break-name) (continue-name))
              (do (skip-space)
                  (if (eq start -1) (exit 1))
                  (end-statement)
                  (set exits 1)
                  (emit-local-cleanup (ld64 loop-local-base))
                  (if (break-name)
                    (do (code-byte 0xe9)
                        (set breaks (link-branch breaks)))
                    (jump-to start)))
              (if (eq (try-command-call depth 1) 0) (read-assignment depth)))))))
    (skip-space))
  (advance)
  (emit-local-cleanup base)
  (st64 base local-count)
  (st64 exits command-exits)
  breaks)

(word read-loop-block (depth start breaks) 1
  (token-byte 123)
  (read-command-contents depth start breaks 0))

(forward read-body-if (depth) 1)

; A body-level if can be a command or the first operand of its final value.
; Classify the first item, retaining any scanned name or emitted operand.
(word scan-first-if-arm (depth) 1
  (local slot)
  (skip-space)
  (if (eq (ld64 lookahead) 125) (ret 1))
  (if (eq (name-start (ld64 lookahead)) 0) (ret 0))
  (read-name)
  (if (if-name)
    (do (if (read-body-if depth) (ret 1))
        (st64 1 pending-primary)
        (ret 0)))
  (skip-space)
  (set slot (if (eq (ld64 lookahead) 91) (find-optional-indexed-binding) 1024))
  (if (ne slot 1024)
    (do (read-index depth)
        (skip-space)
        (if (assignment-start)
          (do (read-indexed-store slot depth) (ret 1)))
        (emit-indexed-load slot)
        (st64 1 pending-primary)
        (ret 0)))
  (st64 1 pending-name)
  (bor (bor (bor (let-name) (var-name)) (bor (while-name) (return-name)))
    (bor (bor (break-name) (continue-name))
      (bor (assignment-start) (ne (command-call-slot (eq (ld64 returns-value) 0) 1) -1)))))

(word read-body-if (depth) 1
  (local false-sites)
  (if (leu 256 depth) (exit 1))
  (set depth (add depth 1))
  (set false-sites (condition-branches depth))
  (token-byte 123)
  (st64 0 command-exits)
  (if (scan-first-if-arm depth)
    (do (drop (read-command-contents depth -1 0 (ld64 command-exits)))
        (drop (finish-command-if depth -1 0 false-sites))
        (ret 1)))
  (expression depth)
  (token-byte 125)
  (finish-value-if depth false-sites)
  0)

(word read-loop (depth) 0
  (local start false-sites breaks outer-loop-base)
  (if (leu 256 depth) (exit 1))
  (set depth (add depth 1))
  (set start (ld64 code-length))
  (set false-sites (condition-branches depth))
  (set outer-loop-base (ld64 loop-local-base))
  (st64 (ld64 local-count) loop-local-base)
  (set breaks (read-loop-block depth start 0))
  (st64 outer-loop-base loop-local-base)
  ; Both a false condition and break exit after the back edge.
  (jump-to start)
  (patch-branch-chain false-sites (ld64 code-length))
  (patch-branch-chain breaks (ld64 code-length))
  (block-terminator))

(word read-statements () 1
  (local writable has-return slot)
  (set has-return 0)
  (skip-space)
  (while (bor (ld64 pending-name) (name-start (ld64 lookahead)))
    (if (ld64 pending-name) (st64 0 pending-name) (read-name))
    (if (eq (try-command-call 0 (eq (ld64 returns-value) 0)) 0)
      (if (if-name)
        (if (eq (read-body-if 0) 0)
          (do (st64 1 pending-primary) (ret has-return))
          (set has-return (bor has-return (ld64 command-exits))))
        (if (while-name)
          (read-loop 0)
          (if (return-name)
            (do (read-return 0) (set has-return 1))
            (do (set writable (var-name))
                (if (bor (let-name) writable)
                  (read-binding writable 0)
                  (do (skip-space)
                      (set slot (if (eq (ld64 lookahead) 91) (find-optional-indexed-binding) 1024))
                      (if (assignment-start)
                        (read-assignment 0)
                        (if (ne slot 1024)
                          (do (read-index 0)
                              (skip-space)
                              (if (assignment-start)
                                (read-indexed-store slot 0)
                                (do (emit-indexed-load slot)
                                    (st64 1 pending-primary)
                                    (ret has-return))))
                          (do (st64 1 pending-name) (ret has-return)))))))))))
    (skip-space))
  has-return)

(word read-function-name () 0
  (if (eq (streq name-buffer (ld64 name-length) kw-fn) 0) (exit 1))
  (if (eq (starts-space) 0) (exit 1))
  (skip-space)
  (read-name))

(word read-parameter () 0
  (local slot length)
  (set slot (ld64 parameter-count))
  (if (leu 32 slot) (exit 1))
  (skip-space)
  (read-name)
  (if (bor (reserved-name) (ne (find-parameter) -1)) (exit 1))
  (set length (ld64 name-length))
  (copy name-buffer (parameter-name slot) length)
  (st64 length (parameter-length-address slot))
  (token-byte 58)
  (skip-space)
  (read-name)
  (if (streq name-buffer (ld64 name-length) kw-i64)
    (st8 0 (add parameter-types slot))
    (if (streq name-buffer (ld64 name-length) kw-string)
      (st8 1 (add parameter-types slot))
      (if (streq name-buffer (ld64 name-length) kw-f64)
        (st8 2 (add parameter-types slot))
        (do (if (eq (streq name-buffer (ld64 name-length) kw-bool) 0) (exit 1))
            (st8 3 (add parameter-types slot))))))
  (st64 (add slot 1) parameter-count))

(word read-effect () 0
  (local flag)
  (skip-space)
  (read-name)
  (set flag (if (streq name-buffer (ld64 name-length) effect-mut) 1
              (if (streq name-buffer (ld64 name-length) effect-panic) 2
                (if (streq name-buffer (ld64 name-length) effect-io) 4
                  (if (streq name-buffer (ld64 name-length) effect-div) 8 0)))))
  (if (bor (eq flag 0) (ne (band (ld64 declared-effects) flag) 0)) (exit 1))
  (st64 (bor (ld64 declared-effects) flag) declared-effects)
  (skip-space))

(word read-signature () 0
  (st64 0 parameter-count)
  (st64 0 returns-value)
  (st64 0 explicit-effects)
  (st64 0 declared-effects)
  (st64 0 used-effects)
  (token-byte 40)
  (skip-space)
  (if (ne (ld64 lookahead) 41)
    (do (read-parameter)
        (skip-space)
        (while (eq (ld64 lookahead) 44)
          (advance)
          (read-parameter)
          (skip-space))))
  (token-byte 41)
  (skip-space)
  (if (eq (ld64 lookahead) 45)
    (do (expect-text arrow)
        (skip-space)
        (read-name)
        (if (streq name-buffer (ld64 name-length) kw-i64)
          (st64 1 returns-value)
          (if (streq name-buffer (ld64 name-length) kw-bool)
            (st64 2 returns-value)
            (do (if (eq (streq name-buffer (ld64 name-length) kw-f64) 0) (exit 1))
                (st64 3 returns-value))))
        (skip-space)))
  (if (name-start (ld64 lookahead))
    (do (read-name)
        (if (eq (streq name-buffer (ld64 name-length) kw-with) 0) (exit 1))
        (st64 1 explicit-effects)
        (read-effect)
        (while (eq (ld64 lookahead) 44) (advance) (read-effect))))
  (token-byte 123))

(word read-body () 0
  (local has-return)
  (st64 0 local-count)
  (st64 0 pending-name)
  (st64 0 pending-primary)
  (st64 0 return-sites)
  (set has-return (read-statements))
  ; A loop can be skipped. Accept a body without a tail expression only
  ; when its statements guarantee that every path returns.
  (if (ld64 returns-value)
    (if (bor (bor (ld64 pending-name) (ld64 pending-primary))
          (bor (eq has-return 0) (ne (ld64 lookahead) 125)))
      (result-expression 0))
    (if (bor (ld64 pending-name) (ld64 pending-primary)) (exit 1)))
  (token-byte 125)
  (patch-branch-chain (ld64 return-sites) (ld64 code-length)))

(word save-effects (slot) 0
  (st8 (ld64 declared-effects) (add function-declared-effects slot))
  (st8 (bor (ld64 declared-effects) (ld64 used-effects)) (add function-effects slot)))

(word read-helper () 0
  (local slot)
  (set slot (find-function))
  (if (eq slot -1) (exit 1))
  (st64 slot current-function)
  (st64 (ld64 code-length) (function-offset-address slot))
  (read-signature)

  ; push rbp; mov rbp, rsp. Saved rbp and return address belong to the caller.
  (code-byte 0x55)
  (code-byte 0x48) (code-byte 0x89) (code-byte 0xe5)
  (read-body)
  (if (ld64 returns-value) (code-byte 0x58))
  (code-byte 0xc9) (code-byte 0xc3) ; leave; ret
  (save-effects slot))

(word read-constant-integer () 1
  (skip-space)
  (if (eq (ld64 lookahead) 45)
    (do (advance)
        (skip-space)
        (ret (neg (read-literal 0x8000000000000000)))))
  (read-literal (if (number-radix) -1 0x7fffffffffffffff)))

(word read-constant-initializer () 1
  (local value right result operator signs)
  (set value (read-constant-integer))
  (skip-space)
  (set operator (ld64 lookahead))
  (while (bor (eq operator 43) (eq operator 45))
    (advance)
    (set right (read-constant-integer))
    (if (eq operator 43)
      (do (set result (add value right))
          (set signs (bxor right result)))
      (do (set result (sub value right))
          (set signs (bxor value right))))
    ; Signed overflow means the high bit is set in both XORs.
    (if (lts (band (bxor value result) signs) 0) (exit 1))
    (set value result)
    (skip-space)
    (set operator (ld64 lookahead)))
  value)

(word read-array-shape () 1
  (local count stride)
  (token-byte 91)
  (skip-space)
  (read-name)
  (if (streq name-buffer (ld64 name-length) kw-i8)
    (set stride 1)
    (do (if (eq (streq name-buffer (ld64 name-length) kw-i64) 0) (exit 1))
        (set stride 8)))
  (token-byte 59)
  (skip-space)
  (set count (read-literal 1073741824))
  (if (eq count 0) (exit 1))
  (token-byte 93)
  (bor (shl count 1) (eq stride 8)))

(word read-array-fill (count stride) 1
  (local value repeats)
  (token-byte 91)
  (set value (read-constant-initializer))
  (if (band (eq stride 1) (bor (lts value -128) (lts 127 value))) (exit 1))
  (token-byte 59)
  (skip-space)
  (set repeats (read-literal 1073741824))
  ; A short zero fill is equivalent to a full zero fill.
  (if (bor (eq repeats 0) (ltu count repeats)) (exit 1))
  (if (band (ne value 0) (ne count repeats)) (exit 1))
  (token-byte 93)
  value)

(word read-global () 0
  (local slot stride count shape offset size value)
  (set slot (ld64 global-count))
  (if (leu 1024 slot) (exit 1))
  (skip-space)
  (read-name)
  (if (bor (reserved-name) (bor (main-name)
        (bor (ne (find-global) -1) (ne (find-function) -1)))) (exit 1))
  (copy name-buffer (global-name slot) (ld64 name-length))
  (st64 (ld64 name-length) (global-field global-name-lengths slot))
  (token-byte 58)
  (skip-space)
  (set count 0)
  (set stride 8)
  (if (eq (ld64 lookahead) 91)
    (do (set shape (read-array-shape))
        (set count (array-shape-count shape))
        (set stride (array-shape-stride shape)))
    (do (read-name)
        (if (eq (streq name-buffer (ld64 name-length) kw-i64) 0) (exit 1))))
  (token-byte 61)
  (set value (if count (read-array-fill count stride) (read-constant-initializer)))
  (st64 count (global-field global-counts slot))
  (st64 stride (global-field global-strides slot))
  (skip-space)
  (end-statement)
  (set offset (ld64 globals-size))
  (if (eq stride 8) (set offset (band (add offset 7) (bnot 7))))
  (set size (add offset (mul stride (if count count 1))))
  (if (ltu 1073741824 size) (exit 1))
  (st64 offset (global-field global-offsets slot))
  (st64 value (global-field global-values slot))
  (st64 size globals-size)
  (st64 (lookahead-position) (global-field global-source-ends slot))
  (st64 (add slot 1) global-count))

(word seek-source (position) 0
  (st64 position source-position)
  (st64 0 lookahead)
  (st64 0 line-break)
  (st64 (read-byte) following-byte)
  (advance))

(word read-next-function-name (collect-globals) 0
  (local slot)
  (skip-space)
  (read-name)
  (while (var-name)
    (if collect-globals
      (read-global)
      (do (set slot (ld64 next-global-to-skip))
          (if (leu (ld64 global-count) slot) (exit 1))
          (seek-source (ld64 (global-field global-source-ends slot)))
          (st64 (add slot 1) next-global-to-skip)))
    (skip-space)
    (read-name))
  (read-function-name))

; Skip strings and comments as single lexical regions. Body syntax and
; string escapes are validated during emission.
(word skip-delimited (opening closing) 0
  (local depth byte)
  (set depth 1)
  (while depth
    (skip-space)
    (set byte (ld64 lookahead))
    (if (eq byte -1) (exit 1))
    (advance)
    (if (eq byte opening) (set depth (add depth 1)))
    (if (eq byte closing) (set depth (sub depth 1)))
    (if (eq byte 34)
      (do (while (ne (ld64 lookahead) 34)
            (if (eq (ld64 lookahead) 92) (advance))
            (if (eq (ld64 lookahead) -1) (exit 1))
            (advance))
          (advance)))))

(word read-main-signature () 0
  (read-signature)
  (if (bor (ne (ld64 parameter-count) 0) (ne (ld64 returns-value) 1)) (exit 1)))

(word check-source-end () 0
  (skip-space)
  (if (ne (ld64 lookahead) -1) (exit 1)))

(word collect-signatures () 0
  (local slot length)
  (read-next-function-name 1)
  (while (eq (main-name) 0)
    (set slot (ld64 function-count))
    (if (leu 2048 slot) (exit 1))
    (if (bor (reserved-name) (bor (ne (find-function) -1) (ne (find-global) -1))) (exit 1))
    (set length (ld64 name-length))
    (copy name-buffer (function-name slot) length)
    (st64 length (function-length-address slot))
    (read-signature)
    (st64 (ld64 parameter-count) (function-arity-address slot))
    (copy parameter-types (add function-parameter-types (shl slot 5)) (ld64 parameter-count))
    (st8 (ld64 returns-value) (add function-results slot))
    (st64 (add slot 1) function-count)
    (skip-delimited 123 125)
    (read-next-function-name 1))
  (read-main-signature)
  (skip-delimited 123 125)
  (check-source-end))

(word resolve-calls () 0
  (local call site slot)
  (set call 0)
  (while (ltu call (ld64 call-count))
    (set site (ld32 (add call-sites (shl call 2))))
    (set slot (band (ld32 (add call-edges (shl call 2))) 4095))
    (st32 (sub (ld64 (function-offset-address slot)) (add site 4)) (add code site))
    (set call (add call 1))))

; Effects grow monotonically on unannotated callers. Explicit rows are
; contracts, even on recursive edges and in unreachable code.
(word check-call-effects () 0
  (local changed call edge caller target declared required effects combined)
  (set changed 1)
  (while changed
    (set changed 0)
    (set call 0)
    (while (ltu call (ld64 call-count))
      (set edge (ld32 (add call-edges (shl call 2))))
      (set caller (shr edge 12))
      (set target (band edge 4095))
      (set declared (ld8 (add function-declared-effects caller)))
      (set required (ld8 (add function-effects target)))
      (if declared
        (if (ne (band required (bnot declared)) 0) (exit 1))
        (do (set effects (ld8 (add function-effects caller)))
            (set combined (bor effects required))
            (if (ne effects combined)
              (do (st8 combined (add function-effects caller)) (set changed 1)))))
      (set call (add call 1)))))

(word read-program () 0
  (load-source)
  (seek-source 0)
  (collect-signatures)
  (seek-source 0)
  (st64 1 helper-body)
  (read-next-function-name 0)
  (while (eq (main-name) 0)
    (read-helper)
    (read-next-function-name 0))
  (st64 0 helper-body)
  (read-main-signature)
  (st64 (ld64 function-count) current-function)
  (st64 (ld64 code-length) main-offset)
  (emit-global-initializers)
  (read-body)
  (check-source-end)
  (save-effects (ld64 current-function))
  (check-call-effects)
  (resolve-calls))

(word put16 (x) 0
  (putb x)
  (putb (shr x 8)))

(word put32 (x) 0
  (put16 x)
  (put16 (shr x 16)))

(word relocate-address (site address) 0
  (local immediate)
  (while site
    (set immediate (add code (sub site 1)))
    (set site (ld32 immediate))
    (st32 address immediate)))

(word relocate-globals (base) 0
  (local slot)
  (set slot 0)
  (while (ltu slot (ld64 global-count))
    (relocate-address (ld64 (global-field global-fixups slot))
      (add base (ld64 (global-field global-offsets slot))))
    (set slot (add slot 1)))
  (relocate-address (ld64 argv-fixups) (add base (ld64 argv-offset))))

(word emit-header (body-length start) 0
  (local base ehsize phsize entry size segments storage data-base)
  (set base 0x400000)
  (set ehsize 64)
  (set phsize 56)
  (set storage (ld64 globals-size))
  (set segments (if storage 2 1))
  (set entry (add ehsize (mul phsize segments)))
  (set size (add entry body-length))
  (if storage
    (do (set data-base (band (add (add base size) 4095) (bnot 4095)))
        (if (ltu data-base 0x500000) (set data-base 0x500000))
        (relocate-globals data-base)))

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
  (put16 segments)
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
  ; A file-size-zero RW segment maps the arrays as demand-zero memory.
  (if storage
    (do (put32 1) (put32 6)
        (putn 0) (putn data-base) (putn data-base)
        (putn 0) (putn storage) (putn 4096))))

(word put-bytes (address length) 0
  (local i)
  (set i 0)
  (while (ltu i length)
    (putb (ld8 (add address i)))
    (set i (add i 1))))

(word emit-trap-code (message-length) 0
  (putb 0xb8) (put32 1)          ; mov eax, SYS_write
  (putb 0xbf) (put32 2)          ; mov edi, STDERR_FILENO
  (putb 0x48) (putb 0x8d) (putb 0x35)
  (put32 19)                    ; lea rsi, [rip + 19], address of the message
  (putb 0xba) (put32 message-length) ; mov edx, message length
  (putb 0x0f) (putb 0x05)
  (putb 0xb8) (put32 60)         ; mov eax, SYS_exit
  (putb 0xbf) (put32 1)
  (putb 0x0f) (putb 0x05))

(word emit-overflow (operator length) 0
  (emit-trap-code (add 32 length))
  (put-bytes overflow-prefix)
  (put-bytes operator length)
  (putb 41) (putb 10))

(word emit-zero-divisor (message length) 0
  (emit-trap-code (add length 1))
  (put-bytes message length)
  (putb 10))

(word patch-division-trap (slot target message-length) 1
  (local site)
  (set site (ld64 (division-trap-head slot)))
  (if (eq site 0) (ret target))
  (patch-branch-chain site target)
  (add target (add 36 message-length)))

; The optional stubs follow the main exit sequence. Lay out the suffix
; before writing the ELF header, then emit only the referenced stubs.
(word layout-division-traps (target) 1
  (set target (patch-division-trap 0 target 25))
  (set target (patch-division-trap 1 target 26))
  (set target (patch-division-trap 2 target 33))
  (patch-division-trap 3 target 33))

(word emit-elf () 0
  (local length status entry-offset)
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
  ; End main before the optional entry trampoline so fallthrough and
  ; explicit returns share the same exit.
  (code-byte 0x5f)
  (code-byte 0xb8) (code-dword 60)
  (code-byte 0x0f) (code-byte 0x05)
  (if (ld64 argv-fixups)
    (do (st64 (band (add (ld64 globals-size) 7) (bnot 7)) argv-offset)
        (st64 (add (ld64 argv-offset) 16) globals-size)
        (emit-argv-start)))
  (set length (ld64 code-length))
  (set entry-offset (binary-stubs-size))
  (if (ld64 needs-neg-overflow)
    (set entry-offset (add entry-offset (neg-stub-size))))
  (emit-header (add entry-offset (layout-division-traps length))
    (add entry-offset (ld64 main-offset)))
  (if (ld64 needs-neg-overflow) (emit-overflow overflow-neg))
  (emit-overflow overflow-add)
  (emit-overflow overflow-sub)
  (emit-overflow overflow-mul)
  (put-bytes code length)
  (if (ld64 (division-trap-head 0)) (emit-zero-divisor division-by-zero))
  (if (ld64 (division-trap-head 1)) (emit-zero-divisor remainder-by-zero))
  (if (ld64 (division-trap-head 2)) (emit-overflow overflow-div))
  (if (ld64 (division-trap-head 3)) (emit-overflow overflow-rem)))

(word main () 0
  (read-program)
  (emit-elf))
