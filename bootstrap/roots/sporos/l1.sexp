; L1, the typed assembler of bootstrap root A, written in L1-0.
;
; The lexer, SPR1 emission, and staging of output follow l1-0.sexp.
; L1 adds units and provenance masks to the source signatures, and verifies
; every typed word before output. The stdin/stdout contract is Asm1.asm1:
; SPR1 with the annotations erased on success, exit 1 and no output on refusal.
; See formal/Sporos/Asm1.lean, formal/Sporos/Labels.lean and
; bootstrap/model/l1_diff.py.

; ---------------------------------------------------------------- buffers

(data inbuf i8 16777216)          ; the text, fewer than 2^24 bytes
(data cbuf i8 9437184)            ; code of the current word: 2^20 instructions of at most 9 bytes
(data abuf i8 12582912)           ; annotations of the current word: 2^20 of 12 bytes
(data wstore i8 67108864)         ; encoded words, in definition order
(data dstore i8 67108864)         ; encoded read-only data items, in order

; globals: name (address, length), kind (1 word, 2 writable, 3 read-only), value
(data g-a i64 131072)
(data g-l i64 131072)
(data g-k i64 131072)
(data g-v i64 131072)
; words, by index
(data w-ins i64 65536)
(data w-outs i64 65536)
(data w-def i64 65536)
(data w-off i64 65536)
(data w-len i64 65536)
; L1 signature pointers (zero means an entirely unannotated side)
(data w-ty-in i64 65536)
(data w-ty-out i64 65536)
(data g-unit i64 131072)
(data header-in i64 1024)
(data header-out i64 65536)
; L1 per-word verifier
(data pc-unit i64 1048576)
(data flow-code i64 2097152)
(data flow-count i64 1)
(data typed-mode i64 1)
(data ds-types i64 1)
(data rs-types i64 1)
(data local-types i64 1)
(data type-live i64 1)
; locals of the current word; local 0 is the arena base and has no name
(data l-a i64 1024)
(data l-l i64 1024)

; ---------------------------------------------------------------- scalars

(data inlen i64 1)
(data ip i64 1)                   ; next byte to lex
(data depth i64 1)                ; lists open
(data tk i64 1)                   ; current token: 0 end, 1 (, 2 ), 3 atom, 4 string
(data ta i64 1)                   ; its address
(data tl i64 1)                   ; its length
(data ng i64 1)
(data nw i64 1)
(data nr i64 1)                   ; read-only items
(data nitems i64 1)               ; all data items
(data arena i64 1)
(data dlen i64 1)
(data wslen i64 1)
(data nloc i64 1)
(data ccount i64 1)               ; instructions of the current word
(data cblen i64 1)
(data acount i64 1)
(data ablen i64 1)
(data curd i64 1)                 ; current height: data stack
(data cura i64 1)                 ; auxiliary stack
(data live i64 1)                 ; 0: control does not reach this point
(data wouts i64 1)                ; results of the current word

; ---------------------------------------------------------------- constants

(text kwtext "wordforwarddatatexttablelocaldoifwhileretsetpicktorfromrrfetch")
(table kwoff i8 0 4 11 15 19 24 29 31 33 38 41 44 48 51 56 62)
(text pntext "dupdropswapoverrotniptuckaddsubmuldivumodudivsmodsnegbandborbxorbnotshlshrsareqneltultsleulesld8st8ld16st16ld32st32ld64st64copyfillmcmpallocmarkreleasestreqstrhashtnewtputtgetgetbputbputnexitclockcoresensorprovgetconfgetdemand")
(table pnoff i8 0 3 7 11 15 18 21 25 28 31 34 38 42 46 50 53 57 60 64 68 71 74 77 79 81 84 87 90 93 96 99 103 107 111 115 119 123 127 131 135 140 144 151 156 163 167 171 175 179 183 187 191 196 200 206 213 220 226)
; operands taken and results pushed by each primitive, in opcode order
(table pins i8 1 1 2 2 3 2 2 2 2 2 2 2 2 2 1 2 2 2 1 2 2 2 2 2 2 2 2 2 1 2 1 2 1 2 1 2 3 3 3 1 0 1 4 2 0 3 2 0 1 1 1 0 0 1 1 1 2)
(table pouts i8 2 0 2 3 3 1 3 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 0 1 0 1 0 1 0 0 0 1 1 1 0 1 1 1 0 2 1 0 0 0 1 1 1 2 2 1)
(text kw-i64 "i64")
(text kw-i8 "i8")
(text kw-main "main")
(text kw-local "local")

; ---------------------------------------------------------------- arrays

(word at64 (base i) 1 (ld64 (add base (shl i 3))))
(word put64 (v base i) 0 (st64 v (add base (shl i 3))))

; ---------------------------------------------------------------- lexer

; printable ASCII except ( ) " ;
(word atomch (c) 1
  (band (band (leu 33 c) (leu c 126))
        (band (band (ne c 40) (ne c 41)) (band (ne c 34) (ne c 59)))))

(word wsch (c) 1
  (bor (bor (eq c 32) (eq c 10)) (bor (eq c 9) (eq c 13))))

(word peekc () 1 (ld8 (add inbuf (ld64 ip))))
(word more () 1 (ltu (ld64 ip) (ld64 inlen)))
(word bump () 0 (st64 (add (ld64 ip) 1) ip))

; the next token into tk, ta, tl
(word next () 0
  (local c s go)
  (set go 1)
  (while go
    (if (eq (more) 0)
      (do (st64 0 tk) (set go 0))
      (do
        (set c (peekc))
        (if (wsch c)
          (bump)
          (if (eq c 59)
            (do (while (if (more) (ne (peekc) 10) 0) (bump))
                (if (more) (bump)))
            (do
              (set go 0)
              (if (eq c 40)
                (do (if (leu 1024 (ld64 depth)) (exit 1))
                    (st64 (add (ld64 depth) 1) depth)
                    (bump)
                    (st64 1 tk))
                (if (eq c 41)
                  (do (if (eq (ld64 depth) 0) (exit 1))
                      (st64 (sub (ld64 depth) 1) depth)
                      (bump)
                      (st64 2 tk))
                  (if (eq c 34)
                    (do (bump)
                        (set s (ld64 ip))
                        (while (if (more) (ne (peekc) 34) 0) (bump))
                        (if (eq (more) 0) (exit 1))
                        (st64 (add inbuf s) ta)
                        (st64 (sub (ld64 ip) s) tl)
                        (bump)
                        (st64 4 tk))
                    (if (atomch c)
                      (do (set s (ld64 ip))
                          (while (if (more) (atomch (peekc)) 0) (bump))
                          (st64 (add inbuf s) ta)
                          (st64 (sub (ld64 ip) s) tl)
                          (st64 3 tk))
                      (exit 1))))))))))))

(word need-atom () 0 (if (ne (ld64 tk) 3) (exit 1)))
(word need-rp () 0 (if (ne (ld64 tk) 2) (exit 1)))

; ---------------------------------------------------------------- names

; index of (a, l) in a list of n names packed in txt with offsets off, or n
(word nameidx (a l txt off n) 1
  (local i k)
  (set i 0)
  (set k n)
  (while (ltu i n)
    (if (streq a l (add txt (ld8 (add off i))) (sub (ld8 (add off (add i 1))) (ld8 (add off i))))
      (do (set k i) (set i n))
      (set i (add i 1))))
  k)

(word kwidx (a l) 1 (nameidx a l (drop kwtext) (drop kwoff) 15))
(word primidx (a l) 1 (nameidx a l (drop pntext) (drop pnoff) 57))

; ---------------------------------------------------------------- literals

(word isdig (c) 1 (band (leu 48 c) (leu c 57)))

(word litshaped (a l) 1
  (if (eq l 0) 0
    (if (eq (ld8 a) 45)
      (if (ltu l 2) 0 (isdig (ld8 (add a 1))))
      (isdig (ld8 a)))))

; the value of a digit in base 10 or 16 (lower case), or 99
(word digv (c base) 1
  (if (ltu c 48) 99
    (if (leu c 57) (sub c 48)
      (if (eq base 16)
        (if (ltu c 97) 99 (if (leu c 102) (sub c 87) 99))
        99))))

; a magnitude below 2^64, or refuse
(word magn (a l) 1
  (local base i acc v)
  (set base 10)
  (set i 0)
  (if (ltu 2 l)
    (if (eq (ld8 a) 48)
      (if (eq (ld8 (add a 1)) 120) (do (set base 16) (set i 2)))))
  (set acc 0)
  (while (ltu i l)
    (set v (digv (ld8 (add a i)) base))
    (if (eq v 99) (exit 1))
    (if (ltu (divu (sub -1 v) base) acc) (exit 1))
    (set acc (add (mul acc base) v))
    (set i (add i 1)))
  acc)

; the word a literal denotes, or refuse; the atom is literal-shaped
(word litval (a l) 1
  (local m)
  (if (eq (ld8 a) 45)
    (do (set m (magn (add a 1) (sub l 1)))
        (if (ltu 0x8000000000000000 m) (exit 1))
        (neg m))
    (magn a l)))

; a literal below cap, or refuse
(word smalllit (a l cap) 1
  (local v)
  (if (eq (litshaped a l) 0) (exit 1))
  (set v (litval a l))
  (if (leu cap v) (exit 1))
  v)

(word width (a l) 1
  (if (streq a l kw-i64) 8 (if (streq a l kw-i8) 1 (exit 1))))

; ---------------------------------------------------------------- environment

; index of a global, or -1
(word gfind (a l) 1
  (local i r n)
  (set n (ld64 ng))
  (set i 0)
  (set r -1)
  (while (ltu i n)
    (if (streq a l (at64 g-a i) (at64 g-l i))
      (do (set r i) (set i n))
      (set i (add i 1))))
  r)

(word gadd (a l k v) 0
  (local i)
  (set i (ld64 ng))
  (put64 a g-a i)
  (put64 l g-l i)
  (put64 k g-k i)
  (put64 v g-v i)
  (st64 (add i 1) ng))

(word reserved (a l) 1
  (bor (ltu (kwidx a l) 15) (ltu (primidx a l) 57)))

; a name that may be declared
(word free (a l) 1
  (band (eq (litshaped a l) 0) (band (eq (reserved a l) 0) (eq (gfind a l) -1))))

; index of a local, or -1
(word lfind (a l) 1
  (local i r n)
  (set n (ld64 nloc))
  (set i 1)
  (set r -1)
  (while (ltu i n)
    (if (streq a l (at64 l-a i) (at64 l-l i))
      (do (set r i) (set i n))
      (set i (add i 1))))
  r)

; ---------------------------------------------------------------- emitting

; A flow entry packs the instruction index above the 24-bit code-buffer offset,
; or carries a sign bit and a pointer to a region with two event boundaries. Branch opcodes themselves
; are omitted from this stream. They remain in the ordinary SPR1 code.
(word flow-append (event) 0
  (local i)
  (set i (ld64 flow-count))
  (if (leu 2097152 i) (exit 1))
  (put64 event flow-code i)
  (st64 (add i 1) flow-count))

(word flow-open (kind) 1
  (local p)
  (if (eq (ld64 typed-mode) 0) (ret 0))
  (set p (alloc 24))
  (put64 kind p 0)
  (flow-append (bor p 0x8000000000000000))
  p)

(word flow-boundary (p slot) 0
  (if (ne p 0) (put64 (ld64 flow-count) p slot)))

; start an instruction; a word has fewer than 2^20
(word op1 (b) 0
  (if (leu 1048575 (ld64 ccount)) (exit 1))
  (if (ld64 typed-mode)
    (do (put64 0 pc-unit (ld64 ccount))
        (if (eq (band (leu 0x88 b) (leu b 0x8a)) 0)
          (flow-append (bor (shl (ld64 ccount) 24) (ld64 cblen))))))
  (st8 b (add cbuf (ld64 cblen)))
  (st64 (add (ld64 cblen) 1) cblen)
  (st64 (add (ld64 ccount) 1) ccount))

(word imm32 (x) 0
  (st32 x (add cbuf (ld64 cblen)))
  (st64 (add (ld64 cblen) 4) cblen))

(word i-lit (v) 0
  (op1 0x80)
  (st64 v (add cbuf (ld64 cblen)))
  (st64 (add (ld64 cblen) 8) cblen))

(word i-op32 (op x) 0 (op1 op) (imm32 x))

; a forward jump; returns where its target goes
(word i-jfwd (op) 1 (op1 op) (ld64 cblen) (imm32 0))
(word patch (off t) 0 (st32 t (add cbuf off)))

; an annotation; heights must fit 32 bits, a word has fewer than 2^20
(word ann (pos d a) 0
  (local p)
  (if (leu 0x100000000 d) (exit 1))
  (if (leu 0x100000000 a) (exit 1))
  (if (leu 1048575 (ld64 acount)) (exit 1))
  (set p (add abuf (ld64 ablen)))
  (st32 pos p)
  (st32 d (add p 4))
  (st32 a (add p 8))
  (st64 (add (ld64 ablen) 12) ablen)
  (st64 (add (ld64 acount) 1) acount))

; control reaches here with at least k values
(word need (k) 0
  (if (eq (ld64 live) 0) (exit 1))
  (if (ltu (ld64 curd) k) (exit 1)))

(word dset (d) 0 (st64 d curd))

; ---------------------------------------------------------------- forms

; each handler starts on the token after the list head and consumes the ")"
(forward cform () 0)
(forward cseq () 0)

(word catom () 0
  (local a l i g)
  (set a (ld64 ta))
  (set l (ld64 tl))
  (if (litshaped a l)
    (do (i-lit (litval a l)) (dset (add (ld64 curd) 1)))
    (do
      (set i (lfind a l))
      (if (ne i -1)
        (do (i-op32 0x86 i) (dset (add (ld64 curd) 1)))
        (do
          (set g (gfind a l))
          (if (eq g -1) (exit 1))
          (if (eq (at64 g-k g) 2)
            (do (i-op32 0x86 0)
                (i-lit (at64 g-v g))
                (op1 7)
                (put64 (at64 g-unit g) pc-unit (sub (ld64 ccount) 1))
                (dset (add (ld64 curd) 1)))
            (if (eq (at64 g-k g) 3)
              (do (i-op32 0x81 (at64 g-v g)) (dset (add (ld64 curd) 2)))
              (exit 1))))))))

(word cif () 0
  (local d1 a1 p1 p2 dt at lt region)
  (if (eq (ld64 tk) 2) (exit 1))
  (cform)
  (need 1)
  (set d1 (sub (ld64 curd) 1))
  (set a1 (ld64 cura))
  (dset d1)
  (set region (flow-open 1))
  (set p1 (i-jfwd 0x89))
  (if (eq (ld64 tk) 2) (exit 1))
  (cform)
  (flow-boundary region 1)
  (set dt (ld64 curd))
  (set at (ld64 cura))
  (set lt (ld64 live))
  (if (eq (ld64 tk) 2)
    (do
      (if lt (if (bor (ne dt d1) (ne at a1)) (exit 1)))
      (patch p1 (ld64 ccount))
      (ann (ld64 ccount) d1 a1)
      (dset d1)
      (st64 a1 cura)
      (st64 1 live))
    (do
      (set p2 0)
      (if lt (set p2 (i-jfwd 0x88)))
      (patch p1 (ld64 ccount))
      (ann (ld64 ccount) d1 a1)
      (dset d1)
      (st64 a1 cura)
      (st64 1 live)
      (cform)
      (need-rp)
      (if lt (patch p2 (ld64 ccount)))
      (if (ld64 live)
        (do
          (if lt (if (bor (ne dt (ld64 curd)) (ne at (ld64 cura))) (exit 1)))
          (ann (ld64 ccount) (ld64 curd) (ld64 cura)))
        (if lt
          (do (dset dt) (st64 at cura) (st64 1 live) (ann (ld64 ccount) dt at))))))
  (flow-boundary region 2)
  (next))

(word cwhile () 0
  (local pos d0 a0 d1 a1 p1 region)
  (if (eq (ld64 tk) 2) (exit 1))
  (set region (flow-open 2))
  (set pos (ld64 ccount))
  (set d0 (ld64 curd))
  (set a0 (ld64 cura))
  (ann pos d0 a0)
  (cform)
  (need 1)
  (set d1 (sub (ld64 curd) 1))
  (set a1 (ld64 cura))
  (dset d1)
  (flow-boundary region 1)
  (set p1 (i-jfwd 0x89))
  (cseq)
  (if (ld64 live)
    (do (if (bor (ne (ld64 curd) d0) (ne (ld64 cura) a0)) (exit 1))
        (i-op32 0x88 pos)))
  (flow-boundary region 2)
  (patch p1 (ld64 ccount))
  (ann (ld64 ccount) d1 a1)
  (dset d1)
  (st64 a1 cura)
  (st64 1 live))

(word cret () 0
  (cseq)
  (if (eq (ld64 live) 0) (exit 1))
  (if (bor (ne (ld64 curd) (ld64 wouts)) (ne (ld64 cura) 0)) (exit 1))
  (op1 0x8c)
  (st64 0 live))

(word cset () 0
  (local i)
  (need-atom)
  (set i (lfind (ld64 ta) (ld64 tl)))
  (if (eq i -1) (exit 1))
  (next)
  (cseq)
  (need 1)
  (i-op32 0x87 i)
  (dset (sub (ld64 curd) 1)))

(word cpick () 0
  (local v)
  (need-atom)
  (if (eq (litshaped (ld64 ta) (ld64 tl)) 0) (exit 1))
  (set v (litval (ld64 ta) (ld64 tl)))
  (if (leu (ld64 curd) v) (exit 1))
  (if (leu 0x100000000 v) (exit 1))
  (next)
  (need-rp)
  (i-op32 0x82 v)
  (dset (add (ld64 curd) 1))
  (next))

(word ctor () 0
  (cseq)
  (need 1)
  (op1 0x83)
  (dset (sub (ld64 curd) 1))
  (st64 (add (ld64 cura) 1) cura))

; fromr (pop 1) and rfetch (pop 0)
(word crst (op pop) 0
  (need-rp)
  (if (eq (ld64 cura) 0) (exit 1))
  (op1 op)
  (dset (add (ld64 curd) 1))
  (st64 (sub (ld64 cura) pop) cura)
  (next))

(word cprim (p) 0
  (local k)
  (cseq)
  (set k (ld8 (add (drop pins) p)))
  (need k)
  (op1 p)
  (if (eq p 50)
    (st64 0 live)
    (dset (add (sub (ld64 curd) k) (ld8 (add (drop pouts) p))))))

(word ccall (a l) 0
  (local g w d)
  (set g (gfind a l))
  (if (eq g -1) (exit 1))
  (if (ne (at64 g-k g) 1) (exit 1))
  (set w (at64 g-v g))
  (cseq)
  (if (eq (ld64 live) 0) (exit 1))
  (set d (add (ld64 curd) 1))
  (if (ltu d (at64 w-ins w)) (exit 1))
  (i-op32 0x86 0)
  (i-op32 0x8b w)
  (dset (add (sub d (at64 w-ins w)) (at64 w-outs w))))

; a list form; the current token is its head
(word clist () 0
  (local a l kw p)
  (need-atom)
  (set a (ld64 ta))
  (set l (ld64 tl))
  (set kw (kwidx a l))
  (next)
  (if (eq kw 6) (cseq)
  (if (eq kw 7) (cif)
  (if (eq kw 8) (cwhile)
  (if (eq kw 9) (cret)
  (if (eq kw 10) (cset)
  (if (eq kw 11) (cpick)
  (if (eq kw 12) (ctor)
  (if (eq kw 13) (crst 0x84 1)
  (if (eq kw 14) (crst 0x85 0)
  (if (ltu kw 15) (exit 1)
    (do (set p (primidx a l))
        (if (ltu p 57) (cprim p) (ccall a l))))))))))))))

; forms up to the closing ")", which it consumes
(word cseq () 0
  (while (ne (ld64 tk) 2)
    (if (eq (ld64 live) 0) (exit 1))
    (cform))
  (next))

(word cform () 0
  (if (eq (ld64 tk) 3)
    (do (catom) (next))
    (if (eq (ld64 tk) 1)
      (do (next) (clist))
      (exit 1))))

; ---------------------------------------------------------------- top level

(word additem () 0
  (if (leu 65535 (ld64 nitems)) (exit 1))
  (st64 (add (ld64 nitems) 1) nitems))

; a word, not yet defined; fewer than 2^16 words with the entry word
(word addword (a l ins o) 1
  (local wi)
  (set wi (ld64 nw))
  (if (leu 65534 wi) (exit 1))
  (put64 ins w-ins wi)
  (put64 o w-outs wi)
  (put64 0 w-def wi)
  (gadd a l 1 wi)
  (st64 (add wi 1) nw)
  wi)

(word addlocal () 0
  (if (leu 1024 (ld64 nloc)) (exit 1))
  (put64 (ld64 ta) l-a (ld64 nloc))
  (put64 (ld64 tl) l-l (ld64 nloc))
  (st64 (add (ld64 nloc) 1) nloc))

; ---------------------------------------------------------------- L1 annotations
;
; A type is a unit in the high bits and a provenance mask in the low four.
; Unit 0 is unknown, 2 is dimensionless, and a unit's low bit marks an address.
; A nonempty dimension is a sorted list of base names and signed exponents.
; Exponents are canonical two's-complement lists of 32-bit limbs. Terminals
; 0 and 1 stand for infinitely many zero limbs or all-one limbs respectively.

(text kw-u "u")
(text kw-measured "measured")
(text kw-input "input")
(text kw-clock "clock")
(text kw-literal "literal")

(word limb (v tail) 1
  (local p)
  (if (bor (band (eq tail 0) (eq v 0))
           (band (eq tail 1) (eq v 0xffffffff)))
    (ret tail))
  (set p (alloc 16))
  (put64 v p 0)
  (put64 tail p 1)
  p)

(word wide-word (v) 1
  (limb (band v 0xffffffff) (limb (shr v 32) (shr v 63))))

(word wide-add (a b carry) 1
  (local x y at bt n)
  (if (band (leu a 1) (leu b 1))
    (do (set n (sub carry (add a b)))
        (ret (limb (band n 0xffffffff) (shr n 63)))))
  (if (leu a 1)
    (do (set x (band (neg a) 0xffffffff)) (set at a))
    (do (set x (at64 a 0)) (set at (at64 a 1))))
  (if (leu b 1)
    (do (set y (band (neg b) 0xffffffff)) (set bt b))
    (do (set y (at64 b 0)) (set bt (at64 b 1))))
  (set n (add (add x y) carry))
  (limb (band n 0xffffffff) (wide-add at bt (shr n 32))))

(word wide-not (a) 1
  (if (leu a 1) (ret (bxor a 1)))
  (limb (bxor (at64 a 0) 0xffffffff) (wide-not (at64 a 1))))

(word wide-eq (a b) 1
  (while (ne a b)
    (if (bor (leu a 1) (leu b 1)) (ret 0))
    (if (ne (at64 a 0) (at64 b 0)) (ret 0))
    (set a (at64 a 1))
    (set b (at64 b 1)))
  1)

; Compare base names as byte strings. Return -1, 0 or 1.
(word compare-name (a n b m) 1
  (local i x y)
  (set i 0)
  (while (band (ltu i n) (ltu i m))
    (set x (ld8 (add a i)))
    (set y (ld8 (add b i)))
    (if (ne x y) (ret (if (ltu x y) -1 1)))
    (set i (add i 1)))
  (if (eq n m) 0 (if (ltu n m) -1 1)))

(word term (a n exponent rest) 1
  (local p)
  (if (eq exponent 0) (ret rest))
  (set p (alloc 32))
  (put64 a p 0)
  (put64 n p 1)
  (put64 exponent p 2)
  (put64 rest p 3)
  p)

(word dim-add (a n exponent d) 1
  (local order)
  (if (eq exponent 0) (ret d))
  (if (eq d 2) (ret (term a n exponent d)))
  (set order (compare-name a n (at64 d 0) (at64 d 1)))
  (if (eq order -1) (ret (term a n exponent d)))
  (if (eq order 0)
    (ret (term a n (wide-add exponent (at64 d 2) 0) (at64 d 3))))
  (term (at64 d 0) (at64 d 1) (at64 d 2)
    (dim-add a n exponent (at64 d 3))))

(word dim-eq (a b) 1
  (while (ne a b)
    (if (bor (eq a 2) (eq b 2)) (ret 0))
    (if (ne (compare-name (at64 a 0) (at64 a 1) (at64 b 0) (at64 b 1)) 0) (ret 0))
    (if (eq (wide-eq (at64 a 2) (at64 b 2)) 0) (ret 0))
    (set a (at64 a 3))
    (set b (at64 b 3)))
  1)

(word dim-combine (a b inverse) 1
  (local exponent)
  (while (ne b 2)
    (set exponent (at64 b 2))
    (if inverse (set exponent (wide-add (wide-not exponent) 0 1)))
    (set a (dim-add (at64 b 0) (at64 b 1) exponent a))
    (set b (at64 b 3)))
  a)

(word pack-type (u m) 1 (bor (shl u 4) m))
(word unit-of (t) 1 (shr t 4))
(word labels-of (t) 1 (band t 15))
(word as-dim (u) 1 (if (band u 1) 0 u))
(word unit-eq (a b) 1
  (if (eq a b) (ret 1))
  (if (bor (bor (eq a 0) (eq b 0)) (ne (band a 1) (band b 1))) (ret 0))
  (dim-eq (band a -2) (band b -2)))

(word same-type (a b) 1
  (if (ne (labels-of a) (labels-of b)) (ret 0))
  (unit-eq (unit-of a) (unit-of b)))

(word unify-unit (a b) 1
  (if (eq a 0) (ret b))
  (if (eq b 0) (ret a))
  (if (eq (unit-eq a b) 0) (exit 1))
  a)

(word require-type (v req) 0
  (if (ne (band (labels-of v) (labels-of req)) (labels-of req)) (exit 1))
  (drop (unify-unit (as-dim (unit-of v)) (as-dim (unit-of req)))))

; Current token is the opening parenthesis. A unit is (u BASE EXP ...).
(word parse-unit () 1
  (local d a n exponent)
  (if (ne (ld64 tk) 1) (exit 1))
  (st64 1 typed-mode)
  (next)
  (need-atom)
  (if (eq (streq (ld64 ta) (ld64 tl) kw-u) 0) (exit 1))
  (next)
  (set d 2)
  (while (ne (ld64 tk) 2)
    (need-atom)
    (set a (ld64 ta))
    (set n (ld64 tl))
    (if (litshaped a n) (exit 1))
    (next)
    (need-atom)
    (if (eq (litshaped (ld64 ta) (ld64 tl)) 0) (exit 1))
    (set exponent (wide-word (litval (ld64 ta) (ld64 tl))))
    (set d (dim-add a n exponent d))
    (next))
  (next)
  d)

; After the opening result parenthesis, or after the parameter name.
(word parse-type () 1
  (local d mask a n)
  (set d (parse-unit))
  (set mask 0)
  (while (ne (ld64 tk) 2)
    (need-atom)
    (set a (ld64 ta))
    (set n (ld64 tl))
    (if (streq a n kw-measured) (set mask (bor mask 1))
    (if (streq a n kw-input) (set mask (bor mask 2))
    (if (streq a n kw-clock) (set mask (bor mask 4))
    (if (streq a n kw-literal) (set mask (bor mask 8))
      (exit 1)))))
    (next))
  (pack-type d mask))

; Save each name in the ordinary local table and its type in the header buffer.
(word parse-params () 1
  (local annotated i t)
  (if (ne (ld64 tk) 1) (exit 1))
  (next)
  (st64 1 nloc)
  (while (ne (ld64 tk) 2)
    (set annotated (eq (ld64 tk) 1))
    (if annotated (next))
    (need-atom)
    (set i (sub (ld64 nloc) 1))
    (addlocal)
    (next)
    (set t 0)
    (if annotated
      (do (if (ne (ld64 tk) 2) (set t (parse-type)))
          (next)))
    (put64 t header-in i))
  (next)
  (sub (ld64 nloc) 1))

(word parse-results () 1
  (local n)
  (if (eq (ld64 tk) 3)
    (do (set n (smalllit (ld64 ta) (ld64 tl) 65536))
        (next)
        (fill header-out (shl n 3) 0)
        (ret n)))
  (if (ne (ld64 tk) 1) (exit 1))
  (next)
  (set n 0)
  (while (ne (ld64 tk) 2)
    (if (leu 65535 n) (exit 1))
    (if (ne (ld64 tk) 1) (exit 1))
    (next)
    (put64 (parse-type) header-out n)
    (set n (add n 1))
    (next))
  (next)
  n)

(word save-types (src n) 1
  (local bytes dst i)
  (set i 0)
  (while (ltu i n)
    (if (ne (at64 src i) 0)
      (do (set bytes (shl n 3))
          (set dst (alloc bytes))
          (copy src dst bytes)
          (ret dst)))
    (set i (add i 1)))
  0)

(word sign-word (wi n o) 0
  (put64 (save-types header-in n) w-ty-in wi)
  (put64 (save-types header-out o) w-ty-out wi))

(word sig-type (p i) 1 (if (eq p 0) 0 (at64 p i)))

(word require-same-types (p buf n) 0
  (local i)
  (set i 0)
  (while (ltu i n)
    (if (eq (same-type (sig-type p i) (at64 buf i)) 0) (exit 1))
    (set i (add i 1))))

; ---------------------------------------------------------------- L1 checking
;
; The L1₀ emitter fixes stack heights and lowers structured control flow.
; Analyse its instruction indices, keeping a type for each data-stack,
; return-stack and local slot. An emitted data address also carries its
; source unit (the unit is deliberately absent from SPR1).
;
; The two stacks are immutable lists. Locals use a sparse binary tree over the
; ten bits of a local index (1024 slots). Snapshots share the root and a write
; updates only its path. A zero subtree represents unknown, unlabelled slots.
; All allocations for a word's analysis are released before the next word.

(word cell (head tail) 1
  (local p)
  (set p (alloc 16))
  (put64 head p 0)
  (put64 tail p 1)
  p)

(word head-of (p) 1 (if (eq p 0) (exit 1)) (at64 p 0))
(word tail-of (p) 1 (if (eq p 0) (exit 1)) (at64 p 1))

(word list-drop (p n) 1
  (while n
    (set p (tail-of p))
    (set n (sub n 1)))
  p)

(word local-child (p branch) 1 (if (eq p 0) 0 (at64 p branch)))

(word local-node (p left right) 1
  (if (band (eq left 0) (eq right 0)) (ret 0))
  (if (band (eq left (local-child p 0)) (eq right (local-child p 1))) (ret p))
  (cell left right))

(word local-get (p i bit) 1
  (while (ne bit 0)
    (set p (local-child p (ne (band i bit) 0)))
    (set bit (shr bit 1)))
  p)

(word local-set (p i bit v) 1
  (local left right)
  (if (eq bit 0) (ret (if (same-type p v) p v)))
  (set left (local-child p 0))
  (set right (local-child p 1))
  (if (band i bit)
    (set right (local-set right i (shr bit 1) v))
    (set left (local-set left i (shr bit 1) v)))
  (local-node p left right))

(word join-type (a b) 1
  (local u v)
  (set u (unit-of a))
  (set v (unit-of b))
  (if (eq (unit-eq u v) 0)
    (do (if (band (ne u 0) (ne v 0)) (exit 1))
        (set u 0)))
  (pack-type u (band (labels-of a) (labels-of b))))

(word join-locals (a b bit) 1
  (if (eq a b) (ret a))
  (if (eq bit 0) (ret (join-type a b)))
  (local-node a
    (join-locals (local-child a 0) (local-child b 0) (shr bit 1))
    (join-locals (local-child a 1) (local-child b 1) (shr bit 1))))

(word same-locals (a b bit) 1
  (if (eq a b) (ret 1))
  (if (eq bit 0) (ret (same-type a b)))
  (if (eq (same-locals (local-child a 0) (local-child b 0) (shr bit 1)) 0)
    (ret 0))
  (same-locals (local-child a 1) (local-child b 1) (shr bit 1)))

(word join-list (old new) 1
  (local h t)
  (if (eq old new) (ret old))
  (set h (join-type (head-of old) (head-of new)))
  (set t (join-list (tail-of old) (tail-of new)))
  (if (band (eq h (head-of old)) (eq t (tail-of old))) (ret old))
  (cell h t))

(word push-type (t) 0 (st64 (cell t (ld64 ds-types)) ds-types))

(word scalar-unit (u) 1 (bor (eq u 0) (eq u 2)))

; Primitive units follow Asm1.primTy. The two arguments are deepest first.
(word arithmetic-unit (p a b) 1
  (local ua ub pa pb)
  (set ua (unit-of a))
  (set ub (unit-of b))
  (set pa (band ua 1))
  (set pb (band ub 1))
  (if (eq p 7)
    (do (if pa (do (if (eq (scalar-unit ub) 0) (exit 1)) (ret ua)))
        (if pb (do (if (eq (scalar-unit ua) 0) (exit 1)) (ret ub)))
        (ret (unify-unit ua ub))))
  (if (eq p 8)
    (do (if pa
          (do (if pb (do (drop (unify-unit ua ub)) (ret 0)))
              (if (eq (scalar-unit ub) 0) (exit 1))
              (ret ua)))
        (ret (unify-unit (as-dim ua) (as-dim ub)))))
  (if (band (leu 22 p) (leu p 27))
    (do (drop (unify-unit ua ub)) (ret 2)))
  (set ua (as-dim ua))
  (set ub (as-dim ub))
  (if (bor (eq p 11) (eq p 13)) (ret (unify-unit ua ub)))
  (if (bor (eq ua 0) (eq ub 0)) (ret 0))
  (dim-combine ua ub (ne p 9)))

(word primitive-flow (p data-unit) 0
  (local n count i a b c args result v mask u)
  (set n (ld8 (add (drop pins) p)))
  (set count (ld8 (add (drop pouts) p)))
  (set args (ld64 ds-types))
  (set mask 0)
  (set i 0)
  (while (ltu i n)
    (set mask (bor mask (labels-of (head-of args))))
    (set args (tail-of args))
    (set i (add i 1)))
  (set result args)
  (set args (ld64 ds-types))
  (if (leu 1 n) (set c (head-of args)))
  (if (leu 2 n) (set b (head-of (tail-of args))))
  (if (leu 3 n) (set a (head-of (list-drop args 2))))
  (st64 result ds-types)
  (if (eq p 0) (do (push-type c) (push-type c) (ret)))
  (if (eq p 2) (do (push-type c) (push-type b) (ret)))
  (if (eq p 3) (do (push-type b) (push-type c) (push-type b) (ret)))
  (if (eq p 4) (do (push-type b) (push-type c) (push-type a) (ret)))
  (if (eq p 5) (do (push-type c) (ret)))
  (if (eq p 6) (do (push-type c) (push-type b) (push-type c) (ret)))
  (if (bor (eq p 54) (eq p 55)) (do (push-type c) (push-type mask) (ret)))
  (if (eq p 56) (do (push-type b) (ret)))
  (set u 0)
  (if (ne data-unit 0) (set u data-unit)
    (if (bor (band (leu 7 p) (leu p 13)) (band (leu 22 p) (leu p 27)))
      (set u (arithmetic-unit p b c))))
  (if (eq p 14) (set u (as-dim (unit-of c))))
  (if (band (leu 28 p) (leu p 35))
    (do (set v (unit-of c))
        (if (band v 1)
          (if (band p 1)
            (drop (unify-unit (band v -2) (as-dim (unit-of b))))
            (set u (band v -2))))))
  (if (eq p 53) (set mask (bor mask 1)))
  (if (eq p 47) (set mask (bor mask 2)))
  (if (eq p 51) (set mask (bor mask 4)))
  (set v (pack-type u mask))
  (while count (push-type v) (set count (sub count 1))))

; The stack is last argument first. The emitted arena argument is on top.
(word check-args (stack signature n) 1
  (while n
    (set n (sub n 1))
    (require-type (head-of stack) (sig-type signature n))
    (set stack (tail-of stack)))
  stack)

(word call-flow (w) 0
  (local stack o i)
  (set stack (tail-of (ld64 ds-types)))
  (st64 (check-args stack (at64 w-ty-in w) (sub (at64 w-ins w) 1)) ds-types)
  (set i 0)
  (set o (at64 w-outs w))
  (while (ltu i o)
    (push-type (sig-type (at64 w-ty-out w) i))
    (set i (add i 1))))

(word instruction-flow (op imm pc wi) 0
  (local v)
  (if (ltu op 57)
    (do (primitive-flow op (at64 pc-unit pc))
        (if (eq op 50) (st64 0 type-live))
        (ret)))
  (if (eq op 0x80) (push-type 8)
  (if (eq op 0x81) (do (push-type 0) (push-type 0))
  (if (eq op 0x82) (push-type (head-of (list-drop (ld64 ds-types) imm)))
  (if (eq op 0x83)
    (do (st64 (cell (head-of (ld64 ds-types)) (ld64 rs-types)) rs-types)
        (st64 (tail-of (ld64 ds-types)) ds-types))
  (if (eq op 0x84)
    (do (push-type (head-of (ld64 rs-types)))
        (st64 (tail-of (ld64 rs-types)) rs-types))
  (if (eq op 0x85) (push-type (head-of (ld64 rs-types)))
  (if (eq op 0x86) (push-type (local-get (ld64 local-types) imm 512))
  (if (eq op 0x87)
    (do (set v (head-of (ld64 ds-types)))
        (st64 (tail-of (ld64 ds-types)) ds-types)
        (st64 (local-set (ld64 local-types) imm 512 v) local-types))
  (if (eq op 0x8b) (call-flow imm)
  (if (eq op 0x8c)
    (do (if (ne (check-args (ld64 ds-types) (at64 w-ty-out wi) (at64 w-outs wi)) 0) (exit 1))
        (st64 0 type-live))
    (exit 1))))))))))))

; The emitter records contiguous flow regions while lowering each if and while.
; Checking a loop recursively keeps its exit from flowing to the next form
; until the head stabilises, as in Asm1.iterLoop. A null state is unreachable.

(word snapshot () 1
  (local s)
  (if (eq (ld64 type-live) 0) (ret 0))
  (set s (alloc 24))
  (put64 (ld64 ds-types) s 0)
  (put64 (ld64 rs-types) s 1)
  (put64 (ld64 local-types) s 2)
  s)

(word restore-state (s) 0
  (st64 (ne s 0) type-live)
  (if (ne s 0)
    (do (st64 (at64 s 0) ds-types)
        (st64 (at64 s 1) rs-types)
        (st64 (at64 s 2) local-types))))

(word join-state (a b) 1
  (local d r l s)
  (if (eq a 0) (ret b))
  (if (eq b 0) (ret a))
  (set d (join-list (at64 a 0) (at64 b 0)))
  (set r (join-list (at64 a 1) (at64 b 1)))
  (set l (join-locals (at64 a 2) (at64 b 2) 512))
  (set s (alloc 24))
  (put64 d s 0)
  (put64 r s 1)
  (put64 l s 2)
  s)

(word same-list (a b) 1
  (while (ne a b)
    (if (bor (eq a 0) (eq b 0)) (ret 0))
    (if (eq (same-type (head-of a) (head-of b)) 0) (ret 0))
    (set a (tail-of a))
    (set b (tail-of b)))
  1)

(word same-state (a b) 1
  (if (eq a b) (ret 1))
  (if (bor (eq a 0) (eq b 0)) (ret 0))
  (if (eq (same-list (at64 a 0) (at64 b 0)) 0) (ret 0))
  (if (eq (same-list (at64 a 1) (at64 b 1)) 0) (ret 0))
  (same-locals (at64 a 2) (at64 b 2) 512))

(word state-slots (p) 1
  (local n)
  (set n 0)
  (while (ne p 0)
    (set p (tail-of p))
    (set n (add n 1)))
  n)

(forward check-range (wi first end) 0)

(word check-if (wi first then-end end) 0
  (local before yes)
  (st64 (tail-of (ld64 ds-types)) ds-types)
  (set before (snapshot))
  (check-range wi first then-end)
  (set yes (snapshot))
  (restore-state before)
  (check-range wi then-end end)
  (restore-state (join-state yes (snapshot))))

(word check-loop (wi first cond-end end) 0
  (local entry head after new-head remaining)
  (set entry (snapshot))
  (set head entry)
  (set remaining (add 2 (mul 5
    (add (state-slots (ld64 ds-types))
      (add (state-slots (ld64 rs-types)) (ld64 nloc))))))
  (while remaining
    (restore-state head)
    (check-range wi first cond-end)
    (if (eq (ld64 type-live) 0) (exit 1))
    (st64 (tail-of (ld64 ds-types)) ds-types)
    (set after (snapshot))
    (check-range wi cond-end end)
    (set new-head (join-state entry (snapshot)))
    (if (same-state head new-head)
      (do (restore-state after) (ret)))
    (set head new-head)
    (set remaining (sub remaining 1)))
  (exit 1))

(word check-range (wi first end) 0
  (local e p mid stop pos op imm)
  (while (ltu first end)
    (if (eq (ld64 type-live) 0) (exit 1))
    (set e (at64 flow-code first))
    (set first (add first 1))
    (if (lts e 0)
      (do (set p (band e 0x7fffffffffffffff))
          (set mid (at64 p 1))
          (set stop (at64 p 2))
          (if (eq (at64 p 0) 1)
            (check-if wi first mid stop)
            (check-loop wi first mid stop))
          (set first stop))
      (do (set pos (add cbuf (band e 0xffffff)))
          (set op (ld8 pos))
          (set imm 0)
          (if (bor (bor (eq op 0x81) (eq op 0x82))
                   (bor (eq op 0x86) (bor (eq op 0x87) (eq op 0x8b))))
            (set imm (ld32 (add pos 1))))
          (instruction-flow op imm (shr e 24) wi)))))

(word check-word-types (wi) 0
  (local i n)
  (if (eq (ld64 typed-mode) 0) (ret))
  (st64 1 type-live)
  (st64 0 ds-types)
  (st64 0 rs-types)
  (st64 0 local-types)
  (set i 0)
  (set n (sub (at64 w-ins wi) 1))
  (while (ltu i n)
    (push-type (sig-type (at64 w-ty-in wi) i))
    (set i (add i 1)))
  (push-type 0)
  (check-range wi 0 (ld64 flow-count)))

; every local may be declared, and no two are the same
(word checklocals () 0
  (local i j n)
  (set n (ld64 nloc))
  (set i 1)
  (while (ltu i n)
    (if (eq (free (at64 l-a i) (at64 l-l i)) 0) (exit 1))
    (set j 1)
    (while (ltu j i)
      (if (streq (at64 l-a i) (at64 l-l i) (at64 l-a j) (at64 l-l j)) (exit 1))
      (set j (add j 1)))
    (set i (add i 1))))

; k bytes at the end of the data store; returns their offset
(word dreserve (k) 1
  (local p)
  (set p (ld64 dlen))
  (if (ltu 67108864 (add p k)) (exit 1))
  (st64 (add p k) dlen)
  p)

(word dput-item (a l) 0
  (local p)
  (set p (dreserve (add l 4)))
  (st32 l (add dstore p))
  (copy a (add dstore (add p 4)) l))

(word titem (w) 0
  (local v)
  (if (eq (litshaped (ld64 ta) (ld64 tl)) 0) (exit 1))
  (set v (litval (ld64 ta) (ld64 tl)))
  (if (eq w 8)
    (st64 v (add dstore (dreserve 8)))
    (do (if (band (leu 256 v) (ltu v 0xffffffffffffff80)) (exit 1))
        (st8 v (add dstore (dreserve 1))))))

(word storeword (wi ins o nl) 0
  (local p sz)
  (set sz (add 20 (add (ld64 cblen) (ld64 ablen))))
  (set p (ld64 wslen))
  (if (ltu 67108864 (add p sz)) (exit 1))
  (st32 ins (add wstore p))
  (st32 o (add wstore (add p 4)))
  (st32 nl (add wstore (add p 8)))
  (st32 (ld64 ccount) (add wstore (add p 12)))
  (st32 (ld64 acount) (add wstore (add p 16)))
  (copy cbuf (add wstore (add p 20)) (ld64 cblen))
  (copy abuf (add wstore (add p (add 20 (ld64 cblen)))) (ld64 ablen))
  (put64 p w-off wi)
  (put64 sz w-len wi)
  (put64 1 w-def wi)
  (st64 (add p sz) wslen))

; (data NAME TYPE COUNT [UNIT])
(word tdata () 0
  (local na nl w c u)
  (need-atom)
  (set na (ld64 ta))
  (set nl (ld64 tl))
  (next)
  (need-atom)
  (set w (width (ld64 ta) (ld64 tl)))
  (next)
  (need-atom)
  (set c (smalllit (ld64 ta) (ld64 tl) 0x10000000000))
  (next)
  (set u 0)
  (if (ne (ld64 tk) 2) (set u (bor (parse-unit) 1)))
  (need-rp)
  (if (eq (free na nl) 0) (exit 1))
  (if (leu 0x10000000000 (add (ld64 arena) (mul w c))) (exit 1))
  (additem)
  (put64 u g-unit (ld64 ng))
  (gadd na nl 2 (ld64 arena))
  (st64 (add (ld64 arena) (mul w c)) arena)
  (next))

; (text NAME "BYTES")
(word ttext () 0
  (local na nl)
  (need-atom)
  (set na (ld64 ta))
  (set nl (ld64 tl))
  (next)
  (if (ne (ld64 tk) 4) (exit 1))
  (if (eq (free na nl) 0) (exit 1))
  (additem)
  (gadd na nl 3 (ld64 nr))
  (st64 (add (ld64 nr) 1) nr)
  (dput-item (ld64 ta) (ld64 tl))
  (next)
  (need-rp)
  (next))

; (table NAME TYPE LITERAL*)
(word ttable () 0
  (local na nl w p)
  (need-atom)
  (set na (ld64 ta))
  (set nl (ld64 tl))
  (next)
  (need-atom)
  (set w (width (ld64 ta) (ld64 tl)))
  (next)
  (if (eq (free na nl) 0) (exit 1))
  (additem)
  (gadd na nl 3 (ld64 nr))
  (st64 (add (ld64 nr) 1) nr)
  (set p (dreserve 4))
  (while (eq (ld64 tk) 3)
    (titem w)
    (next))
  (need-rp)
  (st32 (sub (sub (ld64 dlen) p) 4) (add dstore p))
  (next))

; (forward NAME (PARAM*) OUTS)
(word tforward () 0
  (local na nl n o wi)
  (need-atom)
  (set na (ld64 ta))
  (set nl (ld64 tl))
  (next)
  (set n (parse-params))
  (set o (parse-results))
  (need-rp)
  (if (eq (free na nl) 0) (exit 1))
  (set wi (addword na nl (add n 1) o))
  (sign-word wi n o)
  (next))

; (word NAME (PARAM*) OUTS (local NAME*)? FORM*)
(word tword () 0
  (local na nl np o g wi i flow-memory)
  (need-atom)
  (set na (ld64 ta))
  (set nl (ld64 tl))
  (next)
  (set np (parse-params))
  (set o (parse-results))
  ; a forwarded word keeps its index and signature; a new one is registered
  ; before its body, so it may call itself
  (set g (gfind na nl))
  (if (eq g -1)
    (do (if (litshaped na nl) (exit 1))
        (if (reserved na nl) (exit 1))
        (set wi (addword na nl (add np 1) o))
        (sign-word wi np o))
    (do (if (ne (at64 g-k g) 1) (exit 1))
        (set wi (at64 g-v g))
        (if (at64 w-def wi) (exit 1))
        (if (ne (at64 w-ins wi) (add np 1)) (exit 1))
        (if (ne (at64 w-outs wi) o) (exit 1))
        (require-same-types (at64 w-ty-in wi) header-in np)
        (require-same-types (at64 w-ty-out wi) header-out o)))
  (set flow-memory (mark))
  (st64 0 flow-count)
  (st64 0 ccount)
  (st64 0 cblen)
  (st64 0 acount)
  (st64 0 ablen)
  (st64 o wouts)
  ; the base arrives on top: local 0, then the inputs, last first
  (i-op32 0x87 0)
  (set i np)
  (while (ne i 0) (i-op32 0x87 i) (set i (sub i 1)))
  (dset 0)
  (st64 0 cura)
  (st64 1 live)
  (if (eq (ld64 tk) 1)
    (do (next)
        (if (if (eq (ld64 tk) 3) (streq (ld64 ta) (ld64 tl) kw-local) 0)
          (do (next)
              (while (eq (ld64 tk) 3) (addlocal) (next))
              (need-rp)
              (next)
              (checklocals))
          (do (checklocals) (clist))))
    (checklocals))
  (cseq)
  (if (ld64 live)
    (do (if (bor (ne (ld64 curd) o) (ne (ld64 cura) 0)) (exit 1))
        (op1 0x8c)))
  (check-word-types wi)
  (release flow-memory)
  (storeword wi (add np 1) o (ld64 nloc)))

(word top () 0
  (local kw)
  (while (ne (ld64 tk) 0)
    (if (ne (ld64 tk) 1) (exit 1))
    (next)
    (need-atom)
    (set kw (kwidx (ld64 ta) (ld64 tl)))
    (next)
    (if (eq kw 0) (tword)
    (if (eq kw 1) (tforward)
    (if (eq kw 2) (tdata)
    (if (eq kw 3) (ttext)
    (if (eq kw 4) (ttable)
      (exit 1))))))))

; ---------------------------------------------------------------- output

(word put4 (x) 0 (putb x) (putb (shr x 8)) (putb (shr x 16)) (putb (shr x 24)))

(word putmem (a n) 0
  (local i)
  (set i 0)
  (while (ltu i n) (putb (ld8 (add a i))) (set i (add i 1))))

; every word defined, main is (word main () 0 ...), the output fits: write it
(word finish () 0
  (local i g mi total)
  (set i 0)
  (while (ltu i (ld64 nw))
    (if (eq (at64 w-def i) 0) (exit 1))
    (set i (add i 1)))
  (set g (gfind kw-main))
  (if (eq g -1) (exit 1))
  (if (ne (at64 g-k g) 1) (exit 1))
  (set mi (at64 g-v g))
  (if (ne (at64 w-ins mi) 1) (exit 1))
  (if (ne (at64 w-outs mi) 0) (exit 1))
  (set total (add (add 16 (ld64 dlen)) (add (ld64 wslen) 36)))
  (if (leu 67108864 total) (exit 1))
  (putb 83) (putb 80) (putb 82) (putb 49)
  (put4 (ld64 nw))
  (put4 (add (ld64 nw) 1))
  (put4 (ld64 nr))
  (putmem dstore (ld64 dlen))
  (set i 0)
  (while (ltu i (ld64 nw))
    (putmem (add wstore (at64 w-off i)) (at64 w-len i))
    (set i (add i 1)))
  ; the entry word: allocate the arena, call main
  (put4 0) (put4 0) (put4 0) (put4 4) (put4 0)
  (putb 0x80) (putn (ld64 arena))
  (putb 39)
  (putb 0x8b) (put4 mi)
  (putb 0x8c))

; the whole text; fewer than 2^24 bytes
(word readall () 0
  (local c n)
  (set n 0)
  (set c (getb))
  (while (ne c -1)
    (if (leu 16777215 n) (exit 1))
    (st8 c (add inbuf n))
    (set n (add n 1))
    (set c (getb)))
  (st64 n inlen))

(word main () 0
  (readall)
  (next)
  (top)
  (finish))
