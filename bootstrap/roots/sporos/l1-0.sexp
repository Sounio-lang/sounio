; L1-0, the seed assembler of bootstrap root A, written in its own language.
;
; Specification: formal/Sporos/Asm.lean (`asm : Bytes -> Option Prog`). On a
; text t from standard input it writes Prog.enc p when asm t = some p, and
; otherwise exits 1 having written nothing. Its bytes are Prog.enc (asm this
; file), computed by the specification; run on this file, it writes them again.
;
; Design: one pass over the token stream by recursive descent, with no tree.
; Every buffer is a fixed data item, sized by the capacities of the
; specification. Jumps are patched inside the buffer of the word being
; compiled; finished words go to a store and are written in index order at the
; end, after every check has passed, so a refused text writes nothing.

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

; start an instruction; a word has fewer than 2^20
(word op1 (b) 0
  (if (leu 1048575 (ld64 ccount)) (exit 1))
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
            (do (i-op32 0x86 0) (i-lit (at64 g-v g)) (op1 7) (dset (add (ld64 curd) 1)))
            (if (eq (at64 g-k g) 3)
              (do (i-op32 0x81 (at64 g-v g)) (dset (add (ld64 curd) 2)))
              (exit 1))))))))

(word cif () 0
  (local d1 a1 p1 p2 dt at lt)
  (if (eq (ld64 tk) 2) (exit 1))
  (cform)
  (need 1)
  (set d1 (sub (ld64 curd) 1))
  (set a1 (ld64 cura))
  (dset d1)
  (set p1 (i-jfwd 0x89))
  (if (eq (ld64 tk) 2) (exit 1))
  (cform)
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
  (next))

(word cwhile () 0
  (local pos d0 a0 d1 a1 p1)
  (if (eq (ld64 tk) 2) (exit 1))
  (set pos (ld64 ccount))
  (set d0 (ld64 curd))
  (set a0 (ld64 cura))
  (ann pos d0 a0)
  (cform)
  (need 1)
  (set d1 (sub (ld64 curd) 1))
  (set a1 (ld64 cura))
  (dset d1)
  (set p1 (i-jfwd 0x89))
  (cseq)
  (if (ld64 live)
    (do (if (bor (ne (ld64 curd) d0) (ne (ld64 cura) a0)) (exit 1))
        (i-op32 0x88 pos)))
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

; (data NAME TYPE COUNT)
(word tdata () 0
  (local na nl w c)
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
  (need-rp)
  (if (eq (free na nl) 0) (exit 1))
  (if (leu 0x10000000000 (add (ld64 arena) (mul w c))) (exit 1))
  (additem)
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
  (local na nl n o)
  (need-atom)
  (set na (ld64 ta))
  (set nl (ld64 tl))
  (next)
  (if (ne (ld64 tk) 1) (exit 1))
  (next)
  (set n 0)
  (while (eq (ld64 tk) 3) (set n (add n 1)) (next))
  (need-rp)
  (next)
  (need-atom)
  (set o (smalllit (ld64 ta) (ld64 tl) 65536))
  (next)
  (need-rp)
  (if (eq (free na nl) 0) (exit 1))
  (drop (addword na nl (add n 1) o))
  (next))

; (word NAME (PARAM*) OUTS (local NAME*)? FORM*)
(word tword () 0
  (local na nl np o g wi i)
  (need-atom)
  (set na (ld64 ta))
  (set nl (ld64 tl))
  (next)
  (if (ne (ld64 tk) 1) (exit 1))
  (next)
  (st64 1 nloc)
  (while (eq (ld64 tk) 3) (addlocal) (next))
  (need-rp)
  (next)
  (set np (sub (ld64 nloc) 1))
  (need-atom)
  (set o (smalllit (ld64 ta) (ld64 tl) 65536))
  (next)
  ; a forwarded word keeps its index and signature; a new one is registered
  ; before its body, so it may call itself
  (set g (gfind na nl))
  (if (eq g -1)
    (do (if (litshaped na nl) (exit 1))
        (if (reserved na nl) (exit 1))
        (set wi (addword na nl (add np 1) o)))
    (do (if (ne (at64 g-k g) 1) (exit 1))
        (set wi (at64 g-v g))
        (if (at64 w-def wi) (exit 1))
        (if (ne (at64 w-ins wi) (add np 1)) (exit 1))
        (if (ne (at64 w-outs wi) o) (exit 1))))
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
