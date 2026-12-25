(* Lexer and recursive-descent parser for the wire grammar of section 7.
   A malformed token stream is outside the conformance corpus: it raises
   [Malformed] and the driver exits with status 2.

   Coefficient literals (I) are read as exact integers (ruling R2).  Names,
   keys, nodes and sites (N) are kept as native ints; one that does not fit
   raises [Unrepresentable], a resource refusal (exit 2, no verdict). *)

open Ast

exception Malformed of string
exception Unrepresentable of string

let fail fmt = Printf.ksprintf (fun s -> raise (Malformed s)) fmt

type tok = ID of string | NAT of string (* decimal digits *) | STR of string | P of string | EOF

let show = function
  | ID s -> s
  | NAT n -> n
  | STR s -> "\"" ^ s ^ "\""
  | P s -> s
  | EOF -> "<eof>"

(* ---------- lexer ---------- *)

let is_alpha c = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c = '_'
let is_digit c = c >= '0' && c <= '9'

let lex (s : string) : tok array * string =
  let n = String.length s in
  let nl = try String.index s '\n' with Not_found -> fail "missing first line" in
  let first = String.sub s 0 nl in
  if first <> "# G0" && first <> "# G1" then fail "first line must be # G0 or # G1";
  let toks = ref [] in
  let i = ref (nl + 1) in
  let push t = toks := t :: !toks in
  while !i < n do
    let c = s.[!i] in
    if c = ' ' || c = '\t' || c = '\r' || c = '\n' then incr i
    else if is_alpha c then begin
      let j = ref !i in
      while !j < n && (is_alpha s.[!j] || is_digit s.[!j]) do incr j done;
      push (ID (String.sub s !i (!j - !i)));
      i := !j
    end else if is_digit c then begin
      let j = ref !i in
      while !j < n && is_digit s.[!j] do incr j done;
      let lit = String.sub s !i (!j - !i) in
      if String.length lit > 1 && lit.[0] = '0' then fail "natural with leading zero: %s" lit;
      push (NAT lit);
      i := !j
    end else if c = '"' then begin
      let j = ref (!i + 1) in
      while !j < n && s.[!j] <> '"' do
        let d = s.[!j] in
        if d = '\\' || Char.code d < 32 || Char.code d > 126 then fail "bad string character";
        incr j
      done;
      if !j >= n then fail "unterminated string";
      push (STR (String.sub s (!i + 1) (!j - !i - 1)));
      i := !j + 1
    end else if c = '-' && !i + 1 < n && s.[!i + 1] = '>' then begin
      push (P "->");
      i := !i + 2
    end else if String.contains "<>(),:={};+-[]?.@" c then begin
      push (P (String.make 1 c));
      incr i
    end else fail "unexpected character %C" c
  done;
  (Array.of_list (List.rev (EOF :: !toks)), first)

(* ---------- parser ---------- *)

let reserved = [
  "run"; "fn"; "bound"; "impl"; "for"; "num"; "D"; "Knowledge"; "Self"; "K";
  "contract"; "NoK"; "Exact"; "PreservesNoK"; "tracked";
  "knight"; "gauss"; "let"; "in"; "scale"; "mul"; "fst"; "snd"; "require";
  "requireExact"; "opaque"; "drop"; "trunc"; "independentAdd"; "runtimeMix";
  "quantity"; "io"; "author";
]

type st = { toks : tok array; mutable pos : int }

let peek st = st.toks.(st.pos)
let peek2 st = if st.pos + 1 < Array.length st.toks then st.toks.(st.pos + 1) else EOF
let advance st = st.pos <- st.pos + 1

let expect st t =
  if peek st = t then advance st else fail "expected %s, got %s" (show t) (show (peek st))

let p st s = expect st (P s)
let kw st s = expect st (ID s)

let name st =
  match peek st with
  | ID s when not (List.mem s reserved) -> advance st; s
  | t -> fail "expected a name, got %s" (show t)

(* N as a native int; refuse to represent rather than wrap. *)
let native_of_digits lit =
  match int_of_string_opt lit with
  | Some v -> v
  | None -> raise (Unrepresentable lit)

let nat st =
  match peek st with
  | NAT v -> advance st; native_of_digits v
  | t -> fail "expected a natural, got %s" (show t)

(* I as an exact integer (R2). *)
let int_lit st =
  let negative = (peek st = P "-") in
  if negative then advance st;
  match peek st with
  | NAT v -> advance st; Zint.of_digits ~negative v
  | t -> fail "expected an integer, got %s" (show t)

let str st =
  match peek st with
  | STR s -> advance st; s
  | t -> fail "expected a string, got %s" (show t)

let norm_set l = List.sort_uniq compare l

(* A compact source token: tag letter immediately followed by a natural. *)
let src st =
  match peek st with
  | ID s when String.length s >= 2 && String.contains "qiar" s.[0] ->
    let digits = String.sub s 1 (String.length s - 1) in
    if not (String.for_all is_digit digits)
    || (String.length digits > 1 && digits.[0] = '0') then fail "bad source %s" s;
    let n = native_of_digits digits in
    advance st;
    (match s.[0] with
     | 'q' -> Q n
     | 'i' -> p st "."; let d = nat st in p st "."; let r = nat st in I (n, d, r)
     | 'a' -> p st "."; let l = nat st in A (n, l)
     | _ ->
       p st "[";
       let path =
         if peek st = P "]" then []
         else begin
           let first = nat st in
           let rest = ref [first] in
           while peek st = P "," do advance st; rest := nat st :: !rest done;
           List.rev !rest
         end in
       p st "]";
       R (n, path, false))
  | t -> fail "expected a source, got %s" (show t)

let set st =
  match peek st with
  | P "?" -> advance st; Unknown
  | P "{" ->
    advance st;
    if peek st = P "}" then (advance st; Known [])
    else begin
      let l = ref [src st] in
      while peek st = P "," do advance st; l := src st :: !l done;
      p st "}";
      Known (norm_set !l)
    end
  | t -> fail "expected a set, got %s" (show t)

let form st =
  match peek st with
  | P "?" -> advance st; FNone
  | P "[" ->
    advance st;
    if peek st = P "]" then (advance st; FSome [])
    else begin
      let entry () = let s = src st in p st ":"; let c = int_lit st in (s, c) in
      let l = ref [entry ()] in
      while peek st = P "," do advance st; l := entry () :: !l done;
      p st "]";
      FSome (List.rev !l)
    end
  | t -> fail "expected a form, got %s" (show t)

let tracked_type st =
  kw st "K"; p st "[";
  let a = set st in p st ";";
  let k = set st in p st ";";
  let f = form st in p st "]";
  K (a, k, f)

let rec ty st =
  match peek st with
  | ID "num" -> advance st; Num
  | ID "Self" -> advance st; Self
  | ID "D" -> advance st; p st "("; let r = str st in p st ")"; D r
  | ID "K" -> tracked_type st
  | P "(" ->
    advance st;
    let a = ty st in p st ",";
    let b = ty st in p st ")";
    Pair (a, b)
  | _ -> TV (name st)

let rec head st =
  match peek st with
  | ID "num" -> advance st; HNum
  | ID "D" -> advance st; p st "("; let r = str st in p st ")"; HD r
  | ID "Knowledge" -> advance st; HKnow
  | ID "K" -> ignore (tracked_type st); HClosedK
  | P "(" ->
    advance st;
    let a = head st in p st ",";
    let b = head st in p st ")";
    HPair (a, b)
  | t -> fail "expected a head, got %s" (show t)

let ident st =
  match peek st with
  | ID "quantity" -> advance st; Quantity
  | ID "io" -> advance st; p st "("; let d = nat st in p st ","; let r = nat st in p st ")"; Io (d, r)
  | ID "author" -> advance st; p st "("; let l = nat st in p st ")"; Author l
  | t -> fail "expected an identity, got %s" (show t)

let rec expr st =
  match peek st with
  | NAT _ | P "-" -> Lit (int_lit st)
  | P "(" ->
    advance st;
    let a = expr st in
    let op = match peek st with
      | P ("+" | "-" | "," as o) -> advance st; o
      | t -> fail "expected + - or , got %s" (show t) in
    let b = expr st in
    p st ")";
    (match op with "+" -> Add (a, b) | "-" -> Sub (a, b) | _ -> PairE (a, b))
  | ID "knight" ->
    advance st; p st "(";
    let s = nat st in p st ",";
    let lo = int_lit st in p st ",";
    let hi = int_lit st in p st ",";
    let id = ident st in p st ")";
    Knight (s, lo, hi, id)
  | ID "gauss" ->
    advance st; p st "(";
    let s = nat st in p st ",";
    let sd = int_lit st in p st ")";
    Gauss (s, sd)
  | ID "let" ->
    advance st;
    let x = name st in p st "=";
    let e1 = expr st in kw st "in";
    let e2 = expr st in
    Let (x, e1, e2)
  | ID "scale" ->
    advance st; p st "(";
    let c = int_lit st in p st ",";
    let e = expr st in p st ")";
    Scale (c, e)
  | ID "mul" ->
    advance st; p st "(";
    let n = nat st in p st ",";
    let a = expr st in p st ",";
    let b = expr st in p st ")";
    Mul (n, a, b)
  | ID ("fst" | "snd" | "require" | "requireExact" | "opaque" as k) ->
    advance st; p st "(";
    let e = expr st in p st ")";
    (match k with
     | "fst" -> Fst e | "snd" -> Snd e | "require" -> Require e
     | "requireExact" -> RequireExact e | _ -> Opaque e)
  | ID "drop" ->
    advance st; p st "(";
    let e = expr st in
    let r = if peek st = P "," then (advance st; Some (str st)) else None in
    p st ")";
    Drop (e, r)
  | ID "trunc" ->
    advance st; p st "(";
    let e = expr st in
    (* the method slot admits any identifier spelling, reserved or not *)
    let m = if peek st = P "," then begin
        advance st;
        match peek st with ID s -> advance st; Some s | t -> fail "expected a method name, got %s" (show t)
      end else None in
    p st ")";
    Trunc (e, m)
  | ID ("independentAdd" | "runtimeMix" as k) ->
    advance st; p st "(";
    let a = expr st in p st ",";
    let b = expr st in p st ")";
    if k = "independentAdd" then IndAdd (a, b) else RtMix (a, b)
  | ID _ ->
    let x = name st in
    (match peek st with
     | P "@" ->
       advance st;
       let site = nat st in
       p st "[";
       let ts = ref [ty st] in
       while peek st = P "," do advance st; ts := ty st :: !ts done;
       p st "]"; p st "(";
       let e = expr st in p st ")";
       Call (x, site, List.rev !ts, e)
     | P "." ->
       advance st;
       let m = name st in
       p st "[";
       let d = if peek st = ID "Knowledge" then (advance st; DKnow) else DTy (ty st) in
       p st "]"; p st "(";
       let e = expr st in p st ")";
       Meth (x, m, d, e)
     | _ -> Var x)
  | t -> fail "expected an expression, got %s" (show t)

let param st =
  let x = name st in
  if peek st = P ":" then begin
    advance st;
    let bs = ref [name st] in
    while peek st = P "+" do advance st; bs := name st :: !bs done;
    (x, List.rev !bs)
  end else (x, [])

let meth st =
  let m = name st in
  p st ":";
  let inp = ty st in
  p st "->";
  let res = if peek st = ID "tracked" then (advance st; None) else Some (ty st) in
  let contract =
    if peek st = P ";" && peek2 st = ID "contract" then begin
      advance st; advance st;
      match peek st with
      | ID "NoK" -> advance st; Some NoK
      | ID "Exact" -> advance st; Some Exact
      | ID "PreservesNoK" -> advance st; Some PreservesNoK
      | t -> fail "expected a contract, got %s" (show t)
    end else None in
  { mname = m; inp; res; contract }

let item st =
  match peek st with
  | ID "fn" ->
    advance st;
    let f = name st in
    p st "<";
    let ps = ref [param st] in
    while peek st = P "," do advance st; ps := param st :: !ps done;
    p st ">"; p st "(";
    let x = name st in p st ":";
    let t = ty st in p st ")"; p st "=";
    let e = expr st in
    Fn (f, List.rev !ps, x, t, e)
  | ID "bound" ->
    advance st;
    let b = name st in
    p st "{";
    if b = "Precise" && peek st = P "}" then (advance st; Bound (b, []))
    else begin
      let ms = ref [meth st] in
      while peek st = P ";" do advance st; ms := meth st :: !ms done;
      p st "}";
      Bound (b, List.rev !ms)
    end
  | ID "impl" ->
    advance st;
    let b = name st in
    kw st "for";
    let h = head st in
    p st "{";
    (* empty braces are recognized so that `impl Precise for h {}` can be
       reported as a declaration error (section 7, "The scalar bound Precise") *)
    if peek st = P "}" then (advance st; Impl (b, h, []))
    else begin
      let def () = let m = name st in p st "="; let e = expr st in (m, e) in
      let ds = ref [def ()] in
      while peek st = P ";" do advance st; ds := def () :: !ds done;
      p st "}";
      Impl (b, h, List.rev !ds)
    end
  | t -> fail "expected an item or run, got %s" (show t)

let parse (s : string) : file =
  let toks, _ = lex s in
  let st = { toks; pos = 0 } in
  let items = ref [] in
  while peek st <> ID "run" do items := item st :: !items done;
  advance st;
  let run = expr st in
  if peek st <> EOF then fail "trailing tokens after run expression";
  { items = List.rev !items; run }
