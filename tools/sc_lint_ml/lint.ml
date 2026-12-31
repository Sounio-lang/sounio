(* Core Lint for generic SC, written from docs/compiler/SC_GRAMMAR_AND_TYPING.md
   sections 2-4 and 7 only.  Each rule cites the row it implements. *)

open Ast

exception Refused of string

(* Line of lint.ml whose rule refused, for SC_LINT_TRACE audits only. *)
let refused_at = ref 0

let refuse line c = refused_at := line; raise (Refused c)
let e315 line = refuse line "E315"

(* ---------- sets, forms, liveness (section 4) ---------- *)

let mk_known l = Known (List.sort_uniq compare l)
let empty = Known []

(* Join is extensional union with U absorbing. *)
let join a b =
  match a, b with
  | Unknown, _ | _, Unknown -> Unknown
  | Known x, Known y -> mk_known (x @ y)

(* Concatenation and coefficient scaling lift strictly over none. *)
let fconcat f g =
  match f, g with
  | FSome x, FSome y -> FSome (x @ y)
  | _ -> FNone

let fscale c = function
  | FNone -> FNone
  | FSome l -> FSome (List.map (fun (s, k) -> (s, Zint.mul c k)) l)

let ktop = K (Unknown, Unknown, FNone)

(* Only quantities and io occurrences cancel by identity. *)
let releasing = function Q _ | I _ -> true | A _ | R _ -> false

(* Sum coefficients by source for releasing identities, keep each
   non-releasing coefficient separately; any nonzero result is live. *)
let live l =
  List.exists
    (fun (s, c) ->
       if releasing s then
         not (Zint.is_zero
                (List.fold_left (fun acc (s', c') -> if s' = s then Zint.add acc c' else acc) Zint.zero l))
       else not (Zint.is_zero c))
    l

let nonempty = function Known (_ :: _) -> true | _ -> false

(* ---------- types ---------- *)

let rec closed = function
  | Num | D _ | K _ -> true
  | TV _ | Seal _ | Self -> false
  | Pair (a, b) -> closed a && closed b

let rec subst_self t s =
  match t with
  | Self -> s
  | Pair (a, b) -> Pair (subst_self a s, subst_self b s)
  | t -> t

(* seal: every Knowledge leaf becomes (U,U,none), num and D kept, pairs
   recursed, a rigid variable kept symbolic; seal(seal t) = seal t. *)
let rec seal = function
  | Num -> Num
  | D r -> D r
  | K _ -> ktop
  | Pair (a, b) -> Pair (seal a, seal b)
  | TV a | Seal a -> Seal a
  | Self -> Self

(* Simultaneous capture-free substitution of type parameters; commutes with seal. *)
let rec subst m t =
  match t with
  | TV a -> (try List.assoc a m with Not_found -> t)
  | Seal a -> (try seal (List.assoc a m) with Not_found -> t)
  | Pair (a, b) -> Pair (subst m a, subst m b)
  | t -> t

(* Path replacement: the body's abstract tail becomes the call path.
   Only symbolic tails are rewritten, so types imported with the argument
   (which carry the caller's own tail only after type substitution, done
   afterwards) are never touched. *)
let rp_src (ns, nsym) = function
  | R (n, s, true) -> R (n, s @ ns, nsym)
  | x -> x

let rp_set p = function Unknown -> Unknown | Known l -> mk_known (List.map (rp_src p) l)
let rp_form p = function FNone -> FNone | FSome l -> FSome (List.map (fun (s, c) -> (rp_src p s, c)) l)

let rec rp_ty p = function
  | K (a, k, f) -> K (rp_set p a, rp_set p k, rp_form p f)
  | Pair (a, b) -> Pair (rp_ty p a, rp_ty p b)
  | t -> t

(* The Widen order t ⊑ r. *)
let set_leq a b =
  match a, b with
  | _, Unknown -> true
  | Unknown, Known _ -> false
  | Known x, Known y -> List.for_all (fun s -> List.mem s y) x

let form_leq f g =
  match f, g with
  | _, FNone -> true
  | FSome x, FSome y -> x = y
  | FNone, FSome _ -> false

let rec leq t r =
  match t, r with
  | K (a, k, f), K (a', k', f') -> set_leq a a' && set_leq k k' && form_leq f f'
  | Pair (a, b), Pair (c, d) -> leq a c && leq b d
  | Num, Num -> true
  | D x, D y -> x = y
  | _ -> false

(* ---------- heads ---------- *)

let rec match_head h t =
  match h, t with
  | HNum, Num -> true
  | HD r, D r' -> r = r'
  | HKnow, K _ -> true
  | HPair (a, b), Pair (x, y) -> match_head a x && match_head b y
  | _ -> false

let rec head_valid = function
  | HNum | HKnow -> true
  | HD r -> r <> ""
  | HClosedK -> false
  | HPair (a, b) -> head_valid a && head_valid b

let rec head_has_know = function
  | HKnow -> true
  | HPair (a, b) -> head_has_know a || head_has_know b
  | _ -> false

(* Replace only the Knowledge leaves of the head by [k]. *)
let rec rep h k =
  match h with
  | HNum -> Num
  | HD r -> D r
  | HKnow -> k
  | HPair (a, b) -> Pair (rep a k, rep b k)
  | HClosedK -> e315 __LINE__

(* ---------- environment ---------- *)

type fninfo = { tparams : (string * string list) list; pty : ty; rty : ty }

let fns : (string * fninfo) list ref = ref []
let bounds : (string * meth list) list ref = ref []
let impls : (string * head) list ref = ref []

type ctx = {
  tps : (string * string list) list;  (* rigid type parameters with their binders *)
  gam : (string * ty) list;
  path : int list * bool;             (* current call path, innermost first; symbolic tail flag *)
}

let binders ctx a = try List.assoc a ctx.tps with Not_found -> e315 __LINE__
let has_precise ctx a = List.mem "Precise" (binders ctx a)

let rec check_ty ctx ~self_ok t =
  match t with
  | Num -> ()
  | TV a -> ignore (binders ctx a)
  | Seal _ -> e315 __LINE__
  | Self -> if not self_ok then e315 __LINE__
  | Pair (a, b) -> check_ty ctx ~self_ok a; check_ty ctx ~self_ok b
  | D r -> if r = "" then e315 __LINE__
  | K (_, k, f) ->
    (* annotation sources in a known raw form must belong to K *)
    (match k, f with
     | Known ks, FSome l -> if not (List.for_all (fun (s, _) -> List.mem s ks) l) then e315 __LINE__
     | _ -> ())

(* Precise at a closed explicit type argument. *)
let precise_closed = function
  | Num | D _ -> true
  | K (_, k, _) -> k = empty
  | _ -> false

(* Evidence: a rigid variable by its binder; a closed type by the scalar
   test for Precise, otherwise an earlier nominal (B,h) by head; an open
   composite supplies none. *)
let evidence ctx b t =
  match t with
  | TV a -> List.mem b (binders ctx a)
  | _ when closed t ->
    if b = "Precise" then precise_closed t
    else List.exists (fun (b', h) -> b' = b && match_head h t) !impls
  | _ -> false

(* PreservesNoK condition on a visible input type. *)
let rec cond ctx = function
  | Num | D _ -> true
  | K (_, k, _) -> k = empty
  | TV a -> has_precise ctx a
  | Seal _ | Self -> false
  | Pair (a, b) -> cond ctx a && cond ctx b

let nok_view = K (Unknown, empty, FSome [])

let view ctx c op =
  match c with
  | None -> ktop
  | Some NoK -> nok_view
  | Some Exact -> K (empty, empty, FSome [])
  | Some PreservesNoK -> if cond ctx op then nok_view else ktop

(* B.m[Knowledge]: each Self occurrence independently against any visibly
   tracked type, fixed components by equality, descending through pairs. *)
let rec match_know_input inp t =
  match inp, t with
  | Self, K _ -> true
  | Self, _ -> false
  | Pair (a, b), Pair (x, y) -> match_know_input a x && match_know_input b y
  | Pair _, _ -> false
  | _ -> inp = t

(* ---------- expressions ---------- *)

let src_of s = function
  | Quantity -> Q s
  | Io (d, r) -> I (s, d, r)
  | Author l -> A (s, l)

let neg = function
  | Num -> Num
  | K (a, k, f) -> K (a, k, fscale (Zint.of_int (-1)) f)
  | _ -> e315 __LINE__

let add ta tb =
  match ta, tb with
  | Num, Num -> Num
  | Num, (K _ as t) | (K _ as t), Num -> t
  | K (a1, k1, f1), K (a2, k2, f2) -> K (join a1 a2, join k1 k2, fconcat f1 f2)
  | _ -> e315 __LINE__

let rec typeof ctx e =
  match e with
  | Lit _ -> Num
  | Knight (s, lo, hi, id) ->
    (* R1 (2026-12-20): inverted bounds are refused with E314 *)
    if Zint.compare_z lo hi > 0 then refuse __LINE__ "E314";
    let h = src_of s id in
    K (empty, Known [h], FSome [(h, Zint.of_int 1)])
  | Gauss (s, _) -> K (Known [Q s], empty, FSome [])
  | Var x -> (try List.assoc x ctx.gam with Not_found -> e315 __LINE__)
  | Let (x, e1, e2) ->
    let t1 = typeof ctx e1 in
    typeof { ctx with gam = (x, t1) :: ctx.gam } e2
  | Add (a, b) ->
    let ta = typeof ctx a in
    let tb = typeof ctx b in
    add ta tb
  | Sub (a, b) ->
    let ta = typeof ctx a in
    let tb = typeof ctx b in
    (match ta with Num | K _ -> () | _ -> e315 __LINE__);
    add ta (neg tb)
  | Scale (c, a) ->
    (match typeof ctx a with
     | Num -> Num
     | K (s1, s2, f) -> K (s1, s2, fscale c f)
     | _ -> e315 __LINE__)
  | Mul (n, a, b) ->
    let ta = typeof ctx a in
    let tb = typeof ctx b in
    (match ta, tb with
     | Num, Num -> Num
     | Num, K (s1, s2, f) | K (s1, s2, f), Num ->
       K (s1, s2, if f = FSome [] then FSome [] else FNone)
     | K (a1, k1, f1), K (a2, k2, f2) ->
       if a1 = empty && k1 = empty && a2 = empty && k2 = empty then K (empty, empty, FSome [])
       else begin
         let fr = Known [R (n, fst ctx.path, snd ctx.path)] in
         let a = join (join a1 a2) fr in
         let k = if k1 = empty && k2 = empty then empty else join (join k1 k2) fr in
         K (a, k, if f1 = FSome [] && f2 = FSome [] then FSome [] else FNone)
       end
     | _ -> e315 __LINE__)
  | PairE (a, b) ->
    let ta = typeof ctx a in
    let tb = typeof ctx b in
    Pair (ta, tb)
  | Fst a -> (match typeof ctx a with Pair (x, _) -> x | _ -> e315 __LINE__)
  | Snd a -> (match typeof ctx a with Pair (_, y) -> y | _ -> e315 __LINE__)
  | Opaque a -> ignore (typeof ctx a); ktop
  | Require a ->
    (match typeof ctx a with
     | Num | D _ -> Num
     | K (_, k, f) ->
       let ok = k = empty || (match f with FSome l -> not (live l) | FNone -> false) in
       if ok then Num else refuse __LINE__ "E314"
     | TV x -> if has_precise ctx x then Num else refuse __LINE__ "E314"
     | Seal _ -> refuse __LINE__ "E314"
     | Pair _ | Self -> e315 __LINE__)
  | RequireExact a ->
    (match typeof ctx a with
     | Num -> Num
     | D _ -> refuse __LINE__ "E352"
     | K (s1, s2, _) -> if s1 = empty && s2 = empty then Num else refuse __LINE__ "E230"
     | TV _ | Seal _ -> refuse __LINE__ "E230"
     | Pair _ | Self -> e315 __LINE__)
  | Call (f, site, targs, arg) ->
    let fi = try List.assoc f !fns with Not_found -> e315 __LINE__ in
    if List.length targs <> List.length fi.tparams then e315 __LINE__;
    List.iter (check_ty ctx ~self_ok:false) targs;
    List.iter2
      (fun (_, bs) t -> List.iter (fun b -> if not (evidence ctx b t) then e315 __LINE__) bs)
      fi.tparams targs;
    let ta = typeof ctx arg in
    let m = List.map2 (fun (pn, _) t -> (pn, t)) fi.tparams targs in
    if ta <> subst m fi.pty then e315 __LINE__;
    (* path replacement first, then type substitution: fresh tails scope
       over results built by the body, never over imported argument types *)
    subst m (rp_ty (site :: fst ctx.path, snd ctx.path) fi.rty)
  | Meth (b, mn, disp, arg) ->
    let ms = try List.assoc b !bounds with Not_found -> e315 __LINE__ in
    let md = try List.find (fun md -> md.mname = mn) ms with Not_found -> e315 __LINE__ in
    let result self_ty op =
      match md.res with
      | Some rt -> seal (subst_self rt self_ty)
      | None -> view ctx md.contract op in
    (match disp with
     | DKnow ->
       if not (List.mem (b, HKnow) !impls) then e315 __LINE__;
       let ta = typeof ctx arg in
       if not (match_know_input md.inp ta) then e315 __LINE__;
       result ktop ta
     | DTy t ->
       check_ty ctx ~self_ok:false t;
       (match t with
        | TV a -> if not (List.mem b (binders ctx a)) then e315 __LINE__
        | _ when closed t ->
          if not (List.exists (fun (b', h) -> b' = b && match_head h t) !impls) then e315 __LINE__
        | _ -> e315 __LINE__);
       let ta = typeof ctx arg in
       if ta <> subst_self md.inp t then e315 __LINE__;
       result t ta)
  | Drop (a, r) ->
    (match typeof ctx a with Num | K _ | D _ -> () | _ -> e315 __LINE__);
    (match r with Some s when s <> "" -> D s | _ -> refuse __LINE__ "E351")
  | Trunc (a, m) ->
    let t = typeof ctx a in
    (match t with Num | K _ | D _ -> () | _ -> e315 __LINE__);
    (match m with
     | Some "declared" -> t
     | Some _ -> refuse __LINE__ "E353"
     | None ->
       (match t with
        | K (s1, s2, _) when nonempty s1 || nonempty s2 -> refuse __LINE__ "E350"
        | _ -> t))
  | IndAdd (a, b) ->
    let ta = typeof ctx a in
    let tb = typeof ctx b in
    (match ta, tb with
     | K (Known x, _, _), K (Known y, _, _) when not (List.exists (fun s -> List.mem s y) x) ->
       add ta tb
     | _ -> refuse __LINE__ "E230")
  | RtMix (a, b) ->
    let ta = typeof ctx a in
    let tb = typeof ctx b in
    (match ta, tb with
     | K _, Num -> refuse __LINE__ "E313"
     | _ -> e315 __LINE__)

(* ---------- global Knight consistency (checked first) ---------- *)

let rec knights acc = function
  | Knight (s, lo, hi, _) -> (s, lo, hi) :: acc
  | Lit _ | Gauss _ | Var _ -> acc
  | Let (_, a, b) | Add (a, b) | Sub (a, b) | PairE (a, b) | Mul (_, a, b)
  | IndAdd (a, b) | RtMix (a, b) -> knights (knights acc a) b
  | Scale (_, a) | Fst a | Snd a | Require a | RequireExact a | Opaque a
  | Call (_, _, _, a) | Meth (_, _, _, a) | Drop (a, _) | Trunc (a, _) -> knights acc a

let check_knights (f : file) =
  let all =
    List.fold_left
      (fun acc it ->
         match it with
         | Fn (_, _, _, _, e) -> knights acc e
         | Bound _ -> acc
         | Impl (_, _, ds) -> List.fold_left (fun acc (_, e) -> knights acc e) acc ds)
      [] f.items in
  let all = knights all f.run in
  List.iter
    (fun (s, lo, hi) ->
       List.iter (fun (s', lo', hi') -> if s = s' && (lo, hi) <> (lo', hi') then refuse __LINE__ "E314") all)
    all

(* ---------- items ---------- *)

let distinct l = List.length (List.sort_uniq compare l) = List.length l

let check_fn name tps x pty body =
  if List.mem_assoc name !fns then e315 __LINE__;
  if not (distinct (List.map fst tps)) then e315 __LINE__;
  List.iter
    (fun (_, bs) ->
       List.iter (fun b -> if b <> "Precise" && not (List.mem_assoc b !bounds) then e315 __LINE__) bs)
    tps;
  let ctx = { tps; gam = [(x, pty)]; path = ([], true) } in
  check_ty ctx ~self_ok:false pty;
  let rty = typeof ctx body in
  fns := !fns @ [(name, { tparams = tps; pty; rty })]

let check_bound name ms =
  if name = "Precise" || List.mem_assoc name !bounds then e315 __LINE__;
  if not (distinct (List.map (fun m -> m.mname) ms)) then e315 __LINE__;
  let ctx0 = { tps = []; gam = []; path = ([], true) } in
  List.iter
    (fun md ->
       check_ty ctx0 ~self_ok:true md.inp;
       (match md.res with
        | Some t -> check_ty ctx0 ~self_ok:true t;
          (* contracts are allowed only on `tracked` *)
          if md.contract <> None then e315 __LINE__
        | None -> ()))
    ms;
  bounds := !bounds @ [(name, ms)]

let ctx_x xty = { tps = []; gam = [("x", xty)]; path = ([], true) }

(* Unconditional tracked contracts. *)
let contract_holds c t =
  match c, t with
  | Some NoK, K (_, k, _) -> k = empty
  | Some Exact, K (a, k, _) -> a = empty && k = empty
  | _, K _ -> true
  | _ -> false

(* Ordinary result check for a head containing Knowledge: at Self
   positions substitute the head, require ⊑ T(U,U,none) at its Knowledge
   leaves and exact equality elsewhere. *)
let rec ord_ok h rt t =
  match rt, t with
  | Self, _ -> self_ok h t
  | Pair (a, b), Pair (x, y) -> ord_ok h a x && ord_ok h b y
  | Pair _, _ -> false
  | _ -> rt = t

and self_ok h t =
  match h, t with
  | HKnow, K _ -> leq t ktop
  | HKnow, _ -> false
  | HPair (a, b), Pair (x, y) -> self_ok a x && self_ok b y
  | HPair _, _ -> false
  | HNum, _ -> t = Num
  | HD r, _ -> t = D r
  | HClosedK, _ -> false

let check_method h md body =
  if head_has_know h then begin
    let r = subst_self md.inp (rep h ktop) in
    let t1 = typeof (ctx_x r) body in
    match md.res with
    | Some rt -> if not (ord_ok h rt t1) then e315 __LINE__
    | None ->
      if not (contract_holds md.contract t1) then e315 __LINE__;
      if md.contract = Some PreservesNoK then begin
        let r' = subst_self md.inp (rep h (K (Unknown, empty, FNone))) in
        let t2 = try typeof (ctx_x r') body with Refused _ -> e315 __LINE__ in
        match t2 with
        | K (_, k, _) -> if cond (ctx_x r') r' && k <> empty then e315 __LINE__
        | _ -> e315 __LINE__
      end
  end else begin
    let ht = rep h Num (* no Knowledge leaf: the head read as a type *) in
    let xin = subst_self md.inp ht in
    let t1 = typeof (ctx_x xin) body in
    match md.res with
    | Some rt -> if t1 <> subst_self rt ht then e315 __LINE__
    | None ->
      if not (contract_holds md.contract t1) then e315 __LINE__;
      if md.contract = Some PreservesNoK then
        match t1 with
        | K (_, k, _) -> if cond (ctx_x xin) xin && k <> empty then e315 __LINE__
        | _ -> e315 __LINE__
  end

let check_impl b h defs =
  if b = "Precise" then e315 __LINE__;
  let ms = try List.assoc b !bounds with Not_found -> e315 __LINE__ in
  if not (head_valid h) then e315 __LINE__;
  if List.mem (b, h) !impls then e315 __LINE__;
  let names = List.map fst defs in
  if not (distinct names)
  || List.sort compare names <> List.sort compare (List.map (fun m -> m.mname) ms) then e315 __LINE__;
  List.iter
    (fun (mn, body) -> check_method h (List.find (fun m -> m.mname = mn) ms) body)
    defs;
  impls := !impls @ [(b, h)]

let check_file (f : file) : ty =
  fns := []; bounds := []; impls := [];
  check_knights f;
  List.iter
    (function
      | Fn (n, tps, x, t, e) -> check_fn n tps x t e
      | Bound (n, ms) -> check_bound n ms
      | Impl (b, h, ds) -> check_impl b h ds)
    f.items;
  typeof { tps = []; gam = []; path = ([], false) } f.run

(* ---------- canonical printing (section 7) ---------- *)

let pr_src = function
  | Q n -> Printf.sprintf "q%d" n
  | I (n, d, r) -> Printf.sprintf "i%d.%d.%d" n d r
  | A (n, l) -> Printf.sprintf "a%d.%d" n l
  | R (n, p, _) -> Printf.sprintf "r%d[%s]" n (String.concat "," (List.map string_of_int p))

let pr_set = function
  | Unknown -> "?"
  | Known l -> "{" ^ String.concat "," (List.map pr_src l) ^ "}"

let pr_form = function
  | FNone -> "?"
  | FSome l -> "[" ^ String.concat "," (List.map (fun (s, c) -> pr_src s ^ ":" ^ Zint.to_string c) l) ^ "]"

let rec pr_ty = function
  | Num -> "num"
  | TV a -> a
  | Seal a -> "seal(" ^ a ^ ")"
  | Self -> "Self"
  | Pair (a, b) -> "(" ^ pr_ty a ^ "," ^ pr_ty b ^ ")"
  | D r -> "D(\"" ^ r ^ "\")"
  | K (a, k, f) -> "K[" ^ pr_set a ^ ";" ^ pr_set k ^ ";" ^ pr_form f ^ "]"
