(* OCaml twin of self-hosted/check/sc_core_lint.sio (L2/E13).
   Same obligation codes, same 3-state form abstraction, same rules:
   reads explicit tapp arguments, never infers. Source sets are int
   lists + unknown flag (lint: masks); verdicts must coincide. *)

type sset = Known of int list | Unknown
type form = FNone | FQuiet | FLive
type ty = Num | Kn of sset * sset * form | Pair of ty * ty | TVar of int

type expr =
  | Lit | Knight of int * int * int | Gauss of int | Var of int
  | Let of int * expr * expr | Add of expr * expr | Sub of expr * expr
  | Scale of expr | Mulk of int * expr * expr | PairE of expr * expr
  | Fst of expr | Snd of expr | Tapp of tapp * expr | Call of int * expr
  | Opaque of expr | Require of expr | RequireExact of expr
  | BoundOp of int * int * expr (* alpha, trait, operand *)
and tapp = { t_item : int; t_args : (ty * int) list } (* ty, concrete id *)

type item = {
  alphas : int list; bounds : (int * int) list; (* index -> (trait, contract) *)
  param_var : int; param_ty : ty; ret_ty : ty; body : expr;
}
type impl = { i_trait : int; i_type : int; k_injects : bool }

let obl_scope = 1 and obl_tapp_missing = 2 and obl_tapp_arity = 3
and obl_bound = 4 and obl_contract = 5 and obl_require = 6
and obl_require_exact = 7 and obl_knight_bounds = 8
and obl_knight_consistent = 9 and obl_proj = 10 and obl_var = 11
and obl_type = 12
let p_preserves_no_k = 1

exception Refuse of int * int * int (* code, a, b *)

let join a b = match a, b with Known x, Known y -> Known (x @ y) | _ -> Unknown
let empty = function Known [] -> true | _ -> false

type ctx = {
  items : item array; impls : impl list;
  mutable env : (int * ty) list; mutable cur : int; mutable depth : int;
  mutable refs : (int * int * int) list;
}
let refuse ctx c a b = ctx.refs <- (c, a, b) :: ctx.refs; raise (Refuse (c, a, b))

let impl_known ctx tr ty = List.find_opt (fun i -> i.i_trait = tr && i.i_type = ty) ctx.impls

let bound_of ctx alpha =
  if ctx.cur < 0 then None
  else
    let it = ctx.items.(ctx.cur) in
    let rec go i = function
      | [] -> None
      | a :: rest ->
          if a = alpha then (match List.nth_opt it.bounds i with
            | Some (0, _) -> None | Some (_, c) -> Some c | None -> None)
          else go (i + 1) rest
    in go 0 it.alphas

let find_index p l =
  let rec go i = function [] -> None | x :: r -> if p x then Some i else go (i + 1) r in
  go 0 l

let rec subst ctx it args = function
  | TVar a ->
      (match find_index (fun x -> x = a) it.alphas with
       | Some i -> fst (List.nth args i)
       | None -> refuse ctx obl_scope a 0)
  | Pair (l, r) -> Pair (subst ctx it args l, subst ctx it args r)
  | t -> t

let hole_ty = function
  | Num -> Kn (Unknown, Known [], FQuiet)
  | Kn (_, k, f) when empty k && f = FQuiet -> Kn (Unknown, Known [], FQuiet)
  | _ -> Kn (Unknown, Unknown, FNone)

let join_ty ctx node x y =
  match x, y with
  | Num, Num -> Num
  | (Pair _ | TVar _), _ | _, (Pair _ | TVar _) -> refuse ctx obl_type 0 0
  | _ ->
      let get = function Kn (a, k, f) -> (a, k, f) | _ -> (Known [], Known [], FNone) in
      let (a1, k1, f1) = get x and (a2, k2, f2) = get y in
      let a = join a1 a2 and k = join k1 k2 in
      let (a, k) = match node, x, y with
        | Some n, Kn _, Kn _ ->
            let fr = Known [41 + (n mod 20)] in
            let a = if empty a1 && empty a2 && empty k1 && empty k2 then a else join a fr in
            let k = if empty k1 && empty k2 then k else join k fr in (a, k)
        | _ -> (a, k) in
      let form = match x, y with
        | Num, _ -> f2 | _, Num -> f1
        | _ when f1 = FQuiet && f2 = FQuiet -> FQuiet
        | _ when node = None && ((f1 = FLive && f2 = FQuiet) || (f1 = FQuiet && f2 = FLive)) -> FLive
        | _ -> FNone in
      Kn (a, k, form)

let check_tapp_bounds ctx tp =
  let it = ctx.items.(tp.t_item) in
  List.iteri (fun i (tr, contract) ->
    if tr <> 0 then
      let concrete = snd (List.nth tp.t_args i) in
      match impl_known ctx tr concrete with
      | None -> refuse ctx obl_bound tr (List.nth it.alphas i)
      | Some im when contract = p_preserves_no_k && im.k_injects ->
          refuse ctx obl_contract tr concrete
      | Some _ -> ()) it.bounds

let rec typeof ctx = function
  | Lit -> Num
  | Knight (n, lo, hi) ->
      if lo > hi then refuse ctx obl_knight_bounds n 0
      else Kn (Known [], Known [n], FLive)
  | Gauss n -> Kn (Known [n], Known [], FQuiet)
  | Var x -> (match List.assoc_opt x ctx.env with Some t -> t | None -> refuse ctx obl_var x 0)
  | Let (x, e, b) ->
      let t = typeof ctx e in
      ctx.env <- (x, t) :: ctx.env;
      let r = try typeof ctx b with e -> ctx.env <- List.tl ctx.env; raise e in
      ctx.env <- List.tl ctx.env; r
  | Add (a, b) | Sub (a, b) -> join_ty ctx None (typeof ctx a) (typeof ctx b)
  | Scale a ->
      (match typeof ctx a with Pair _ -> refuse ctx obl_type 0 0 | t -> t)
  | Mulk (n, a, b) -> join_ty ctx (Some n) (typeof ctx a) (typeof ctx b)
  | PairE (a, b) -> Pair (typeof ctx a, typeof ctx b)
  | Fst a -> (match typeof ctx a with Pair (l, _) -> l | _ -> refuse ctx obl_proj 0 0)
  | Snd a -> (match typeof ctx a with Pair (_, r) -> r | _ -> refuse ctx obl_proj 0 0)
  | Call (f, _) ->
      if ctx.items.(f).alphas <> [] then refuse ctx obl_tapp_missing f 0
      else ctx.items.(f).ret_ty
  | Tapp (tp, a) ->
      let it = ctx.items.(tp.t_item) in
      if List.length tp.t_args <> List.length it.alphas then refuse ctx obl_tapp_arity tp.t_item 0;
      check_tapp_bounds ctx tp;
      let ta = typeof ctx a in
      if ctx.depth >= 16 then refuse ctx obl_type tp.t_item 0;
      let saved_env = ctx.env and saved_cur = ctx.cur in
      ctx.env <- [(it.param_var, ta)]; ctx.cur <- tp.t_item; ctx.depth <- ctx.depth + 1;
      let bt = try typeof ctx it.body with e ->
        ctx.env <- saved_env; ctx.cur <- saved_cur; ctx.depth <- ctx.depth - 1; raise e in
      ctx.env <- saved_env; ctx.cur <- saved_cur; ctx.depth <- ctx.depth - 1;
      subst ctx it tp.t_args bt
  | Opaque a -> ignore (typeof ctx a); Kn (Unknown, Unknown, FNone)
  | Require a ->
      (match typeof ctx a with
       | Num -> Num
       | Kn (_, k, f) when empty k || f = FQuiet -> Num
       | Kn _ -> refuse ctx obl_require 0 0
       | _ -> refuse ctx obl_type 0 0)
  | RequireExact a ->
      (match typeof ctx a with
       | Num -> Num
       | Kn (a, k, _) when empty a && empty k -> Num
       | Kn _ -> refuse ctx obl_require_exact 0 0
       | _ -> refuse ctx obl_type 0 0)
  | BoundOp (alpha, trait_id, a) ->
      (match bound_of ctx alpha with
       | None -> refuse ctx obl_bound trait_id alpha
       | Some c ->
           let t = typeof ctx a in
           if c = p_preserves_no_k then hole_ty t else Kn (Unknown, Unknown, FNone))

let rec knights acc = function
  | Knight (n, lo, hi) -> (n, lo, hi) :: acc
  | Let (_, a, b) | Add (a, b) | Sub (a, b) | PairE (a, b) -> knights (knights acc a) b
  | Mulk (_, a, b) -> knights (knights acc a) b
  | Scale a | Fst a | Snd a | Opaque a | Require a | RequireExact a -> knights acc a
  | Tapp (_, a) | Call (_, a) | BoundOp (_, _, a) -> knights acc a
  | _ -> acc

let rec scope_ok ctx it_idx = function
  | TVar a ->
      if List.mem a ctx.items.(it_idx).alphas then () else refuse ctx obl_scope a it_idx
  | Pair (l, r) -> scope_ok ctx it_idx l; scope_ok ctx it_idx r
  | _ -> ()

(* Returns `Ok or `Refused (code,a,b). Mirrors scl_lint_program. *)
let lint_program items impls =
  let ctx = { items = Array.of_list items; impls; env = []; cur = -1; depth = 0; refs = [] } in
  try
    Array.iteri (fun i it ->
      scope_ok ctx i it.param_ty; scope_ok ctx i it.ret_ty;
      ctx.env <- [(it.param_var, it.param_ty)]; ctx.cur <- i;
      ignore (typeof ctx it.body)) ctx.items;
    ctx.cur <- -1;
    let ks = Array.fold_left (fun acc it -> knights acc it.body) [] ctx.items in
    List.iter (fun (n, lo, hi) -> List.iter (fun (n2, lo2, hi2) ->
      if n = n2 && (lo <> lo2 || hi <> hi2) then refuse ctx obl_knight_consistent n 0) ks) ks;
    `Ok
  with Refuse (c, a, b) -> `Refused (c, a, b)

(* Type a single expression in a fresh ctx (mirrors scl_typeof tests). *)
let type_expr items impls cur env e =
  let ctx = { items = Array.of_list items; impls; env; cur; depth = 0; refs = [] } in
  try ignore (typeof ctx e); `Ok with Refuse (c, a, b) -> `Refused (c, a, b)
