(* Abstract syntax of the SC witness wire format
   (docs/compiler/SC_GRAMMAR_AND_TYPING.md, section 7, "Wire grammar"). *)

(* Sources, section 3.  Declaration order fixes the printing order q,i,a,r;
   OCaml's structural compare then orders numeric fields left to right and
   paths lexicographically with shorter prefixes first. *)
type src =
  | Q of int                      (* quantity(n) *)
  | I of int * int * int          (* occurrence(n, io(digest,row)) *)
  | A of int * int                (* occurrence(n, author(label)) *)
  | R of int * int list * bool
      (* fresh(n, path): sites innermost first; the flag marks a symbolic
         path tail (the body's own abstract tail), false for a closed path *)

type set = Unknown | Known of src list   (* Known lists are kept sorted, deduplicated *)
type form = FNone | FSome of (src * Zint.t) list   (* raw ordered list; exact coefficients (R2) *)

type ty =
  | Num
  | TV of string                  (* rigid type parameter *)
  | Seal of string                (* seal(a) on a rigid a, opaque *)
  | Self                          (* only in method signatures *)
  | Pair of ty * ty
  | D of string                   (* discarded(reason) *)
  | K of set * set * form         (* Knowledge[A;K;f] *)

type head =
  | HNum
  | HD of string
  | HKnow
  | HPair of head * head
  | HClosedK                       (* an explicit K[..] in head position: E315 *)

type contract = NoK | Exact | PreservesNoK

type ident = Quantity | Io of int * int | Author of int

type expr =
  | Lit of Zint.t
  | Knight of int * Zint.t * Zint.t * ident
  | Gauss of int * Zint.t
  | Var of string
  | Let of string * expr * expr
  | Add of expr * expr
  | Sub of expr * expr
  | PairE of expr * expr
  | Scale of Zint.t * expr
  | Mul of int * expr * expr
  | Fst of expr
  | Snd of expr
  | Require of expr
  | RequireExact of expr
  | Opaque of expr
  | Call of string * int * ty list * expr
  | Meth of string * string * dispatch * expr
  | Drop of expr * string option
  | Trunc of expr * string option
  | IndAdd of expr * expr
  | RtMix of expr * expr

and dispatch = DKnow | DTy of ty

type meth = {
  mname : string;
  inp : ty;
  res : ty option;                (* None is the existential result `tracked` *)
  contract : contract option;
}

type item =
  | Fn of string * (string * string list) list * string * ty * expr
  | Bound of string * meth list
  | Impl of string * head * (string * expr) list

type file = { items : item list; run : expr }
