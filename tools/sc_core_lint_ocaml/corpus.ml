(* Hand-elaborated SC encodings of tests/sc_generic_p1/ (13 witnesses).
   Ids as in the Sounio lint tests: trait Shape=1, i64=10, bool=11,
   captured V=12, alpha T=1, U=2. The 9 P1 encodings mirror
   scl_test_p1_coincidence; N1..N4 are the E13 additions. *)
open Sc_lint

let shape_i64 = [{ i_trait = 1; i_type = 10; k_injects = false }]
let needs contract =
  { alphas = [1]; bounds = [(1, contract)]; param_var = 0;
    param_ty = TVar 1; ret_ty = TVar 1; body = Var 0 }
let identity =
  { alphas = [1]; bounds = [(0, 0)]; param_var = 0;
    param_ty = TVar 1; ret_ty = TVar 1; body = Var 0 }
let main_of body =
  { alphas = []; bounds = []; param_var = 0; param_ty = Num; ret_ty = Num; body }
let call item args = Tapp ({ t_item = item; t_args = args }, Lit)

let cases : (string * item list * impl list) list = [
  ("P1-IDENTITY-INFER", [identity; main_of (call 0 [(Num, 10)])], []);
  ("P1-TURBOFISH-EXPLICIT", [identity; main_of (call 0 [(Num, 10)])], []);
  ("P1-BOUND-VALID", [needs 0; main_of (call 0 [(Num, 10)])], shape_i64);
  ("P1-BOUND-REFUSED", [needs 0; main_of (call 0 [(Num, 11)])], shape_i64);
  ("P1-ASSOC-IMPL", [identity; main_of (call 0 [(Num, 10)])], []);
  ("P1-METHOD-NOCAPTURE",
   [{ alphas = [1; 2]; bounds = [(0, 0); (0, 0)]; param_var = 0;
      param_ty = TVar 1; ret_ty = TVar 1; body = Var 0 };
    main_of (call 0 [(Num, 10); (Num, 10)])], []);
  ("P1-CALLBACK-TUPLE", [identity; main_of (call 0 [(Pair (Num, Num), 10)])], []);
  ("P1-PHANTOM-STRUCT",
   [{ alphas = [1]; bounds = [(0, 0)]; param_var = 0; param_ty = Num;
      ret_ty = Num; body = Lit };
    main_of (call 0 [(Num, 10)])], []);
  ("P1-BOUND-METHOD-HOLE",
   [{ alphas = [1]; bounds = [(1, 0)]; param_var = 0; param_ty = TVar 1;
      ret_ty = TVar 1; body = BoundOp (1, 1, Var 0) }], []);
  (* N1: outer<V> (alpha 2, unbounded) calls needs [V]; concrete 12 has no impl. *)
  ("N1-CAPTURE",
   [needs 0;
    { alphas = [2]; bounds = [(0, 0)]; param_var = 0; param_ty = TVar 2;
      ret_ty = TVar 2; body = call 0 [(TVar 2, 12)] }], shape_i64);
  (* N2: keep<T outer, U: Shape inner> called [i64, bool] through borrowed recv. *)
  ("N2-BORROWED-BOUND",
   [{ alphas = [1; 2]; bounds = [(0, 0); (1, 0)]; param_var = 0;
      param_ty = TVar 2; ret_ty = TVar 2; body = Var 0 };
    main_of (call 0 [(Num, 10); (Num, 11)])], shape_i64);
  (* N3: explicit needs::<bool> — same SC node as P1-BOUND-REFUSED. *)
  ("N3-QUALIFIED-CALLEE", [needs 0; main_of (call 0 [(Num, 11)])], shape_i64);
  (* N4: mk<T: Shape>(n: i64), T in no value position; explicit mk [bool]. *)
  ("N4-UNINFERABLE-ARG",
   [{ alphas = [1]; bounds = [(1, 0)]; param_var = 0; param_ty = Num;
      ret_ty = Num; body = Var 0 };
    main_of (call 0 [(Num, 11)])], shape_i64);
]

(* The 18 non-corpus assertions of scl_run_tests (bounds 6 + epistemic 12),
   mirrored via type_expr; returns (passed, failed). *)
let unit_tests () =
  let passed = ref 0 and failed = ref 0 in
  let chk c = if c then incr passed else incr failed in
  let ok = function `Ok -> true | _ -> false in
  let refused code = function `Refused (c, _, _) -> c = code | _ -> false in
  chk (ok (type_expr [needs 0] shape_i64 (-1) [] (call 0 [(Num, 10)])));
  chk (refused obl_bound (type_expr [needs 0] shape_i64 (-1) [] (call 0 [(Num, 11)])));
  chk (refused obl_tapp_arity (type_expr [needs 0] [] (-1) [] (call 0 [])));
  chk (refused obl_tapp_missing (type_expr [needs 0] [] (-1) [] (Call (0, Lit))));
  chk (refused obl_contract (type_expr [needs 1]
    [{ i_trait = 1; i_type = 10; k_injects = true }] (-1) [] (call 0 [(Num, 10)])));
  chk (match lint_program
    [{ alphas = []; bounds = []; param_var = 0; param_ty = Num;
       ret_ty = TVar 99; body = Lit }] [] with
    | `Refused (c, _, _) -> c = obl_scope | `Ok -> false);
  chk (ok (type_expr [] [] (-1) [] (Require (Gauss 5))));
  chk (refused obl_require_exact (type_expr [] [] (-1) [] (RequireExact (Gauss 5))));
  chk (refused obl_require (type_expr [] [] (-1) [] (Require (Knight (3, 0, 1)))));
  chk (refused obl_knight_bounds (type_expr [] [] (-1) [] (Knight (3, 2, 1))));
  chk (refused obl_require (type_expr [] [] (-1) [] (Require (Opaque Lit))));
  chk (match lint_program
    [main_of (PairE (Knight (3, 0, 1), Knight (3, 0, 2)))] [] with
    | `Refused (c, _, _) -> c = obl_knight_consistent | `Ok -> false);
  chk (ok (type_expr [] [] (-1) [] (Require (Snd (PairE (Knight (3, 0, 1), Lit))))));
  chk (ok (type_expr [needs 1] [] 0 [] (Require (BoundOp (1, 1, Gauss 5)))));
  chk (refused obl_require_exact
    (type_expr [needs 1] [] 0 [] (RequireExact (BoundOp (1, 1, Lit)))));
  chk (refused obl_require (type_expr [needs 0] [] 0 [] (Require (BoundOp (1, 1, Gauss 5)))));
  chk (refused obl_bound (type_expr [] [] (-1) [] (BoundOp (1, 1, Gauss 5))));
  chk (refused obl_require
    (type_expr [needs 1] [] 0 [(0, TVar 1)] (Require (BoundOp (1, 1, Var 0)))));
  (!passed, !failed)
