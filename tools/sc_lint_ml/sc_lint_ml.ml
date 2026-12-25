(* sc_lint_ml FILE.scg: print `typed <TYPE>` or `refused <CODE>`.
   Exit 0 on either verdict; 2 on a malformed file, a natural that a native
   int cannot hold (resource refusal, ruling R2), or bad usage.
   With SC_LINT_TRACE=1, a refusal also prints to stderr
   the line of lint.ml whose rule raised it, to audit that a code was reached for the
   intended reason (E315 in particular is shared by many rules). *)

let read_file path =
  let ic = open_in_bin path in
  let n = in_channel_length ic in
  let s = really_input_string ic n in
  close_in ic;
  s

let () =
  let trace = Sys.getenv_opt "SC_LINT_TRACE" = Some "1" in
  match Sys.argv with
  | [| _; path |] ->
    (match Reader.parse (read_file path) with
     | exception Reader.Unrepresentable lit ->
       (* R2: resource refusal, never a verdict *)
       Printf.eprintf "%s: cannot represent natural %s; no verdict\n" path lit;
       exit 2
     | exception Reader.Malformed msg ->
       Printf.eprintf "%s: malformed: %s\n" path msg;
       exit 2
     | exception Sys_error msg ->
       Printf.eprintf "%s\n" msg;
       exit 2
     | file ->
       (match Lint.check_file file with
        | t -> print_string ("typed " ^ Lint.pr_ty t ^ "\n")
        | exception Lint.Refused code ->
          if trace then Printf.eprintf "refused at lint.ml:%d\n" !Lint.refused_at;
          print_string ("refused " ^ code ^ "\n")))
  | _ ->
    prerr_endline "usage: sc_lint_ml FILE.scg";
    exit 2
