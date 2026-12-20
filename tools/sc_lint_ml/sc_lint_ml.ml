(* sc_lint_ml FILE.scg: print `typed <TYPE>` or `refused <CODE>`.
   Exit 0 on either verdict; 2 on a malformed file or bad usage. *)

let read_file path =
  let ic = open_in_bin path in
  let n = in_channel_length ic in
  let s = really_input_string ic n in
  close_in ic;
  s

let () =
  match Sys.argv with
  | [| _; path |] ->
    (match Reader.parse (read_file path) with
     | exception Reader.Malformed msg ->
       Printf.eprintf "%s: malformed: %s\n" path msg;
       exit 2
     | exception Sys_error msg ->
       Printf.eprintf "%s\n" msg;
       exit 2
     | file ->
       (match Lint.check_file file with
        | t -> print_string ("typed " ^ Lint.pr_ty t ^ "\n")
        | exception Lint.Refused code -> print_string ("refused " ^ code ^ "\n")))
  | _ ->
    prerr_endline "usage: sc_lint_ml FILE.scg";
    exit 2
