open Sc_lint

let () =
  List.iter (fun (id, items, impls) ->
    match lint_program items impls with
    | `Ok -> Printf.printf "CASE %s accept\n%!" id
    | `Refused (c, a, b) -> Printf.printf "CASE %s refuse:%d:%d:%d\n%!" id c a b)
    Corpus.cases;
  let (p, f) = Corpus.unit_tests () in
  Printf.printf "OCAML_UNIT passed=%d failed=%d\n%!" p f;
  if f > 0 then exit 1
