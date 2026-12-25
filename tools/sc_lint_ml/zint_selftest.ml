(* Selftest of the exact integers used for coefficients (ruling R2).
   Exit 0 when every check passes, 1 otherwise.  Fixed values were computed
   independently with bc(1). *)

let failures = ref 0
let checks = ref 0

let check name ok =
  incr checks;
  if not ok then begin incr failures; Printf.printf "FAIL %s\n" name end

let z = Zint.of_int
let s = Zint.to_string
let d str =
  if str.[0] = '-' then Zint.of_digits ~negative:true (String.sub str 1 (String.length str - 1))
  else Zint.of_digits ~negative:false str

let rec pow b e = if e = 0 then z 1 else Zint.mul b (pow b (e - 1))

let () =
  Random.init 20261220;
  (* 1. agreement with native int where the native result cannot overflow *)
  for _ = 1 to 20000 do
    let r () = Random.int 0x3FFFFFFF - 0x1FFFFFFF in
    let a = r () and b = r () in
    check (Printf.sprintf "add %d %d" a b) (Zint.add (z a) (z b) = z (a + b));
    check (Printf.sprintf "mul %d %d" a b) (Zint.mul (z a) (z b) = z (a * b));
    check (Printf.sprintf "neg %d" a) (Zint.neg (z a) = z (- a));
    check (Printf.sprintf "cmp %d %d" a b) (Zint.compare_z (z a) (z b) = compare a b);
    check (Printf.sprintf "str %d" a) (s (z a) = string_of_int a);
    check (Printf.sprintf "digits %d" a) (d (string_of_int a) = z a)
  done;
  (* 2. identities on large values (beyond 63 bits) *)
  let big () =
    let len = 1 + Random.int 60 in
    let b = Bytes.init len (fun i -> Char.chr (Char.code '0' + (if i = 0 then 1 + Random.int 9 else Random.int 10))) in
    let v = Zint.of_digits ~negative:false (Bytes.to_string b) in
    if Random.bool () then Zint.neg v else v in
  for _ = 1 to 3000 do
    let a = big () and b = big () and c = big () in
    check "roundtrip" (d (s a) = a);
    check "add-sub" (Zint.add (Zint.add a b) (Zint.neg b) = a);
    check "self-cancel" (Zint.is_zero (Zint.add a (Zint.neg a)));
    check "mul-comm" (Zint.mul a b = Zint.mul b a);
    check "mul-assoc" (Zint.mul (Zint.mul a b) c = Zint.mul a (Zint.mul b c));
    check "distrib" (Zint.mul a (Zint.add b c) = Zint.add (Zint.mul a b) (Zint.mul a c));
    let diff = Zint.add a (Zint.neg b) in
    let sign = if Zint.is_zero diff then 0 else if diff.Zint.neg then -1 else 1 in
    check "cmp-sign" (Zint.compare_z a b = sign)
  done;
  (* 3. fixed values, computed with bc *)
  let two = z 2 in
  check "2^64" (s (pow two 64) = "18446744073709551616");
  check "2^128" (s (pow two 128) = "340282366920938463463374607431768211456");
  check "2^32*2^32" (s (Zint.mul (d "4294967296") (d "4294967296")) = "18446744073709551616");
  let n = Zint.add (pow (z 10) 20) (z (-1)) in
  check "(10^20-1)^2" (s (Zint.mul n n) = "9999999999999999999800000000000000000001");
  check "-(2^64)*3^50"
    (s (Zint.neg (Zint.mul (pow two 64) (pow (z 3) 50))) = "-13242880449982694369577199213879890630672384");
  check "2^64-2^64" (Zint.is_zero (Zint.add (pow two 64) (Zint.neg (pow two 64))));
  check "big sub"
    (s (Zint.add (d "123456789012345678901234567890") (Zint.neg (d "987654321098765432109876543210")))
     = "-864197532086419753208641975320");
  check "-0 is 0" (d "-0" = Zint.zero && s (d "-0") = "0");
  check "0000 limb" (s (d "100000000") = "100000000" && s (d "10000") = "10000");
  Printf.printf "zint selftest: %d/%d checks pass\n" (!checks - !failures) !checks;
  exit (if !failures = 0 then 0 else 1)
