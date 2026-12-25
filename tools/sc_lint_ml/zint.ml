(* Exact integers for coefficients (coordinator ruling R2, 2026-12-20):
   coefficients are mathematical integers, with no wraparound and no silent
   release.  Standard library only.

   Representation: sign and magnitude, magnitude little-endian in base
   10_000 with no most-significant zero limb.  Zero is the unique value
   { neg = false; mag = [] }.  The representation is canonical, so the
   structural equality and compare of OCaml decide equality of values (the
   lint relies on this when it compares types containing forms). *)

type t = { neg : bool; mag : int list }

let base = 10_000

let zero = { neg = false; mag = [] }

let is_zero z = z.mag = []

let mk neg mag =
  let rec strip = function
    | [] -> []
    | l ->
      (match List.rev l with
       | 0 :: rest -> strip (List.rev rest)
       | _ -> l) in
  let mag = strip mag in
  { neg = (if mag = [] then false else neg); mag }

(* ---- magnitudes ---- *)

let rec mag_cmp_same_len a b =
  (* a, b little-endian, equal length: compare from the most significant limb *)
  match List.rev a, List.rev b with
  | x :: xs, y :: ys -> if x <> y then compare x y else mag_cmp_same_len (List.rev xs) (List.rev ys)
  | _ -> 0

let mag_cmp a b =
  let la = List.length a and lb = List.length b in
  if la <> lb then compare la lb else mag_cmp_same_len a b

let mag_add a b =
  let rec go a b carry =
    match a, b with
    | [], [] -> if carry = 0 then [] else [carry]
    | x :: xs, [] | [], x :: xs ->
      let s = x + carry in (s mod base) :: go xs [] (s / base)
    | x :: xs, y :: ys ->
      let s = x + y + carry in (s mod base) :: go xs ys (s / base) in
  go a b 0

(* requires a >= b *)
let mag_sub a b =
  let rec go a b borrow =
    match a, b with
    | [], [] -> assert (borrow = 0); []
    | [], _ :: _ -> assert false
    | x :: xs, [] ->
      let d = x - borrow in
      if d < 0 then (d + base) :: go xs [] 1 else d :: go xs [] 0
    | x :: xs, y :: ys ->
      let d = x - y - borrow in
      if d < 0 then (d + base) :: go xs ys 1 else d :: go xs ys 0 in
  go a b 0

let mag_mul a b =
  if a = [] || b = [] then []
  else begin
    let la = List.length a and lb = List.length b in
    let acc = Array.make (la + lb) 0 in
    List.iteri
      (fun i x ->
         List.iteri
           (fun j y ->
              (* x*y < 10^8 and the slot stays below 2*10^8 before carrying *)
              let s = acc.(i + j) + x * y in
              acc.(i + j) <- s mod base;
              acc.(i + j + 1) <- acc.(i + j + 1) + s / base)
           b)
      a;
    (* normalize carries *)
    let carry = ref 0 in
    for k = 0 to la + lb - 1 do
      let s = acc.(k) + !carry in
      acc.(k) <- s mod base;
      carry := s / base
    done;
    assert (!carry = 0);
    Array.to_list acc
  end

(* ---- signed ---- *)

let neg z = mk (not z.neg) z.mag

let add a b =
  if a.neg = b.neg then mk a.neg (mag_add a.mag b.mag)
  else begin
    let c = mag_cmp a.mag b.mag in
    if c = 0 then zero
    else if c > 0 then mk a.neg (mag_sub a.mag b.mag)
    else mk b.neg (mag_sub b.mag a.mag)
  end

let mul a b = mk (a.neg <> b.neg) (mag_mul a.mag b.mag)

let compare_z a b =
  match a.neg, b.neg with
  | false, true -> if is_zero a && is_zero b then 0 else 1
  | true, false -> -1
  | false, false -> mag_cmp a.mag b.mag
  | true, true -> mag_cmp b.mag a.mag

let of_int n =
  (* small literals used by the checker itself (1, -1) *)
  let rec limbs m = if m = 0 then [] else (m mod base) :: limbs (m / base) in
  if n >= 0 then mk false (limbs n) else mk true (limbs (- n))

(* [digits] is a nonempty string of decimal digits. *)
let of_digits ~negative digits =
  let n = String.length digits in
  let rec go hi acc =
    if hi <= 0 then List.rev acc
    else begin
      let lo = max 0 (hi - 4) in
      go lo (int_of_string (String.sub digits lo (hi - lo)) :: acc)
    end in
  mk negative (go n [])

let to_string z =
  match List.rev z.mag with
  | [] -> "0"
  | top :: rest ->
    let b = Buffer.create 16 in
    if z.neg then Buffer.add_char b '-';
    Buffer.add_string b (string_of_int top);
    List.iter (fun l -> Buffer.add_string b (Printf.sprintf "%04d" l)) rest;
    Buffer.contents b
