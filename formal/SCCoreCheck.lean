import SCCore

/-! ASCII wire reader and canonical printer for generic SC §7. -/
namespace SCCore.Wire
open Generic

private def nameChar (c : Char) := c.isAlphanum || c == '_'

private partial def tokenize : List Char → Check (List String)
  | [] => pure []
  | '-' :: '>' :: cs => return "->" :: (← tokenize cs)
  | '"' :: cs => do
    let chars := cs.takeWhile (· != '"')
    let '"' :: rest := cs.drop chars.length | throw "E315"
    unless chars.all (fun c => ' ' ≤ c && c ≤ '~' && c != '\\') do throw "E315"
    return ("\"" ++ String.ofList chars ++ "\"") :: (← tokenize rest)
  | c :: cs => do
    if c.isWhitespace then tokenize cs
    else if nameChar c then
      let tail := cs.takeWhile (if c.isDigit then Char.isDigit else nameChar)
      return String.ofList (c :: tail) :: (← tokenize (cs.drop tail.length))
    else return String.singleton c :: (← tokenize cs)

#guard (tokenize "let x=1in x".toList).toOption == some ["let", "x", "=", "1", "in", "x"]

abbrev P := StateT (List String) (Except String)

private def peek : P String := return (← get).headD ""
private def pop : P String := do
  let t :: ts ← get | throw "E315"
  set ts
  return t
private def eat (t : String) : P Unit := do
  unless (← pop) == t do throw "E315"
private def takeIf (t : String) : P Bool := do
  if (← peek) == t then eat t; return true
  return false
private def natural (s : String) : P Nat := do
  let some n := s.toNat? | throw "E315"
  unless toString n == s do throw "E315"
  return n
private def natP : P Nat := do natural (← pop)
/-- Parse the full decimal magnitude as Nat before applying the sign in Int. -/
private def intP : P Int := do
  let neg ← takeIf "-"
  let n ← natP
  return if neg then -(n : Int) else n
private def quoted : P String := do
  let t ← pop
  unless t.startsWith "\"" do throw "E315"
  return (t.drop 1 |>.dropEnd 1).toString
private def name : P String := do
  let t ← pop
  let some c := t.toList.head? | throw "E315"
  unless (c.isAlpha || c == '_') && !("fn bound impl for run num D K Knowledge Self tracked contract NoK Exact PreservesNoK knight gauss let in scale mul fst snd require requireExact opaque drop trunc independentAdd runtimeMix quantity io author declared".splitOn " ").contains t do throw "E315"
  return t

private partial def manySep {α : Type} (p : P α) (sep : String) : P (List α) := do
  let x ← p
  if ← takeIf sep then return x :: (← manySep p sep)
  return [x]

private def listP {α : Type} (p : P α) (stop : String) : P (List α) := do
  if ← takeIf stop then return []
  let xs ← manySep p ","
  eat stop
  return xs

private def srcP : P Src := do
  let t ← pop
  let n ← natural (t.drop 1).toString
  match t.toList.head? with
  | some 'q' => return .quantity n
  | some 'i' => eat "."; let d ← natP; eat "."; return .occurrence n (.io d (← natP))
  | some 'a' => eat "."; return .occurrence n (.author (← natP))
  | some 'r' => eat "["; return .fresh n ((← listP natP "]").map Nat.succ)
  | _ => throw "E315"

private def setP : P SSet := do
  if ← takeIf "?" then return .unknown
  eat "{"
  return .known (← listP srcP "}")

private def trackedP : P GTy := do
  eat "["
  let a ← setP
  eat ";"
  let k ← setP
  eat ";"
  let f ← if ← takeIf "?" then pure none else do
    eat "["
    let entry := do let s ← srcP; eat ":"; return (s, ← intP)
    pure (some (← listP entry "]"))
  eat "]"
  if let .known ks := k then
    unless (f.getD []).all (fun (s,_) => ks.contains s) do throw "E315"
  return .kn a k f

private partial def tyP : P GTy := do
  match ← peek with
  | "Self" => eat "Self"; return .rigid "Self"
  | "num" => eat "num"; return .num
  | "K" => eat "K"; trackedP
  | "D" => eat "D"; eat "("; let s ← quoted; eat ")"; return .discarded s
  | "(" => eat "("; let a ← tyP; eat ","; let b ← tyP; eat ")"; return .pair a b
  | _ => return .rigid (← name)

private partial def headP : P (Option Head) := do
  match ← peek with
  | "Knowledge" => eat "Knowledge"; return some .knowledge
  | "(" =>
    eat "("; let a ← headP; eat ","; let b ← headP; eat ")"
    return do return .pair (← a) (← b)
  | _ =>
    match ← tyP with
    | .num => return some .num
    | .discarded s => return if s.isEmpty then none else some (.discarded s)
    | _ => return none

private def identP : P Ident := do
  match ← pop with
  | "quantity" => return .quantity
  | "io" =>
    eat "("; let d ← natP; eat ","; let r ← natP; eat ")"; return .occurrence (.io d r)
  | "author" => eat "("; let l ← natP; eat ")"; return .occurrence (.author l)
  | _ => throw "E315"

private partial def exprP : P TermExpr := do
  let t ← peek
  match t with
  | "knight" =>
    eat t; eat "("; let n ← natP; eat ","; let lo ← intP; eat ","
    let hi ← intP; eat ","; let id ← identP; eat ")"; return .knight n lo hi id
  | "gauss" =>
    eat t; eat "("; let n ← natP; eat ","; let sd ← intP; eat ")"; return .gauss n sd
  | "let" =>
    eat t; let n ← name; eat "="; let a ← exprP; eat "in"; return .letE n a (← exprP)
  | "(" =>
    eat t; let a ← exprP
    let op ← match ← pop with
      | "+" => pure Binary.add | "-" => pure .sub | "," => pure .pair | _ => throw "E315"
    let b ← exprP; eat ")"; return .binary op a b
  | "scale" =>
    eat t; eat "("; let c ← intP; eat ","; let a ← exprP; eat ")"; return .unary (.scale c) a
  | "independentAdd" | "runtimeMix" | "mul" =>
    eat t; eat "("
    let op ← match t with
      | "mul" => do let n ← natP; eat ","; pure (Binary.mul n)
      | "independentAdd" => pure .independentAdd
      | _ => pure .runtimeMix
    let a ← exprP; eat ","; let b ← exprP; eat ")"; return .binary op a b
  | "drop" | "trunc" | "fst" | "snd" | "opaque" | "require" | "requireExact" =>
    eat t; eat "("; let a ← exprP
    let op ← match t with
      | "drop" => do
        let r ← if ← takeIf "," then some <$> quoted else pure none
        pure (Unary.drop r)
      | "trunc" => do
        let m ← if ← takeIf "," then some <$> pop else pure none
        pure (.trunc m)
      | "fst" => pure .fst | "snd" => pure .snd | "opaque" => pure .opaque
      | "require" => pure .require | _ => pure .exact
    eat ")"; return .unary op a
  | _ =>
    if t == "-" || t.toNat?.isSome then return .lit (← intP)
    let n ← name
    if ← takeIf "@" then
      let site ← natP; eat "["; let args ← manySep tyP ","; eat "]"
      eat "("; let a ← exprP; eat ")"; return .app n site args a
    if ← takeIf "." then
      let m ← name; eat "["
      let d ← if ← takeIf "Knowledge" then pure none else some <$> tyP
      eat "]"; eat "("; let a ← exprP; eat ")"; return .method n m d a
    return .var n

inductive Item where
  | fn (n : String) (params : Params) (x : String) (t : GTy) (b : TermExpr)
  | bound (n : String) (methods : Bound)
  | impl (n : String) (h : Option Head) (methods : List (String × TermExpr))
  deriving Inhabited

private def methodP : P (String × MethodSig) := do
  let n ← name; eat ":"; let t ← tyP; eat "->"
  let r ← if ← takeIf "tracked" then pure (ResultSig.tracked .omitted)
    else ResultSig.ordinary <$> tyP
  if (← get).take 2 == [";","contract"] then
    eat ";"; eat "contract"
    let .tracked _ := r | throw "E315"
    let c ← match ← pop with
      | "NoK" => pure Contract.noK | "Exact" => pure .exact
      | "PreservesNoK" => pure .preservesNoK | _ => throw "E315"
    return (n,⟨t,.tracked c⟩)
  return (n,⟨t,r⟩)

private def itemP : P Item := do
  let kind ← pop
  let n ← name
  match kind with
  | "fn" =>
    eat "<"
    let param := do
      let a ← name
      let bs ← if ← takeIf ":" then manySep name "+" else pure []
      return (a,bs)
    let params ← manySep param ","
    eat ">"; eat "("; let x ← name; eat ":"; let t ← tyP; eat ")"; eat "="
    return .fn n params x t (← exprP)
  | "bound" =>
    eat "{"
    if ← takeIf "}" then return .bound n []
    let methods ← manySep methodP ";"; eat "}"; return .bound n methods
  | "impl" =>
    eat "for"; let h ← headP; eat "{"
    if ← takeIf "}" then return .impl n h []
    let entry := do let m ← name; eat "="; return (m, ← exprP)
    let methods ← manySep entry ";"; eat "}"; return .impl n h methods
  | _ => throw "E315"

private partial def programP : P (List Item × TermExpr) := do
  if ← takeIf "run" then
    let e ← exprP
    unless (← get).isEmpty do throw "E315"
    return ([],e)
  let i ← itemP
  let (is,e) ← programP
  return (i::is,e)

def declarations : TermExpr → List (Nat × Int × Int)
  | .knight n lo hi _ => [(n,lo,hi)]
  | .letE _ a b | .binary _ a b => declarations a ++ declarations b
  | .unary _ a | .app _ _ _ a | .method _ _ _ a => declarations a
  | _ => []

def readModule (source : String) : Check (Decls × ModuleEnv × TermExpr) := do
  let header::ls := source.splitOn "\n" | throw "E315"
  unless header == "# G0" || header == "# G1" do throw "E315"
  let ((items,run),_) ← programP.run (← tokenize (String.intercalate "\n" ls).toList)
  let decls := items.flatMap fun
    | .fn _ _ _ _ b => declarations b
    | .impl _ _ ms => ms.flatMap (fun (_,b) => declarations b)
    | _ => []
  unless consistentB (decls ++ declarations run) do throw "E314"
  let mut env : ModuleEnv := {}
  for i in items do
    env ← match i with
      | .fn n ps x t b => abstractItem env n ps x t b
      | .bound n ms => registerBound env n ms
      | .impl n h ms => do registerImpl env n (← orTypeError h) ms
  return (decls ++ declarations run,env,run)

def checkFile (source : String) : Check GTy := do
  let (_,env,run) ← readModule source
  infer env [] [] [] run

private def methodError (dispatch impl : String) : String :=
  let source := "# G1\nbound Read { m : Self -> num }\n" ++ impl ++ s!"\nrun Read.m[{dispatch}](drop(1))\n"
  match checkFile source with
  | .error code => code
  | .ok _ => ""

#guard methodError "num" "" == "E315"
#guard methodError "Knowledge" "" == "E315"
#guard methodError "num" "impl Read for num { m = 0 }" == "E351"
#guard methodError "Knowledge" "impl Read for Knowledge { m = 0 }" == "E351"

private def srcKey : Src → List Nat
  | .quantity n => [0,n]
  | .occurrence n (.io d r) => [1,n,d,r]
  | .occurrence n (.author l) => [2,n,l]
  | .fresh n p => 3::n::p

private def srcText : Src → String
  | .quantity n => s!"q{n}"
  | .occurrence n (.io d r) => s!"i{n}.{d}.{r}"
  | .occurrence n (.author l) => s!"a{n}.{l}"
  | .fresh n p => "r" ++ toString n ++ "[" ++
      String.intercalate "," (p.map fun s => toString (s-1)) ++ "]"

private def setText : SSet → String
  | .unknown => "?"
  | .known xs => "{" ++ String.intercalate ","
      ((xs.eraseDups.mergeSort fun a b => decide (srcKey a ≤ srcKey b)).map srcText) ++ "}"

def typeText : GTy → String
  | .num => "num"
  | .discarded s => "D(\"" ++ s ++ "\")"
  | .rigid n | .sealed n => n
  | .pair a b => "(" ++ typeText a ++ "," ++ typeText b ++ ")"
  | .kn a k f =>
    let form := f.elim "?" fun entries => "[" ++ String.intercalate ","
      (entries.map fun (s,c) => srcText s ++ ":" ++ toString c) ++ "]"
    "K[" ++ setText a ++ ";" ++ setText k ++ ";" ++ form ++ "]"

end SCCore.Wire

def main : List String → IO UInt32
  | [path] => do
    try
      let result := SCCore.Wire.checkFile (← IO.FS.readFile path)
      IO.println (match result with
        | .ok t => "typed " ++ SCCore.Wire.typeText t
        | .error code => "refused " ++ code)
      return 0
    catch err =>
      match err with
      | .resourceExhausted .. => IO.eprintln (toString err); return 2
      | _ => throw err
  | _ => do IO.eprintln "usage: sc-core-check FILE.scg"; return 2
