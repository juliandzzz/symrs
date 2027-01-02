import Std

namespace SymrsIdeal

abbrev Powers := List Nat
abbrev Term := Powers × Rat
abbrev Poly := List Term
abbrev Row := List Nat

def valid (n : Nat) (p : Poly) : Bool :=
  p.all (fun t => t.1.length == n && t.2 != 0) &&
  (p.map Prod.fst).eraseDups.length == p.length

def one (n : Nat) : Poly := [(List.replicate n 0, 1)]

def addTerm (t : Term) : Poly → Poly
  | [] => if t.2 == 0 then [] else [t]
  | u :: us =>
    if t.1 != u.1 then u :: addTerm t us
    else if t.2 + u.2 == 0 then us else (t.1, t.2 + u.2) :: us

def add (p q : Poly) : Poly := q.foldl (fun r t => addTerm t r) p

def mul (p q : Poly) : Poly :=
  p.foldl (fun r t => q.foldl (fun s u =>
    addTerm (List.zipWith (· + ·) t.1 u.1, t.2 * u.2) s) r) []

def same (p q : Poly) : Bool :=
  (add p (q.map fun t => (t.1, -t.2))).isEmpty

def power (n : Nat) (p : Poly) : Nat → Poly
  | 0 => one n
  | k + 1 =>
    let h := power n p ((k + 1) / 2)
    let sq := mul h h
    if k % 2 == 0 then mul p sq else sq
termination_by k => k
decreasing_by omega

def represented (gs pool : List Poly) (p : Poly) (row : Row) : Bool :=
  row.length == gs.length && row.all (· < pool.length) &&
  same p ((List.zipWith (fun g i => mul g (pool[i]?.getD [])) gs row).foldl add [])

def included (lhs rhs pool : List Poly) (rows : List Row) : Bool :=
  rows.length == lhs.length && (List.zipWith (represented rhs pool) lhs rows).all id

inductive Order where | lex | grevlex

def below (ord : Order) (a b : Powers) : Bool :=
  match ord with
  | .lex => decide (a < b)
  | .grevlex => if a.sum == b.sum then decide (b.reverse < a.reverse) else a.sum < b.sum

def leading (ord : Order) (p : Poly) : Term :=
  p.foldl (fun t u => if below ord t.1 u.1 then u else t) (p.headD ([], 0))

def multiple (ord : Order) (lcm : Powers) (p : Poly) : Poly :=
  let (m, c) := leading ord p
  mul [(List.zipWith (· - ·) lcm m, 1 / c)] p

def strictPair (ord : Order) (gs pool : List Poly) (pair : Poly × Poly) (row : Row) : Bool :=
  let (f, g) := pair
  let lcm := List.zipWith max (leading ord f).1 (leading ord g).1
  let s := add (multiple ord lcm f) ((multiple ord lcm g).map fun t => (t.1, -t.2))
  represented gs pool s row && (gs.zip row).all fun (h, i) =>
    (pool[i]?.getD []).all fun t => below ord (List.zipWith (· + ·) t.1 (leading ord h).1) lcm

def allPairs : List Poly → List (Poly × Poly)
  | [] => []
  | g :: gs => (gs.map fun h => (g, h)) ++ allPairs gs

def buchberger (ord : Order) (gs pool : List Poly) (rows : List Row) : Bool :=
  let pairs := allPairs gs
  gs.all (fun p => !p.isEmpty) && rows.length == pairs.length &&
  (List.zipWith (strictPair ord gs pool) pairs rows).all id

def covered (pool : List Poly) (rows : List Row) : Bool :=
  let refs := rows.flatten
  (List.range pool.length).all (fun i => refs.contains i)

def membership (n : Nat) (gs pool : List Poly) (p : Poly) (row : Row) : Bool :=
  (p :: gs ++ pool).all (valid n) && covered pool [row] && represented gs pool p row

def radical (n : Nat) (gs pool : List Poly) (p : Poly) (k : Nat) (row : Row) : Bool :=
  k != 0 && valid n p && membership n gs pool (power n p k) row

def nullstellensatz (n : Nat) (gs pool : List Poly) (row : Row) : Bool :=
  membership n gs pool (one n) row

def equalIdeals (n : Nat) (lhs rhs pool : List Poly) (lr rl : List Row) : Bool :=
  (lhs ++ rhs ++ pool).all (valid n) && covered pool (lr ++ rl) &&
  included lhs rhs pool lr && included rhs lhs pool rl

def groebner (n : Nat) (ord : Order) (gs pool : List Poly) (rows : List Row) : Bool :=
  (gs ++ pool).all (valid n) && covered pool rows && buchberger ord gs pool rows

end SymrsIdeal

open SymrsIdeal
