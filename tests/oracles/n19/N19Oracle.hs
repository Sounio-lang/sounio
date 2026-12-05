{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE Safe #-}
-- N-19 witnesses W1-W3: Haskell semantic oracle, twin of tests/oracles/n19/n19_witness.sio.
-- Build: ghc -O2 N19Oracle.hs -o n19_oracle
-- Integer witnesses (W1, W3) are exact in Int. W2 mirrors the two floating
-- paths in Double (stdout, compared byte for byte with the other twins) and
-- adds, on stderr, the TRUE band of every sample computed in exact Rational
-- arithmetic from the same input doubles, so each floating path can be scored
-- against the definition rather than against another float implementation.
module Main (main) where

import Data.Array.Unboxed (UArray, listArray, (!))
import Data.Bits ((.&.))
import Data.List (foldl')
import System.IO (hPutStrLn, stderr)

minstdNext :: Int -> Int
minstdNext x = (x * 48271) `mod` 2147483647

weekday, business :: Int -> Int
weekday z = (z + 4) `mod` 7
business z = let w = weekday z in if w >= 1 && w <= 5 then 1 else 0

localDay :: Int -> Int -> Int -> Int
localDay z m h
  | t < 0 = z - 1
  | t >= 1440 = z + 1
  | otherwise = z
  where t = m + 60 * h

labelA, labelB :: Int -> Int -> Int -> Int
labelA z m h = business (localDay z m h)
labelB z m _ = business (localDay z m (-3))

w1Line :: Int -> String
w1Line h = "W1 h=" ++ show h ++ " A=" ++ show fa ++ " B=" ++ show fb
  where
    (fa, fb) = foldl' step (0, 0) [(z, m) | z <- [18262 .. 18262 + 2191], m <- [0 .. 1439]]
    step (!a, !b) (z, m) =
      ( if labelA z m h /= labelA z m 0 then a + 1 else a
      , if labelB z m h /= labelB z m 0 then b + 1 else b )

band :: Double -> Int
band x
  | x >= 50 = 0
  | x >= 30 = 1
  | x >= 15 = 2
  | otherwise = 3

bandQ :: Rational -> Int
bandQ x
  | x >= 50 = 0
  | x >= 30 = 1
  | x >= 15 = 2
  | otherwise = 3

-- IEEE-754 binary64 bit pattern of a positive finite double, without unsafe casts:
-- decodeFloat gives m * 2^e with 2^52 <= m < 2^53 for normal numbers.
bitsOf :: Double -> Int
bitsOf d =
  let (m, e) = decodeFloat d
      biased = e + 52 + 1023
  in (biased * 4503599627370496) + (fromIntegral m .&. 4503599627370495)

data W2 = W2 !Int !Int !Int !Int !Int !Int !Int

w2 :: Int -> Int -> (String, String)
w2 n seed = (out, extra)
  where
    go :: Int -> Int -> W2 -> W2
    go !i !x acc@(W2 eq flips ck1 ck2 wrong1 wrong2 _)
      | i >= n = acc
      | otherwise =
          let x1 = minstdNext x
              age = 18 + x1 `mod` 73
              x2 = minstdNext x1
              w = 40.0 + 110.0 * (fromIntegral x2 / 2147483647.0) :: Double
              x3 = minstdNext x2
              scr = 0.4 + 7.6 * (fromIntegral x3 / 2147483647.0) :: Double
              num = (140.0 - fromIntegral age) * w
              c1 = num / (72.0 * scr)
              su = scr * 88.4
              c2 = num / (72.0 * (su / 88.4))
              trueBand = bandQ ((140 - fromIntegral age) * toRational w / (72 * toRational scr))
              eq' = if c1 == c2 then eq + 1 else eq
              fl' = if band c1 /= band c2 then flips + 1 else flips
              k1 = (ck1 + bitsOf c1 `mod` 1000003) `mod` 1000000007
              k2 = (ck2 + bitsOf c2 `mod` 1000003) `mod` 1000000007
              wr1 = if band c1 /= trueBand then wrong1 + 1 else wrong1
              wr2 = if band c2 /= trueBand then wrong2 + 1 else wrong2
          in go (i + 1) x3 (W2 eq' fl' k1 k2 wr1 wr2 0)
    W2 eq flips ck1 ck2 wrong1 wrong2 _ = go 0 seed (W2 0 0 0 0 0 0 0)
    out = "W2 n=" ++ show n ++ " eq=" ++ show eq ++ " flips=" ++ show flips
          ++ " ck1=" ++ show ck1 ++ " ck2=" ++ show ck2
    extra = "W2R exact_band_wrong_path1=" ++ show wrong1 ++ " exact_band_wrong_path2=" ++ show wrong2

-- W3 ------------------------------------------------------------------
recoding :: Int -> Int -> (UArray Int Int, Int, Int)
recoding mode x0 = case mode of
  0 -> let (vals, x') = perItemMono 0 x0 [] in (listArray (0, 35) vals, x', 0)
  1 -> let x1 = minstdNext x0; a = x1 `mod` 5 + 1
           x2 = minstdNext x1; b = x2 `mod` 6
       in (listArray (0, 35) [a * c + b | _ <- [0 .. 8 :: Int], c <- [0 .. 3]], x2, a * 10 + 9 * b)
  _ -> let (vals, x') = perItemAff 0 x0 [] in (listArray (0, 35) vals, x', 0)
  where
    perItemMono :: Int -> Int -> [Int] -> ([Int], Int)
    perItemMono 9 x acc = (acc, x)
    perItemMono i x acc =
      let (cs, x') = incs 4 x 0 []
      in perItemMono (i + 1) x' (acc ++ cs)
    incs :: Int -> Int -> Int -> [Int] -> ([Int], Int)
    incs 0 x _ acc = (reverse acc, x)
    incs k x run acc = let x' = minstdNext x; run' = run + x' `mod` 10 + 1 in incs (k - 1) x' run' (run' : acc)
    perItemAff :: Int -> Int -> [Int] -> ([Int], Int)
    perItemAff 9 x acc = (acc, x)
    perItemAff i x acc =
      let x1 = minstdNext x; a = x1 `mod` 5 + 1
          x2 = minstdNext x1; b = x2 `mod` 6
      in perItemAff (i + 1) x2 (acc ++ [a * c + b | c <- [0 .. 3]])

data Acc = Acc !Int !Int !Int !Int !Int

patternStats :: UArray Int Int -> Int -> (Int, Int, Int, Int, Int, Int, Int)
patternStats g p = go 0 p 0 0 0 0 0 0
  where
    go :: Int -> Int -> Int -> Int -> Int -> Int -> Int -> Int -> (Int, Int, Int, Int, Int, Int, Int)
    go 9 _ s sr cnt cntr core corer = (s, sr, cnt, cntr, core, corer, 0)
    go j q !s !sr !cnt !cntr !core !corer =
      let d = q `mod` 4
          v = g ! (j * 4 + d)
          cnt' = if d >= 2 then cnt + 1 else cnt
          core' = if d >= 2 && j <= 1 then 1 else core
          up = v >= g ! (j * 4 + 2)
          cntr' = if up then cntr + 1 else cntr
          corer' = if up && j <= 1 then 1 else corer
      in go (j + 1) (q `div` 4) (s + d) (sr + v) cnt' cntr' core' corer'

w3 :: Int -> Int -> Int -> String
w3 mode recodings seed = line
  where
    loop :: Int -> Int -> Acc -> Acc
    loop k x acc
      | k >= recodings = acc
      | otherwise =
          let (g, x', tAff) = recoding mode x
              (qcf, qsf, qtf, maxB, minA) = foldl' (stepP g tAff) (0, 0, 0, -1, 1000000) [0 .. 262143]
              Acc a b c d e = acc
              repr' = if maxB < minA then e + 1 else e
          in loop (k + 1) x' (Acc (a + qcf) (b + qsf) (c + qtf) d repr')
    stepP g tAff (!qcf, !qsf, !qtf, !maxB, !minA) p =
      let (s, sr, cnt, cntr, core, corer, _) = patternStats g p
          qc = cnt >= 5 && core == 1
          qcr = cntr >= 5 && corer == 1
          qs = s >= 10
          qsr = sr >= 10
          qcf' = if qc /= qcr then qcf + 1 else qcf
          qsf' = if qs /= qsr then qsf + 1 else qsf
          qtf' = if mode == 1 && qs /= (sr >= tAff) then qtf + 1 else qtf
          (maxB', minA') = if s < 10 then (max maxB sr, minA) else (maxB, min minA sr)
      in (qcf', qsf', qtf', maxB', minA')
    Acc qcount qsum qsumt _ repr = loop 0 seed (Acc 0 0 0 0 0)
    line = "W3 mode=" ++ show mode ++ " recodings=" ++ show recodings ++ " qcount_flips=" ++ show qcount
           ++ " qsum_flips=" ++ show qsum ++ " qsum_tflips=" ++ show qsumt ++ " qsum_repr=" ++ show repr

main :: IO ()
main = do
  putStrLn "N19 instrument=sounio"
  mapM_ (putStrLn . w1Line) [-12 .. 14]
  let (o2, e2) = w2 1000000 20261202
  putStrLn o2
  hPutStrLn stderr e2
  mapM_ (\m -> putStrLn (w3 m 200 20261202)) [0, 1, 2]
