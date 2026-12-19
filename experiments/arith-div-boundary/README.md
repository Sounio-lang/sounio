# Binary32 division at the smallest normal

## Exhaustive separating family

Let T = 2^-126 and H = 2^23. For finite nonzero magnitudes, write
x/y divided by T as (a/b) 2^k with normalized 24-bit integers
H ≤ a,b < 2H and k = e_x − e_y + 126. Here e denotes the unbiased
exponent of the normalized significand. RN-even on the gradual grid
takes a tiny quotient to T exactly on [1 − 2^-24, 1) in these units.
The lower endpoint ties to T, whose low bit is even.

Since 1/2 < a/b < 2, only k = 0 or −1 can enter the interval.
For k = 0 the positive integer b−a would be at most b/2^24 < 1.
For k = −1 the positive integer 2b−a must be at most 2b/2^24 < 2,
so a = 2b−1. The significand bounds then force b = H and a = 2H−1.
This is the lower endpoint itself. It is exactly representable at
unbounded exponent, so A flushes it. B flushes its exact magnitude.
C returns the signed T.

For normal inputs the numerator exponent field ranges from 1 through
127 and the denominator field is exactly 127 greater. Four sign choices
give 127 × 4 = 508 distinct divisions. Even without DAZ, normalizing a
subnormal numerator forces an even significand, and a subnormal
denominator would require a numerator exponent below −149. Neither
adds a separating encoding. With DAZ a subnormal operand becomes signed
zero before the operation. No square root with positive finite binary32
input can have a tiny nonzero result, since even sqrt(2^-149) exceeds T.

## Files and comparison on Mac

Run from the directory containing vectors.txt, reference.txt and classes.txt.
The portable generator and comparator require only a C++23 standard library.

```sh
c++ -std=c++23 -O2 sources/compare.cpp -o compare
./compare A x86-on.txt
./compare G x86-off.txt
```

Each input line is `div x y` or `sqrt x`. All words are eight lowercase
hex digits, most significant digit first. Preserve the operation, operand
text and row order in a device result file and append one result word
to each row. Run `./compare A mac-on.txt` or `./compare G mac-off.txt`.
The comparator prints mismatch counts against every column and exits
0 for a complete match to the selected column, 1 for mismatches, or 2
for a format or input error.

Reference lines repeat the input and append A B C G. A/B/C use signed
input DAZ. G preserves inputs and rounds directly to the gradual grid.
classes.txt contains one class per row. To regenerate, compile
sources/generate.cpp and run it in an empty directory. It uses integer
division with a remainder-based tie test, including a distinct rounding
step on the gradual grid for tiny results. Square root compares the
integer radicand against the squared midpoint. The generator draws
normal finite division inputs from MT19937 with seed 20271219.

The x86 runner uses DIVSS and SQRTSS, masked exceptions and round-to-nearest.
The GPU runner loads boundary.ptx through the CUDA driver. Each thread writes
both mode results for the same input. The scripts in sources record the job
commands. The CPU script optionally takes a directory of precompiled tools.
