Unit scales are now reduced after every multiplication and division and
compared by cross-multiplication. Equal scales with different spellings used
to be treated as different units, so a correct conversion chain was refused
with E001: `mg * (umol / (mg * L))` (scale 1000000/1000) did not match
`umol / L` (scale 1000/1). The creatinine bridge from mg/dL to umol/L now
type-checks. Different scales of one dimension (mg + g) and different
dimensions (mg/dL + umol/L) are still refused.
