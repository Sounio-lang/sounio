ADR-053 conditioning now keeps the added syndrome residual on the observation
reading, so joint fusion reconstructs the conditioned variance. Hardware
observations pass standard uncertainty and a valid confidence to
`correlated_from_source`. The PBPK witness votes the arterial Cmax and checks
the voted bits against that value.
