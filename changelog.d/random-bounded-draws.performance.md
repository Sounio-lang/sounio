Random integers in a range (`rng_pcg_bounded`, and the shuffle and bootstrap of `random::sampling`) are faster: the unsigned remainder takes one division instead of a loop of 64 steps.
