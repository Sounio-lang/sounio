`molecular::forcefield_models` gains `System`, the one value the molecular
simulations accept: `molecular::brine::br_widom_frame` now takes `&System`,
built only by `model_X().system()`, so every solute-site pair it uses lies in one
source-declared set. `System` and the typed pairs of `forcefield_typed` have
private fields (E259 elsewhere), so no program can assemble parameters from two
models or forge a sourced pair with numbers of its own. A frame with a site type
outside the model is refused (8). `forcefield_typed.sio` now has its generator,
`scripts/molecular/gen_forcefield_typed.sio`.
`system_covering(mask)` picks the first declared set that holds every site type
present, so the choice does not depend on the order of the sites; a mixture no
set holds gets a System with no pair.
