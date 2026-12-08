The native compile preflight now retains its parsed module closure, global
initializer side table, identity state, verdict, and specialized lowering list
for the front-half consumer. A compile therefore parses each closure module
once and runs the multi-module typecheck once; parser/checker overflow flags
remain fail-closed across the handoff.
