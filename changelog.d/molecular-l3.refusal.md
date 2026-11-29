Two impls of one method on different instances of a generic struct now stop
with E319, and an impl whose target type is not declared stops with E320. A
refused E319 claim is not recorded, so the real compile after the preflight
refuses it again instead of building the program after printing the error.
