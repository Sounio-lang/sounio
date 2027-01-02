"""Replay both v168 catalogues with integer polynomial evaluation.

The original receipt is a published anchor, not a derivation from the
48 fields. Preserve its descendants for v169 and later consumers.
"""

FIELDS = (
    277189357, 29837118, 367693213, 255409323, 411576874,
    995638697, 839232536, 971077767, 479999245, 239912256,
    937619929, 893139927, 132235218, 974395903, 568368767,
    228495843, 911169246, 785916873, 41883869, 324028289,
    820916947, 527721765, 437511874, 713010204, 725222703,
    77888110, 245178976, 1, 1, 0, 0, 8, 1, 8, 0, 2, 7, 15,
    1, 30, 0, 0, 0, 0, 0, 1, 47, 255,
)
AUDIT = (0, 1, 2, 3, 4, 5, 9, 10, 16, 17, 23, 24, 25, 26, 27, 28,
         29, 30, 35, 36, 37, 38, 39, 33, 40, 41, 42, 43, 44, 46, 45, 47)


def polynomial(seed, salt, *values):
    coefficients = [seed] + [x + salt for x in values]
    return sum(x * 16777619**i for i, x in enumerate(reversed(coefficients))) % 1000000007


def check_child1():
    # Reconstruct the imported seed independently of the Sounio mix loop.
    # FIELDS[0:2] are immutable catalogue anchors, not computed receipts.
    instance = polynomial(229, 3137, *FIELDS[2:31], 3, 2, 8, 1, 1, 1, 8, 0,
                          256, 32, 1000000, 5, *FIELDS[35:45], 47)
    certificate = polynomial(233, 3163, instance, *FIELDS[35:40], 1, 8, 0,
                             *FIELDS[40:48])
    artifact = polynomial(239, 3181, instance, certificate, 39, 1, 2, 8, 0,
                          *FIELDS[40:45], 47, 255)
    tail = [FIELDS[i] for i in AUDIT[2:-3]] + [47, 255]
    replay, revised = (polynomial(241, 3203, value, instance, certificate, *tail)
                       for value in (FIELDS[0], artifact))
    if (FIELDS[:2] != (277189357, 29837118) or len(tail) != 29 or
            (instance, certificate, artifact, replay, revised) !=
            (7187617, 361973575, 109981354, 777314173, 712656616)):
        raise SystemExit("unexpected child-1 obligation seed chain")


def chain(receipt):
    audit = polynomial(199, 2053, receipt, *(FIELDS[i] for i in AUDIT))
    entry = polynomial(101, 1103, 171, receipt, audit, 1, 171)
    manifest = polynomial(107, 1151, 168, 172, 971077767, 839232536, entry)
    result = polynomial(131, 1871, 168, 172, 10, 160, 1, 1, manifest)
    family = polynomial(149, 1907, 168, 172, 6, 4, 3, 2, 155, 2, manifest)
    acceptance = polynomial(137, 1889, 168, manifest, result)
    evidence = (manifest, result, family, acceptance)
    review = polynomial(157, 1931, 168, *evidence)
    ready = polynomial(163, 1951, 168, 31, *evidence, review)
    return receipt, audit, entry, *evidence, review, ready


if __name__ == "__main__":
    check_child1()
    published = (455287687, 365381856, 754167191, 785481354, 412187632,
                 953600335, 849717348, 769183626, 438739269)
    revised = (391530755, 602241957, 312353752, 343667915, 970374200,
               511786896, 911170214, 373055723, 57330990)
    receipt = polynomial(197, 2039, *FIELDS)
    if len(FIELDS) != 48 or len(AUDIT) != 32 or receipt == published[0]:
        raise SystemExit("invalid v168 input schema or indistinguishable anchors")
    for anchor, expected in [(published[0], published), (receipt, revised)]:
        derived = chain(anchor)
        if derived != expected:
            raise SystemExit(f"unexpected chain {derived}")
        print(*derived)
