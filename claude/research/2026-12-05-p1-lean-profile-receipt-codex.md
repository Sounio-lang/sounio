# P1 independent-kernel receipt, Codex lane

Final evidence snapshot at 2026-12-06T01:54:04.111Z. The experiment measures the Sounio corpus at `5ba5dbccbf863466f07e24238a93e1840b8ec7c8`. The CephFS evidence directory is `/var/lib/cephfs-slurm/training/claude/p1-codex/evidence`.

**Complete-corpus status: BLOCKED.** Of 171 registered targets in formal/lean4, 156 built. The other two packages built all five root-package libraries and all six Omega root modules. The measured coverage counts every declaration owned by a module present in those successful build outputs.

## Scope and provenance

The fetched main advanced from 8f11e8f485cb078c869f09fbeb20728660ef5bf8 during setup. Both revisions have identical formal/ trees and bootstrap/model/sporos_vm blobs. The preregistration records both pins. The archive embedded in build jobs has SHA-256 96e4dde3bd7ee0db3cc89cd4c349ba79403c645148d91cf59c39f614586735a0. The source tree declares 5 + 171 + 1 Lake libraries. The Omega denominator below is its six declared root modules. Its repository toolchain is v4.29.0-rc2 with an unpinned Mathlib. The compatibility run used v4.33.0 and Mathlib db584cd6d46c92f209a44c0f1c829460d327499d with its dependency manifest and official cache.

| Package | Build job | Node | Built / expected | Failed targets | Slurm state |
|---|---|---|---|---|---|
| formal | 34375 | gpuorangefs-multi-r740-proxmox | 5/5 | — | COMPLETED |
| lean4 | 34376 | dl380-dl380-proxmox | 156/171 | SounioSatK65Reflect rc 1, SounioDeGreyChi5Transfer3511 rc 1, SounioDeGreyChi5Rooted3511 rc 1, SounioDeGreyChi5Eval3511 rc 1, SounioMultiquadFaithful rc 1, DeGreyChi5Vitrine rc 1, ErdosVitrine rc 1, SounioFiniteUnitDistanceWitness rc 1, SounioFiniteUnitDistanceWitnessSmoke rc 1, SounioFiniteUnitDistanceEuclideanSmoke rc 1, SounioRealPlaneGeometry rc 1, SounioMoserSpindleQ311EuclideanGeometry rc 1, SounioDeGreyRadicalSupport rc 1, SounioDeGreyChi5Param rc 1, SounioDeGreyChi529Exact rc 1 | FAILED |
| omega_mathlib | 34381 | dl380-dl380-proxmox | 6/6 | — | COMPLETED |

The pinned tree lacks the registered source file for 12 failed roots. Present-source failures include SounioMultiquadFaithful.lean:148:56, where the rewrite in SounioSqrt.RealCauchyField.evalNum_faithful_on_support fails to match mulR ?x oneR. The same error occurs while building DeGreyChi5Vitrine and SounioDeGreyChi5Param. Per-target logs and tree membership are in evidence/lean4-34376 and evidence/lean4-failure-roots.tsv. The README’s reproducer for SounioDeGreyChi529Exact is also absent from this commit.

All jobs used cpu-hpc/normal, both requested node exclusions, a private HOME, worker-local /tmp and at most 90 GiB. Each submission had a test-only admission request. Accounting for every job and result marker is in evidence/accounting.tsv. Result-marker steps have negligible RSS. Kernel MaxRSS below comes from the work step. GNU time reports the command high-water mark in KiB. A missing sampled MaxRSS is printed as a dash.

At the coordinator’s queue audit, 0 lane jobs were pending. No job was cancelled in response to that audit. The running IDs were 34574, 34576, 34582, 34670, 34672, 34684, 34690. Consolidated job 34742 uses eight CPUs and 4 GiB for parallel verification after those seven results. Its Slurm state is COMPLETED. The verified arm records are in evidence/consolidated-34742/summary.tsv.

## Measurement instruments

| Instrument | Repository | Commit | Executable SHA-256 |
|---|---|---|---|
| lean4export v4.33.0 | https://github.com/leanprover/lean4export | 15f6055e299ad5b89345e533cc2192f4cc00f659 | b96fdfe07615af1a4cb699a9c18688ab05a0b05fc7533af32a600c508b689280 |
| k1, official C++ kernel v4.33.0 | https://github.com/leanprover/lean4 | d8b18978322de05a8f3dba51ef03cf5461676c17 | e145f16473cede6bd6ba58872e584142d9925dfb533b523d5ec6415cd2207836 |
| k2, nanoda v0.4.33 | https://github.com/ammkrn/nanoda_lib | 7aa17cf6d5aca6a298db935f5a317076db2d1e25 | b29049450b08a629f849975294ea70e0a4494a8529e29aabfb2f7eeb70e2760b |
| k3, lean4lean arena-v4.33.0 | https://github.com/digama0/lean4lean | f38a4509971938efcad3474120b64c9b54dcde88 | 1e886e434ab727b8562d3ac1ed6edb0231307b6510bc78f88c7241e9a883300f |
| Project-root export driver | This lane, using pinned Export.dumpConstant | see CorpusExport.lean | b3ba7a8891dd6a50d32d4e5cf481e145c2fc57683d661da461c7926dc6f3920c |
| Module-owned export driver | This lane, using pinned Export.dumpConstant | see OwnedRoots.lean | 98ae1f7c1b5fa5b3037102b8b1d23779b046a7affd932f013d337480ae86f82a |
| Import group construction | This lane | see Layout.lean | 7cfd0152c898392cf56bce3beb27b135f3ffb7255b79574fa6c6ed3580d77132 |
| Raw module audit | This lane | see AuditModules.lean | 0e46f02bdc2c329eca5698af8dfa6518f187f09c9a92cf65b6bd14be0ee3cf6d |
| Checked-environment axiom query | This lane, using both replay results | see CheckedAxioms.lean | 9b12ea35a3113600118f62526752a68de423731ad8f53deb1c8aca9494e54d03 |
| Profile reader | This lane, using pinned Export.parseStream | see Profile.lean | 335622c90cc06cd659ad2fd780d8bc84162a84fce8f8c20b6e4eecd5222d207b |

k1 uses the lean-kernel-arena NDJSON front end at 4f92109362d047acc868109cd1f2b4df491e7971 with the stable toolchain and stable export reader. It calls Lean.Environment.replay in an empty environment. k3 uses --import to replay the same bytes. k2 uses one worker, both literal extensions, and admits every explicitly declared axiom to measure kernel acceptance. A separate dependency traversal measures theorem assumptions. On the first successful k2 pilot its optional pretty printer lacked an output destination after the type checks completed. Supplemental instrument hashes are in evidence/supplemental.sha256.

## Exports

The full export enumerates constants owned by imported project modules, including internal names and unsafe and partial declarations, then exports their transitive dependencies. The sidecar inventory uses tagged numeric/string name components. Logical supplements omit unsafe and partial roots. Target exports traverse only the named proof roots. Sizes are uncompressed NDJSON bytes. Supplementary streams overlap the full exports.

| Scope | Export job | Modules loaded as roots | Bytes | SHA-256 or state |
|---|---|---|---|---|
| Sporos labels module and imports / pilot | 34385 | 8 | 40625908 | `e9f6eaf39dcbebb106364d9f358f37e15dbd48398697dfc8f65738e0e2c9c2c7` |
| Two soundness targets / target | 34387 | 8 | 18599806 | `b7995b512a02ea0f7b4540769cb87ef701f3a0a559f1e8d6cda9b982a54244f8` |
| omega_mathlib / all | 34393 | 6 | 67035224 | `e8ac306f2ea4d3f356b7338182424289eeab7543278b8d330561affe7678c33b` |
| formal / all | 34397 | 153 | — | FAILED |
| lean4 / all | 34401 | 173 | 270278584 | `d6a84ea7c661fdaaaaf44078c04ce5dd51c0f6ae3ccc882c0afe876cb2bce40a` |
| formal / safe | 34412 | 153 | — | FAILED |
| lean4 / safe | 34416 | 173 | 269898142 | `6c5efb74929d6d5bd20cf62f8c8483e5dcc7ffb5b2a6eaa66bcbb6daebfc537d` |
| formal / seed | 34420 | 1 | 1553005 | `2433b3eb09abd7dea688d9d032801f4098bfd9ecb0067c1ef9cfe6236a13eaca` |
| formal / stage1 | 34424 | 1 | 276310338 | `3df7f1c46d79e57c3d83df8ef14f567cbe0ca1cb8841add82dba2a8b82012b78` |
| lean4 / shard-1 | 34503 | 171 | 268674734 | `3f26b581b9865f46f10679648060850eabf6f9171e4c63c43fcb135cb972b586` |
| lean4 / safe-1 | 34511 | 171 | 268294298 | `17e2b01d8db6e682672f9734c24d8e57121cd7e51add3529a8b89d2a78d19a2e` |
| lean4 / shard-2 | 34515 | 2 | 14342316 | `6ebd74ff1252c21f5ce6363c981275787cb67d4e715dc36ebbbfe3a4a62cc815` |
| lean4 / safe-2 | 34523 | 2 | 14342316 | `6ebd74ff1252c21f5ce6363c981275787cb67d4e715dc36ebbbfe3a4a62cc815` |
| formal / shard-early-1 | 34572 | 97 | 219883577 | `975fca7772e718e86a7f9b7fe290c1be156323aa8c0d53ccadb1be819df70ce2` |
| formal / safe-early-1 | 34580 | 97 | 219480432 | `f6c2219588ab6d6d175da663d7ea5439803b0a2f9e982cd61cb82c1babee6100` |
| formal / shard-early-2 | 34584 | 5 | 121675505 | `eda90618c31e1c73ee86e03d27729768423f911ac09488fd432ad9f2af3ec0c4` |
| formal / safe-early-2 | 34592 | 5 | 121672212 | `487444261af00d3f056c3a5c50bfc090c5094213318392af7a092e40801dc4bd` |
| formal / shard-early-3 | 34596 | 9 | 237895551 | `eb364ea60ae83ea9358c4524f70bfe24717330fd881b92b7d8b6e56966410b32` |
| formal / safe-early-3 | 34604 | 9 | 237876312 | `c11f3bd0d5f48c67153c18a7739c638cf0d040612509d0dc6e1efacca4a0e385` |
| formal / shard-early-4 | 34608 | 2 | 53977176 | `d518a6d7e526f9fc9bb69b1ee4cf9c53b0a83075c434ccf55c3c5e5e7f9e4558` |
| formal / safe-early-4 | 34616 | 2 | 53974878 | `e13ea063c45e81af6ae6a7648191862744ed00fcc23c9fbbcfd8ccace80c9f40` |
| formal / shard-early-5 | 34620 | 2 | 48560317 | `79e5de2b3172f3ca8a33e990ee7c45dbb9fa5c4548a5af1b595682d1ea6e94a0` |
| formal / safe-early-5 | 34628 | 2 | 47520186 | `9065f225a2a478e93138240875074cd238815c937cea768855a777422d0093bb` |
| formal / shard-early-6 | 34632 | 1 | 36668124 | `62a3da151d49844634690ae0818c9d03a0b9bed62ab30af7cda45513d6deedc3` |
| formal / safe-early-6 | 34640 | 1 | 36667198 | `0421337db774cece0c2950026d73e9dba7a8293a20cb7f57d23e4a98a13255dc` |
| formal / shard-early-7 | 34644 | 1 | 63126602 | `42ce27fc508a0da487a3427d606483da4024ede5228791c26c081c16291ecc75` |
| formal / safe-early-7 | 34652 | 1 | 63110320 | `2a937ec926c2c75be44e45547295a973726907b96bafc5f01cdfa6a6df7df971` |
| formal / shard-final-1 | 34668 | 28 | 531073017 | `3770a56d40678048cee4f8171756cc8cb2dc7038d7f965aa1a4cc77eb6cfb01e` |
| formal / safe-final-1 | 34676 | 28 | 531073017 | `3770a56d40678048cee4f8171756cc8cb2dc7038d7f965aa1a4cc77eb6cfb01e` |
| formal / shard-final-3 | 34680 | 5 | 372293925 | `67c68acd91eaf39c4be1bdecdc18239d3236b93a9a966ceed40a232d44bde571` |
| formal / safe-final-3 | 34688 | 5 | 372287626 | `204c09ef6033f9f1702b8e804afb3b89b8bf4bcc71f5eb1a025e7d1c9cd0d795` |
| formal / shard-final-6 | 34692 | 3 | 99395619 | `9ee7f7ee0444a8ce4a634f05c62515505b77a78a4c8a3966d05b7cd7a16dc65e` |
| formal / safe-final-6 | 34700 | 3 | 99388916 | `7f4d791b7db4c8119e5e309813a641974723fe47b2429e8af45a3b4376799431` |

Independent Slurm readback 34740 rehashed 37 staged streams and checked their file sizes. The complete SHA-256 manifest, including all single-root and control exports, is in evidence/readback-34740.tsv.

The module-owned exporter looks up the original ConstantInfo in the owning .olean before serializing. This preserves different proof bodies with the same global name. Its independent Omega calibration, job 34501, produced the same SHA-256 as the ordinary exporter in job 34393. The assignment and collision list for each package are in the layout job directories.

| Package snapshot | Pass | Layout job | State | Owner modules in each group |
|---|---|---|---|---|
| formal-34375 | checkpoint | 34490 | FAILED | — |
| formal-34375 | final | 34492 | COMPLETED | 129, 5, 8, 3, 2, 3, 2, 1 |
| lean4-34376 | final | 34494 | COMPLETED | 171, 2 |
| formal-34375 | checkpoint | 34499 | COMPLETED | 97, 5, 9, 2, 2, 1, 1 |

An independent coverage pass reads each module’s most-private .olean section and compares every recorded constant name and owner against the export inventory. The export profile in turn checks the inventory against the decoded NDJSON.

| Export | Audit job | State | Raw module-to-inventory result |
|---|---|---|---|
| 34393 | 34455 | COMPLETED | unique=70, inventory=70, missingOwners=0, extra=0 |
| 34397 | 34457 | CANCELLED | — |
| 34401 | 34459 | FAILED | unique=21301, inventory=21301, missingOwners=5, extra=0 |
| 34503 | 34509 | COMPLETED | unique=21136, inventory=21136, missingOwners=0, extra=0 |
| 34515 | 34521 | COMPLETED | unique=170, inventory=170, missingOwners=0, extra=0 |
| 34572 | 34578 | COMPLETED | unique=16738, inventory=16738, missingOwners=0, extra=0 |
| 34584 | 34590 | COMPLETED | unique=1514, inventory=1514, missingOwners=0, extra=0 |
| 34596 | 34602 | COMPLETED | unique=3837, inventory=3837, missingOwners=0, extra=0 |
| 34608 | 34614 | COMPLETED | unique=1170, inventory=1170, missingOwners=0, extra=0 |
| 34620 | 34626 | COMPLETED | unique=753, inventory=753, missingOwners=0, extra=0 |
| 34632 | 34638 | COMPLETED | unique=552, inventory=552, missingOwners=0, extra=0 |
| 34644 | 34650 | COMPLETED | unique=1560, inventory=1560, missingOwners=0, extra=0 |
| 34668 | 34674 | COMPLETED | unique=2775, inventory=2775, missingOwners=0, extra=0 |
| 34680 | 34686 | COMPLETED | unique=6629, inventory=6629, missingOwners=0, extra=0 |
| 34692 | 34698 | COMPLETED | unique=2102, inventory=2102, missingOwners=0, extra=0 |

The following logical supplements have the same SHA-256 and module manifest as their primary export. Their queued duplicate checks were withdrawn. The stock checker and timing results belong to the primary stream.

| Primary export | Equivalent supplement | Withdrawn job | SHA-256 |
|---|---|---|---|
| 34668 | 34676 | 34678 | 3770a56d40678048cee4f8171756cc8cb2dc7038d7f965aa1a4cc77eb6cfb01e |

Primary export bytes staged: 2,134,601,687 across 13 of 13 planned primary streams. This sums stored bytes, including repeated imported dependencies. When two modules define the same global name, independent import-compatible groups preserve their different declarations. In that case the shard exports supply the package measurement.

| Available primary project inventory | Total | def | thm | inductive | ctor | rec | quot | opaque | axiom | Mutual | Nested | Nat | String | Unsafe/partial |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sum over measured primary owner sets | 59006 | 16826 | 38482 | 532 | 1867 | 538 | 0 | 13 | 748 | 8 | 6 | 36981 | 399 | 376 |

## Replay and memory

| Export | Kernel | Job | Node | rc | Wall s | GNU KiB | Slurm MaxRSS |
|---|---|---|---|---|---|---|---|
| 34385 | k1 | 34389 | dl380-dl380-proxmox | 0 | 7.11 | 117728 | 189196K |
| 34385 | k3 | 34389 | dl380-dl380-proxmox | 0 | 8.73 | 118440 | 246608K |
| 34385 | k2 | 34406 | dl380-dl380-proxmox | 2 | 1.50 | 13732 | 14400K |
| 34387 | k1 | 34391 | dl380-dl380-proxmox | 0 | 4.59 | 83684 | 75076K |
| 34387 | k3 | 34391 | dl380-dl380-proxmox | 0 | 4.79 | 89692 | 73008K |
| 34387 | k2 | 34408 | dl380-dl380-proxmox | 0 | 1.60 | 50236 | 49328K |
| 34387 | k3-guard-on | 34451 | gpuorangefs-multi-r740-proxmox | 0 | 11.69 | 89260 | 225920K |
| 34387 | k2-noNat | 34453 | gpuorangefs-multi-r740-proxmox | 1 | 0.04 | 1980 | 2776K |
| 34393 | k2 | 34395 | gpuorangefs-multi-r740-proxmox | 0 | 8.64 | 81708 | 82220K |
| 34393 | k1 | 34395 | gpuorangefs-multi-r740-proxmox | 0 | 18.83 | 144128 | 220772K |
| 34393 | k3 | 34395 | gpuorangefs-multi-r740-proxmox | 0 | 22.51 | 152236 | 288720K |
| 34401 | k2 | 34403 | dl380-dl380-proxmox | 2 | 2.80 | 242772 | 242460K |
| 34401 | k1 | 34403 | dl380-dl380-proxmox | 0 | 179.89 | 1626876 | 1730480K |
| 34401 | k3 | 34403 | dl380-dl380-proxmox | 0 | 225.20 | 1770092 | 1977488K |
| 34416 | k2 | 34418 | dl380-dl380-proxmox | 0 | 137.16 | 1411664 | 1413456K |
| 34416 | k1 | 34418 | dl380-dl380-proxmox | 0 | 172.42 | 1626284 | 1739072K |
| 34416 | k3 | 34418 | dl380-dl380-proxmox | 0 | 214.47 | 1770488 | 1819976K |
| 34420 | k2 | 34422 | dl380-dl380-proxmox | 0 | 33.92 | 2803784 | 2810196K |
| 34420 | k1 | 34422 | dl380-dl380-proxmox | 0 | 30.37 | 4056976 | 4148760K |
| 34420 | k3 | 34422 | dl380-dl380-proxmox | 0 | 37.02 | 4152272 | 4311736K |
| 34420 | k3-on | 34428 | dl380-dl380-proxmox | 0 | 37.02 | 4153080 | 4310780K |
| 34420 | k3-off | 34428 | dl380-dl380-proxmox | 1 | 2.32 | 202376 | 320720K |
| 34420 | k3-guard-on | 34449 | dl380-dl380-proxmox | 0 | 36.64 | 4153020 | 4309764K |
| 34420 | k3-guard-off | 34449 | dl380-dl380-proxmox | 0 | 35.89 | 4153020 | 4166244K |
| 34420 | k3-guard-on | 34497 | dl380-dl380-proxmox | 0 | 34.90 | 4152208 | 4166284K |
| 34420 | k3-guard-off | 34497 | dl380-dl380-proxmox | 1 | 5.29 | 202316 | 330028K |
| 34420 | k3-guard-on | 34534 | dl380-dl380-proxmox | 0 | 36.69 | 4153024 | 4312748K |
| 34420 | k3-guard-off | 34534 | dl380-dl380-proxmox | 124 | 1800.40 | 12534148 | 12573172K |
| 34424 | k2 | 34426 | dl380-dl380-proxmox | 0 | 468.54 | 972936 | 975564K |
| 34424 | k1 | 34426 | dl380-dl380-proxmox | 0 | 813.78 | 1130028 | 1228428K |
| 34424 | k3 | 34426 | dl380-dl380-proxmox | 0 | 978.55 | 1143492 | 1152628K |
| 34503 | k2 | 34505 | gpuorangefs-multi-r740-proxmox | 2 | 4.86 | 242108 | 241464K |
| 34503 | k1 | 34505 | gpuorangefs-multi-r740-proxmox | 0 | 268.31 | 1627412 | 1743432K |
| 34503 | k3 | 34505 | gpuorangefs-multi-r740-proxmox | 0 | 341.00 | 1768604 | 2061012K |
| 34511 | k2 | 34513 | gpuorangefs-multi-r740-proxmox | 0 | 192.76 | 1409952 | 1413700K |
| 34515 | k2 | 34517 | dl380-dl380-proxmox | 0 | 0.99 | 25072 | 25676K |
| 34515 | k1 | 34517 | dl380-dl380-proxmox | 0 | 2.83 | 57280 | 123516K |
| 34515 | k3 | 34517 | dl380-dl380-proxmox | 0 | 3.46 | 65132 | 189840K |
| 34523 | k2 | 34525 | gpuorangefs-multi-r740-proxmox | 0 | 1.51 | 25060 | 25712K |
| 34572 | k2 | 34574 | gpuorangefs-multi-r740-proxmox | 2 | 3.80 | 150952 | 150268K |
| 34572 | k1 | 34574 | gpuorangefs-multi-r740-proxmox | 0 | 3390.06 | 4881548 | 6469640K |
| 34572 | k3 | 34574 | gpuorangefs-multi-r740-proxmox | 0 | 4174.48 | 4967592 | 7494168K |
| 34580 | k2 | 34582 | dl380-dl380-proxmox | 0 | 2528.35 | 3113092 | 3118168K |
| 34584 | k2 | 34586 | dl380-dl380-proxmox | 2 | 1.79 | 134232 | 134468K |
| 34584 | k1 | 34586 | dl380-dl380-proxmox | 0 | 124.86 | 3177848 | 3433196K |
| 34584 | k3 | 34586 | dl380-dl380-proxmox | 0 | 147.02 | 3169880 | 3994036K |
| 34592 | k2 | 34594 | gpuorangefs-multi-r740-proxmox | 0 | 122.78 | 1491816 | 1495672K |
| 34596 | k2 | 34598 | gpuorangefs-multi-r740-proxmox | 2 | 6.74 | 262868 | 262736K |
| 34596 | k1 | 34598 | gpuorangefs-multi-r740-proxmox | 0 | 824.49 | 3321492 | 3823136K |
| 34596 | k3 | 34598 | gpuorangefs-multi-r740-proxmox | 0 | 988.04 | 3312828 | 3465828K |
| 34604 | k2 | 34606 | gpuorangefs-multi-r740-proxmox | 0 | 525.80 | 1614764 | 1617068K |
| 34608 | k2 | 34610 | gpuorangefs-multi-r740-proxmox | 2 | 1.45 | 68808 | 67912K |
| 34608 | k1 | 34610 | gpuorangefs-multi-r740-proxmox | 0 | 41.80 | 131124 | 205924K |
| 34608 | k3 | 34610 | gpuorangefs-multi-r740-proxmox | 0 | 54.47 | 140164 | 272864K |
| 34616 | k2 | 34618 | gpuorangefs-multi-r740-proxmox | 0 | 22.26 | 96836 | 96864K |
| 34620 | k2 | 34622 | gpuorangefs-multi-r740-proxmox | 2 | 1.22 | 51028 | 49448K |
| 34620 | k1 | 34622 | gpuorangefs-multi-r740-proxmox | 0 | 36.55 | 324172 | 333436K |
| 34620 | k3 | 34622 | gpuorangefs-multi-r740-proxmox | 0 | 45.43 | 308376 | 303780K |
| 34628 | k2 | 34630 | gpuorangefs-multi-r740-proxmox | 0 | 26.94 | 146344 | 145856K |
| 34632 | k2 | 34634 | gpuorangefs-multi-r740-proxmox | 2 | 0.91 | 40016 | 39248K |
| 34632 | k1 | 34634 | gpuorangefs-multi-r740-proxmox | 0 | 32.32 | 1541140 | 1541284K |
| 34632 | k3 | 34634 | gpuorangefs-multi-r740-proxmox | 0 | 38.62 | 1542480 | 1527500K |
| 34640 | k2 | 34642 | gpuorangefs-multi-r740-proxmox | 0 | 22.79 | 714024 | 714512K |
| 34644 | k2 | 34646 | dl380-dl380-proxmox | 2 | 0.89 | 68640 | 68932K |
| 34644 | k1 | 34646 | dl380-dl380-proxmox | 0 | 35.09 | 632908 | 649308K |
| 34644 | k3 | 34646 | dl380-dl380-proxmox | 0 | 44.01 | 640300 | 667020K |
| 34652 | k2 | 34654 | gpuorangefs-multi-r740-proxmox | 0 | 28.18 | 360776 | 360724K |
| 34668 | k2 | 34670 | gpuorangefs-multi-r740-proxmox | 0 | 1114.72 | 2693896 | 2697204K |
| 34668 | k1 | 34670 | gpuorangefs-multi-r740-proxmox | 0 | 1676.53 | 4235904 | 5125.50M |
| 34668 | k3 | 34670 | gpuorangefs-multi-r740-proxmox | 0 | 2100.71 | 4220096 | 4859076K |
| 34680 | k2 | 34682 | dl380-dl380-proxmox | 2 | 5.62 | 359552 | 359236K |
| 34680 | k1 | 34682 | dl380-dl380-proxmox | 0 | 929.45 | 4135252 | 4701420K |
| 34680 | k3 | 34682 | dl380-dl380-proxmox | 0 | 1151.05 | 4119580 | 4706564K |
| 34688 | k2 | 34690 | dl380-dl380-proxmox | 0 | 628.36 | 2502004 | 2506300K |
| 34692 | k2 | 34694 | dl380-dl380-proxmox | 2 | 1.61 | 133220 | 131912K |
| 34692 | k1 | 34694 | dl380-dl380-proxmox | 0 | 167.15 | 3763912 | 4459716K |
| 34692 | k3 | 34694 | dl380-dl380-proxmox | 0 | 208.81 | 3750148 | 4480932K |
| 34700 | k2 | 34702 | gpuorangefs-multi-r740-proxmox | 0 | 167.59 | 2262212 | 2266224K |

| Primary package | Kernel | Streams accepted / staged | Sum of successful wall s | Max successful GNU KiB |
|---|---|---|---|---|
| omega_mathlib | k1 | 1/1 | 18.83 | 144128 |
| omega_mathlib | k2 | 1/1 | 8.64 | 81708 |
| omega_mathlib | k3 | 1/1 | 22.51 | 152236 |
| lean4 | k1 | 2/2 | 271.14 | 1627412 |
| lean4 | k2 | 1/2 | 0.99 | 25072 |
| lean4 | k3 | 2/2 | 344.46 | 1768604 |
| formal | k1 | 10/10 | 7258.30 | 4881548 |
| formal | k2 | 1/10 | 1114.72 | 2693896 |
| formal | k3 | 10/10 | 8952.64 | 4967592 |

The sums count wall time for completed, successful invocations, including each repeated dependency check. The k1 and k3 drivers skip unsafe and partial declarations even when the stream returns zero.

Build accounting for the five formal/ targets is below. Stage-1 and seed build times include only dependencies still needed when their Lake step started.

| Job step | Library | State | Elapsed s | Slurm MaxRSS |
|---|---|---|---|---|
| 34375.0 | Sounio | COMPLETED | 38 | 945948K |
| 34375.1 | Bootstrap | COMPLETED | 951 | 18104596K |
| 34375.2 | BootstrapSeeds | COMPLETED | 1906 | 15246808K |
| 34375.4 | BootstrapSporosStage1 | COMPLETED | 1545 | 49615836K |
| 34375.5 | BootstrapSporosVm | COMPLETED | 707 | 5285512K |

Supplemental jobs and their instrumented arms follow. Full Slurm accounting, including result steps, is preserved in evidence/accounting.tsv.

| Export | Observer job | State | Completed or failed arms (rc) |
|---|---|---|---|
| 34387 | 34410 | COMPLETED | timed-k1 (0), timed-k2 (0), timed-k3 (0) |
| 34387 | 34441 | COMPLETED | ops (0) |
| 34393 | 34431 | FAILED | timed-k1 (0), timed-k2 (1), timed-k3 (0), ops (127) |
| 34397 | 34433 | CANCELLED | — |
| 34401 | 34435 | COMPLETED | timed-k1 (0), timed-k3 (0), ops (0) |
| 34412 | 34437 | CANCELLED | — |
| 34416 | 34439 | COMPLETED | timed-k2 (0) |
| 34393 | 34445 | COMPLETED | timed-k2 (0), ops (0) |
| 34385 | 34447 | COMPLETED | timed-k1 (0), timed-k3 (0), ops (0) |
| 34503 | 34507 | FAILED | timed-k1 (0), timed-k2 (2), timed-k3 (0), ops (0) |
| 34511 | 34513 | COMPLETED | profile (0), k2 (0), timed-k2 (0) |
| 34515 | 34519 | COMPLETED | timed-k1 (0), timed-k2 (0), timed-k3 (0), ops (0) |
| 34523 | 34525 | COMPLETED | profile (0), k2 (0), timed-k2 (0) |
| 34572 | 34576 | FAILED | timed-k1 (0), timed-k2 (2), timed-k3 (0), ops (0) |
| 34580 | 34582 | COMPLETED | profile (0), k2 (0), timed-k2 (0) |
| 34584 | 34588 | FAILED | timed-k1 (0), timed-k2 (2), timed-k3 (0), ops (0) |
| 34592 | 34594 | COMPLETED | profile (0), k2 (0), timed-k2 (0) |
| 34596 | 34600 | FAILED | timed-k1 (0), timed-k2 (2), timed-k3 (0), ops (0) |
| 34604 | 34606 | COMPLETED | profile (0), k2 (0), timed-k2 (0) |
| 34608 | 34612 | FAILED | timed-k1 (0), timed-k2 (2), timed-k3 (0), ops (0) |
| 34616 | 34618 | COMPLETED | profile (0), k2 (0), timed-k2 (0) |
| 34620 | 34624 | FAILED | timed-k1 (0), timed-k2 (2), timed-k3 (0), ops (0) |
| 34628 | 34630 | COMPLETED | profile (0), k2 (0), timed-k2 (0) |
| 34632 | 34636 | FAILED | timed-k1 (0), timed-k2 (2), timed-k3 (0), ops (0) |
| 34640 | 34642 | COMPLETED | profile (0), k2 (0), timed-k2 (0) |
| 34644 | 34648 | FAILED | timed-k1 (0), timed-k2 (2), timed-k3 (0), ops (0) |
| 34652 | 34654 | COMPLETED | profile (0), k2 (0), timed-k2 (0) |
| 34668 | 34672 | COMPLETED | timed-k1 (0), timed-k2 (0), timed-k3 (0), ops (0) |
| 34676 | 34678 | CANCELLED by 1000 | — |
| 34680 | 34684 | FAILED | timed-k1 (0), timed-k2 (2), timed-k3 (0), ops (0) |
| 34688 | 34690 | COMPLETED | profile (0), k2 (0), timed-k2 (0) |
| 34692 | 34696 | FAILED | timed-k1 (0), timed-k2 (2), timed-k3 (0), ops (0) |
| 34700 | 34702 | COMPLETED | profile (0), k2 (0), timed-k2 (0) |

## Declaration profile

Counts come from serialized records. An inductive block is expanded into types, constructors and recursors. Mutual counts inductive types with multiple type names in their block. Nested counts types with positive numNested. Nat and String columns count declarations containing a literal directly in a type, value or recursor rule RHS. Unsafe/partial is the union. Import closures can overlap between exports.

| Export | Scope | Total | def | thm | inductive | ctor | rec | quot | opaque | axiom | Mutual | Nested | Nat | String | Unsafe/partial |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 34385 | project | 1440 | 535 | 781 | 14 | 96 | 14 | 0 | 0 | 0 | 0 | 0 | 580 | 10 | 9 |
| 34385 | dependency | 2462 | 978 | 1087 | 118 | 150 | 120 | 4 | 2 | 3 | 0 | 1 | 625 | 10 | 0 |
| 34387 | project | 507 | 244 | 139 | 14 | 96 | 14 | 0 | 0 | 0 | 0 | 0 | 175 | 0 | 0 |
| 34387 | dependency | 2383 | 931 | 1085 | 111 | 135 | 113 | 4 | 1 | 3 | 0 | 1 | 615 | 5 | 0 |
| 34393 | project | 70 | 13 | 57 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 56 | 0 | 0 |
| 34393 | dependency | 16295 | 4171 | 10441 | 529 | 602 | 531 | 4 | 14 | 3 | 0 | 1 | 4364 | 79 | 0 |
| 34401 | project | 21301 | 7223 | 11938 | 251 | 1000 | 255 | 0 | 10 | 624 | 8 | 4 | 12480 | 137 | 153 |
| 34401 | dependency | 11075 | 3403 | 6702 | 272 | 404 | 274 | 4 | 13 | 3 | 0 | 1 | 3999 | 91 | 0 |
| 34416 | project | 21148 | 7070 | 11938 | 251 | 1000 | 255 | 0 | 10 | 624 | 8 | 4 | 12400 | 124 | 0 |
| 34416 | dependency | 11064 | 3395 | 6702 | 271 | 403 | 273 | 4 | 13 | 3 | 0 | 1 | 3995 | 90 | 0 |
| 34420 | project | 15 | 13 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 | 0 | 0 |
| 34420 | dependency | 818 | 442 | 132 | 71 | 100 | 71 | 0 | 1 | 1 | 0 | 0 | 185 | 3 | 0 |
| 34424 | project | 9 | 2 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| 34424 | dependency | 11114 | 1646 | 8834 | 164 | 296 | 166 | 4 | 1 | 3 | 0 | 1 | 8327 | 12 | 0 |
| 34503 | project | 21136 | 7167 | 11836 | 249 | 997 | 253 | 0 | 10 | 624 | 8 | 4 | 12386 | 137 | 153 |
| 34503 | dependency | 11071 | 3402 | 6699 | 272 | 404 | 274 | 4 | 13 | 3 | 0 | 1 | 3998 | 91 | 0 |
| 34511 | project | 20983 | 7014 | 11836 | 249 | 997 | 253 | 0 | 10 | 624 | 8 | 4 | 12306 | 124 | 0 |
| 34511 | dependency | 11060 | 3394 | 6699 | 271 | 403 | 273 | 4 | 13 | 3 | 0 | 1 | 3994 | 90 | 0 |
| 34515 | project | 170 | 56 | 107 | 2 | 3 | 2 | 0 | 0 | 0 | 0 | 0 | 95 | 0 | 0 |
| 34515 | dependency | 3160 | 1258 | 1389 | 133 | 219 | 136 | 4 | 2 | 19 | 4 | 2 | 924 | 11 | 0 |
| 34523 | project | 170 | 56 | 107 | 2 | 3 | 2 | 0 | 0 | 0 | 0 | 0 | 95 | 0 | 0 |
| 34523 | dependency | 3160 | 1258 | 1389 | 133 | 219 | 136 | 4 | 2 | 19 | 4 | 2 | 924 | 11 | 0 |
| 34572 | project | 16738 | 7005 | 8415 | 216 | 758 | 218 | 0 | 2 | 124 | 0 | 2 | 7677 | 206 | 171 |
| 34572 | dependency | 7351 | 2521 | 3985 | 233 | 346 | 235 | 4 | 24 | 3 | 0 | 1 | 2653 | 59 | 0 |
| 34580 | project | 16567 | 6834 | 8415 | 216 | 758 | 218 | 0 | 2 | 124 | 0 | 2 | 7596 | 191 | 0 |
| 34580 | dependency | 7351 | 2521 | 3985 | 233 | 346 | 235 | 4 | 24 | 3 | 0 | 1 | 2653 | 59 | 0 |
| 34584 | project | 1514 | 318 | 1165 | 9 | 13 | 9 | 0 | 0 | 0 | 0 | 0 | 893 | 22 | 3 |
| 34584 | dependency | 7714 | 2610 | 4173 | 234 | 431 | 236 | 4 | 23 | 3 | 0 | 1 | 3068 | 94 | 0 |
| 34592 | project | 1511 | 315 | 1165 | 9 | 13 | 9 | 0 | 0 | 0 | 0 | 0 | 892 | 22 | 0 |
| 34592 | dependency | 7714 | 2610 | 4173 | 234 | 431 | 236 | 4 | 23 | 3 | 0 | 1 | 3068 | 94 | 0 |
| 34596 | project | 3837 | 789 | 2969 | 20 | 39 | 20 | 0 | 0 | 0 | 0 | 0 | 2419 | 12 | 14 |
| 34596 | dependency | 10928 | 3300 | 6653 | 246 | 463 | 248 | 4 | 11 | 3 | 0 | 1 | 5920 | 34 | 0 |
| 34604 | project | 3823 | 775 | 2969 | 20 | 39 | 20 | 0 | 0 | 0 | 0 | 0 | 2412 | 12 | 0 |
| 34604 | dependency | 10928 | 3300 | 6653 | 246 | 463 | 248 | 4 | 11 | 3 | 0 | 1 | 5920 | 34 | 0 |
| 34608 | project | 1170 | 171 | 942 | 19 | 19 | 19 | 0 | 0 | 0 | 0 | 0 | 1016 | 7 | 3 |
| 34608 | dependency | 4463 | 1619 | 2213 | 152 | 310 | 155 | 4 | 7 | 3 | 0 | 2 | 1617 | 22 | 0 |
| 34616 | project | 1167 | 168 | 942 | 19 | 19 | 19 | 0 | 0 | 0 | 0 | 0 | 1014 | 7 | 0 |
| 34616 | dependency | 4463 | 1619 | 2213 | 152 | 310 | 155 | 4 | 7 | 3 | 0 | 2 | 1617 | 22 | 0 |
| 34620 | project | 753 | 156 | 596 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 576 | 2 | 8 |
| 34620 | dependency | 7394 | 2495 | 3984 | 229 | 432 | 231 | 4 | 16 | 3 | 0 | 1 | 2655 | 54 | 0 |
| 34628 | project | 745 | 148 | 596 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 571 | 2 | 0 |
| 34628 | dependency | 7157 | 2339 | 3920 | 225 | 423 | 227 | 4 | 16 | 3 | 0 | 1 | 2580 | 54 | 0 |
| 34632 | project | 552 | 93 | 450 | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 387 | 0 | 1 |
| 34632 | dependency | 3800 | 1457 | 1836 | 139 | 219 | 141 | 4 | 1 | 3 | 0 | 1 | 1242 | 15 | 0 |
| 34640 | project | 551 | 92 | 450 | 3 | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 386 | 0 | 0 |
| 34640 | dependency | 3800 | 1457 | 1836 | 139 | 219 | 141 | 4 | 1 | 3 | 0 | 1 | 1242 | 15 | 0 |
| 34644 | project | 1560 | 338 | 1187 | 6 | 23 | 6 | 0 | 0 | 0 | 0 | 0 | 1139 | 3 | 11 |
| 34644 | dependency | 5268 | 1780 | 2863 | 154 | 306 | 156 | 4 | 2 | 3 | 0 | 1 | 2046 | 25 | 0 |
| 34652 | project | 1549 | 327 | 1187 | 6 | 23 | 6 | 0 | 0 | 0 | 0 | 0 | 1130 | 3 | 0 |
| 34652 | dependency | 5268 | 1780 | 2863 | 154 | 306 | 156 | 4 | 2 | 3 | 0 | 1 | 2046 | 25 | 0 |
| 34668 | project | 2775 | 266 | 2506 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 2303 | 10 | 0 |
| 34668 | dependency | 16265 | 3204 | 12140 | 236 | 438 | 238 | 4 | 2 | 3 | 0 | 1 | 11161 | 31 | 0 |
| 34680 | project | 6629 | 225 | 6390 | 4 | 6 | 4 | 0 | 0 | 0 | 0 | 0 | 6287 | 0 | 6 |
| 34680 | dependency | 7126 | 2063 | 4365 | 172 | 344 | 174 | 4 | 1 | 3 | 0 | 1 | 3843 | 12 | 0 |
| 34688 | project | 6623 | 219 | 6390 | 4 | 6 | 4 | 0 | 0 | 0 | 0 | 0 | 6283 | 0 | 0 |
| 34688 | dependency | 7126 | 2063 | 4365 | 172 | 344 | 174 | 4 | 1 | 3 | 0 | 1 | 3843 | 12 | 0 |
| 34692 | project | 2102 | 229 | 1862 | 3 | 5 | 3 | 0 | 0 | 0 | 0 | 0 | 1747 | 0 | 6 |
| 34692 | dependency | 3954 | 1674 | 1665 | 146 | 313 | 148 | 4 | 1 | 3 | 0 | 1 | 1204 | 17 | 0 |
| 34700 | project | 2096 | 223 | 1862 | 3 | 5 | 3 | 0 | 0 | 0 | 0 | 0 | 1743 | 0 | 0 |
| 34700 | dependency | 3954 | 1674 | 1665 | 146 | 313 | 148 | 4 | 1 | 3 | 0 | 1 | 1204 | 17 | 0 |

Named project inductives with either feature are in evidence/project-inductives.tsv. Each row identifies its module and the number of nested types reported by the exporter.

## Literal operations observed in replay

The supplemental k3 observer marks a successful reduceNat fast path or Nat-literal-to-constructor expansion, and separately marks String-literal-to-constructor expansion. The counts below refer to addDecl calls that exercise the operation on this replay. Generated constructor/recursor comparisons and mutual blocks do not correspond one-to-one to independently submitted declarations. Counterfactual necessity requires a paired experiment.

| Export | Job | All observed calls | Project calls | Nat exercised | String exercised | Both |
|---|---|---|---|---|---|---|
| 34385 | 34447 | 3510 | 1321 | 271 | 0 | 0 |
| 34387 | 34441 | 2529 | 397 | 109 | 0 | 0 |
| 34393 | 34445 | 15229 | 70 | 16 | 0 | 0 |
| 34401 | 34435 | 30283 | 19889 | 6915 | 5 | 5 |
| 34503 | 34507 | 27498 | 17116 | 6472 | 4 | 4 |
| 34515 | 34519 | 2965 | 165 | 32 | 0 | 0 |
| 34572 | 34576 | 21459 | 14692 | 3829 | 20 | 20 |
| 34584 | 34588 | 8533 | 1489 | 545 | 0 | 0 |
| 34596 | 34600 | 13978 | 3764 | 1723 | 6 | 6 |
| 34608 | 34612 | 5124 | 1129 | 536 | 0 | 0 |
| 34620 | 34624 | 7473 | 745 | 407 | 0 | 0 |
| 34632 | 34636 | 3982 | 545 | 241 | 0 | 0 |
| 34644 | 34648 | 6323 | 1520 | 880 | 1 | 1 |
| 34668 | 34672 | 18359 | 2773 | 2033 | 3 | 3 |
| 34680 | 34684 | 13218 | 6613 | 5680 | 0 | 0 |
| 34692 | 34696 | 5578 | 2088 | 1476 | 0 | 0 |

Across 13 completed primary streams, 23870 project calls exercised Nat operations and 34 exercised String expansion, from 52709 observed project calls. The sets overlap on 34 calls.

## Named axiom closures

The walker follows the type and proof/value, inductive constructor types, and Lean’s quotient convention from the decoded export. The acceptance column lists completed replays on that stream. All three kernels see the same graph. This is one structural closure measurement per theorem, independent of native checker reporting.

| Export | Declaration | Axiom names from export | Successful kernels |
|---|---|---|---|
| 34385 | `Sporos.Labels.labels_sound` | `[Quot.sound, Classical.choice, propext]` | k1, k3 |
| 34385 | `Sporos.Labels.measured_sound` | `[Quot.sound, Classical.choice, propext]` | k1, k3 |
| 34387 | `Sporos.Labels.labels_sound` | `[Quot.sound, Classical.choice, propext]` | k1, k3, k2 |
| 34387 | `Sporos.Labels.measured_sound` | `[Quot.sound, Classical.choice, propext]` | k1, k3, k2 |
| 34424 | `SporosX1.stage1_oracle_exists_target` | `[Quot.sound, Classical.choice, propext]` | k2, k1, k3 |
| 34424 | `SporosX1.stage1_final_target` | `[Quot.sound, Classical.choice, propext]` | k2, k1, k3 |
| 34424 | `SporosX1.stage1_final_exit2_target` | `[Quot.sound, Classical.choice, propext]` | k2, k1, k3 |
| 34572 | `Sporos.Labels.labels_sound` | `[Quot.sound, Classical.choice, propext]` | k1, k3 |
| 34572 | `Sporos.Labels.measured_sound` | `[Quot.sound, Classical.choice, propext]` | k1, k3 |
| 34580 | `Sporos.Labels.labels_sound` | `[Quot.sound, Classical.choice, propext]` | k2 |
| 34580 | `Sporos.Labels.measured_sound` | `[Quot.sound, Classical.choice, propext]` | k2 |
| 34668 | `SporosX1.stage1_oracle_exists_target` | `[Quot.sound, Classical.choice, propext]` | k2, k1, k3 |
| 34668 | `SporosX1.stage1_final_target` | `[Quot.sound, Classical.choice, propext]` | k2, k1, k3 |
| 34668 | `SporosX1.stage1_final_exit2_target` | `[Quot.sound, Classical.choice, propext]` | k2, k1, k3 |

The supplemental k1 and k3 drivers call Lean.collectAxioms on the environment returned by replay. For k2, each supplemental export has one theorem root. Nanoda checks that stream and prints every declared axiom using its own parser and pretty printer. The structural walker above tests reachability from the theorem.

| Declaration | Kernel | Export | Check job | Wall s | Axioms reported or state | Stream SHA-256 |
|---|---|---|---|---|---|---|
| SporosX1.stage1_oracle_exists_target | k1 | 34424 | 34561 | 1209.79 | #[propext, Classical.choice, Quot.sound] | 3df7f1c46d79e57c3d83df8ef14f567cbe0ca1cb8841add82dba2a8b82012b78 |
| SporosX1.stage1_final_target | k1 | 34424 | 34561 | 1209.79 | #[propext, Classical.choice, Quot.sound] | 3df7f1c46d79e57c3d83df8ef14f567cbe0ca1cb8841add82dba2a8b82012b78 |
| SporosX1.stage1_final_exit2_target | k1 | 34424 | 34561 | 1209.79 | #[propext, Classical.choice, Quot.sound] | 3df7f1c46d79e57c3d83df8ef14f567cbe0ca1cb8841add82dba2a8b82012b78 |
| SporosX1.stage1_oracle_exists_target | k3 | 34424 | 34561 | 1446.6 | #[propext, Classical.choice, Quot.sound] | 3df7f1c46d79e57c3d83df8ef14f567cbe0ca1cb8841add82dba2a8b82012b78 |
| SporosX1.stage1_final_target | k3 | 34424 | 34561 | 1446.6 | #[propext, Classical.choice, Quot.sound] | 3df7f1c46d79e57c3d83df8ef14f567cbe0ca1cb8841add82dba2a8b82012b78 |
| SporosX1.stage1_final_exit2_target | k3 | 34424 | 34561 | 1446.6 | #[propext, Classical.choice, Quot.sound] | 3df7f1c46d79e57c3d83df8ef14f567cbe0ca1cb8841add82dba2a8b82012b78 |
| Sporos.Labels.labels_sound | k1 | 34387 | 34569 | 8.11 | #[propext, Classical.choice, Quot.sound] | b7995b512a02ea0f7b4540769cb87ef701f3a0a559f1e8d6cda9b982a54244f8 |
| Sporos.Labels.measured_sound | k1 | 34387 | 34569 | 8.11 | #[propext, Classical.choice, Quot.sound] | b7995b512a02ea0f7b4540769cb87ef701f3a0a559f1e8d6cda9b982a54244f8 |
| Sporos.Labels.labels_sound | k3 | 34387 | 34569 | 4.96 | #[propext, Classical.choice, Quot.sound] | b7995b512a02ea0f7b4540769cb87ef701f3a0a559f1e8d6cda9b982a54244f8 |
| Sporos.Labels.measured_sound | k3 | 34387 | 34569 | 4.96 | #[propext, Classical.choice, Quot.sound] | b7995b512a02ea0f7b4540769cb87ef701f3a0a559f1e8d6cda9b982a54244f8 |
| Sporos.Labels.labels_sound | k2 | 34539 | 34541 | 1.68 | [Classical.choice, Quot.sound, propext] | b7bf551f0ea91615ba47efbadf10bc33e238fa906e92110b9938574e4bc808a5 |
| Sporos.Labels.measured_sound | k2 | 34543 | 34545 | 1.71 | [Classical.choice, Quot.sound, propext] | 56d03761a14b3bf67c135728bd57e1da03dc21df53bf8eb20c79906eba0b69a5 |
| SporosX1.stage1_oracle_exists_target | k2 | 34547 | 34549 | 185.51 | [Classical.choice, Quot.sound, propext] | b0939d73939ae3c352ffd04b42276fb38e5e4ce86dfdf9715e1aed2227f007e8 |
| SporosX1.stage1_final_target | k2 | 34551 | 34553 | 666.61 | [Classical.choice, Quot.sound, propext] | b7b80c0805d8f58be6167b8ec15588ccc4cbf896d80b192594221e97f9c3246c |
| SporosX1.stage1_final_exit2_target | k2 | 34555 | 34557 | 210.23 | [Classical.choice, Quot.sound, propext] | 512ea9b7dcecafd4c6c4888708717779ac0dba93b3b8f1c93d4da8775d7875ca |

## Prediction results

**P1.1, falsified.** On export 34385 nanoda stops at the partial definition Sporos.Chain._unsafe_rec, while k1 and k3 skip partial and unsafe entries. A zero return from either replay driver documents its supported subset. The two target proofs in export 34387 have a 2,890-declaration closure on which all three return zero.

**P1.2.** 5/5 named targets have exactly the predicted set in the serialized graph and successful three-kernel replay on a containing stream. The supplemental post-replay queries and single-root nanoda measurements agree for 5/5 targets. Held.

**P1.3, mixed across measured scopes.** Whole-corpus ratios require successful runs on identical scope. Ratios below use matching export, worker count and node, include parsing, and exclude elaboration. The two-label closure and Omega fall outside the predicted intervals. The combined Stage-1 target closure falls inside both.

| Export | k2/k1 | k3/k1 | Joint interval |
|---|---|---|---|
| 34387 | 0.349 | 1.044 | outside |
| 34393 | 0.459 | 1.195 | outside |
| 34416 | 0.795 | 1.244 | inside |
| 34420 | 1.117 | 1.219 | inside |
| 34424 | 0.576 | 1.202 | inside |
| 34515 | 0.350 | 1.223 | outside |
| 34668 | 0.665 | 1.253 | inside |

**P1.4.** Held for the observed stock checks. There are 68 stock replay records with a GNU-time high-water mark, including 56 successful replays. The observed maximum is 4,967,592 KiB (k3, job 34574). The ceiling is 100,663,296 KiB. A rejection measures the peak up to that rejection. Whole-corpus peak memory remains unestablished where replay could not finish.

**P1.5.** The specified wall-limit event was observed on the SeedA auxiliary in a follow-up with increased fuel and a 12 GiB allocation. The fuel change was chosen after the default-fuel arm stopped. Global toggle on the stream for X86Min.SeedA.iter_false_none: enabled rc 0 in 37.02 s, disabled rc 1 in 2.32 s. The global disabled run failed first at a prerequisite. The k3 variant disables reduceNat, retaining literal parsing and constructor fallback. Both variants identify the active declaration and use the same cutoff. The stock nanoda nat_extension=false switch rejects literal input during parsing.

The declaration-specific control keeps acceleration on for prerequisites. A 1,800 s alarm starts only when the kernel enters X86Min.SeedA.iter_false_none. Job 34449 returned 0 with acceleration and 0 with acceleration disabled. This declaration-specific comparison did not observe the predicted timeout. A kernel rejection, recursion limit, signal, or prerequisite timeout alone is insufficient to confirm P1.5.

The parent delegates the computation to `X86Min.SeedA.iter_false_none._proof_1_1`. Job 34497 selected that auxiliary. Enabled replay spent 34638 ms inside it. Disabled replay exited 1 after 5.29 s for the entire stream. The checker reported `uncaught exception: at X86Min.SeedA.iter_false_none._proof_1_1: (kernel) deterministic timeout`. This establishes a requirement under k3’s default deterministic fuel.

Exploratory paired job 34534 raised whnf, whnfEager, lazyDelta and etaExpand fuel to 10¹⁰ in both arms, preserving the recursion-depth limit and the 1,800 s declaration alarm. Enabled rc 0, 36.69 s. Disabled rc 124, 1800.4 s. Under this fuel configuration the disabled auxiliary reached the wall cutoff.

## Most expensive project declarations

Times are supplemental wall measurements around a single kernel declaration call, in ms. k1 and k3 submit a mutual block together. Nanoda uses one worker in IndexMap insertion order. A one-to-one ordinal join against the export is required. For the same owner and name, primary export measurements take precedence over logical supplements and scoped pilots. The rankings cover completed calls, including any prefix observed before a failed arm stopped. Per-declaration memory is not measured. Whole-process MaxRSS is above.

| Rank | k1 declaration / ms / job | k2 declaration / ms / job | k3 declaration / ms / job |
|---|---|---|---|
| 1 | `X86Min.SeedA.iter_false_1._proof_1_1` / 36878.359 / 34576 | `X86Min.SeedA.iter_false_5._proof_1_1` / 37447.033 / 34582 | `X86Min.SeedA.iter_false_15._proof_1_1` / 44101.076 / 34576 |
| 2 | `X86Min.SeedA.iter_false_0._proof_1_1` / 36782.232 / 34576 | `X86Min.SeedA.iter_false_4._proof_1_1` / 37231.572 / 34582 | `X86Min.SeedA.iter_false_7._proof_1_1` / 43640.035 / 34576 |
| 3 | `X86Min.SeedA.iter_false_15._proof_1_1` / 36736.666 / 34576 | `X86Min.SeedA.iter_false_3._proof_1_1` / 37219.383 / 34582 | `X86Min.SeedA.iter_false_9._proof_1_1` / 43511.969 / 34576 |
| 4 | `X86Min.SeedA.iter_false_2._proof_1_1` / 36439.843 / 34576 | `X86Min.SeedA.iter_false_13._proof_1_1` / 37165.029 / 34582 | `X86Min.SeedA.iter_false_6._proof_1_1` / 43494.353 / 34576 |
| 5 | `X86Min.SeedA.iter_false_9._proof_1_1` / 36399.250 / 34576 | `X86Min.SeedA.iter_false_6._proof_1_1` / 37156.534 / 34582 | `X86Min.SeedA.iter_false_14._proof_1_1` / 43449.999 / 34576 |
| 6 | `X86Min.SeedA.iter_false_12._proof_1_1` / 36393.094 / 34576 | `X86Min.SeedA.iter_false_15._proof_1_1` / 37144.338 / 34582 | `X86Min.SeedA.iter_false_8._proof_1_1` / 43195.373 / 34576 |
| 7 | `X86Min.SeedA.iter_false_7._proof_1_1` / 36389.926 / 34576 | `X86Min.SeedA.iter_false_2._proof_1_1` / 37134.624 / 34582 | `X86Min.SeedA.iter_false_3._proof_1_1` / 43151.914 / 34576 |
| 8 | `X86Min.SeedA.iter_false_14._proof_1_1` / 36380.650 / 34576 | `X86Min.SeedA.iter_false_8._proof_1_1` / 37102.011 / 34582 | `X86Min.SeedA.iter_false_10._proof_1_1` / 43046.782 / 34576 |
| 9 | `X86Min.SeedA.iter_false_8._proof_1_1` / 36377.414 / 34576 | `X86Min.SeedA.iter_false_7._proof_1_1` / 37063.367 / 34582 | `X86Min.SeedA.iter_false_1._proof_1_1` / 43032.101 / 34576 |
| 10 | `X86Min.SeedA.iter_false_11._proof_1_1` / 36263.979 / 34576 | `X86Min.SeedA.iter_false_0._proof_1_1` / 37051.114 / 34582 | `X86Min.SeedA.iter_false_5._proof_1_1` / 42925.388 / 34576 |
| 11 | `X86Min.SeedA.iter_false_5._proof_1_1` / 36156.104 / 34576 | `X86Min.SeedA.iter_false_1._proof_1_1` / 37009.887 / 34582 | `X86Min.SeedA.iter_false_0._proof_1_1` / 42897.804 / 34576 |
| 12 | `X86Min.SeedA.iter_false_6._proof_1_1` / 36155.391 / 34576 | `X86Min.SeedA.iter_false_10._proof_1_1` / 36957.000 / 34582 | `X86Min.SeedA.iter_false_12._proof_1_1` / 42894.467 / 34576 |
| 13 | `X86Min.SeedA.iter_false_10._proof_1_1` / 36083.417 / 34576 | `X86Min.SeedA.iter_false_14._proof_1_1` / 36933.320 / 34582 | `X86Min.SeedA.iter_false_none._proof_1_1` / 42887.521 / 34576 |
| 14 | `X86Min.SeedA.iter_false_4._proof_1_1` / 35989.788 / 34576 | `X86Min.SeedA.iter_false_11._proof_1_1` / 36776.507 / 34582 | `X86Min.SeedA.iter_false_2._proof_1_1` / 42861.955 / 34576 |
| 15 | `X86Min.SeedA.iter_false_none._proof_1_1` / 35372.697 / 34576 | `X86Min.SeedA.iter_false_9._proof_1_1` / 36767.535 / 34582 | `X86Min.SeedA.iter_false_11._proof_1_1` / 42816.576 / 34576 |
| 16 | `X86Min.SeedA.iter_false_3._proof_1_1` / 35240.638 / 34576 | `X86Min.SeedA.iter_false_12._proof_1_1` / 36638.950 / 34582 | `X86Min.SeedA.iter_false_4._proof_1_1` / 42189.567 / 34576 |
| 17 | `X86Min.SeedB.iter_2_4._proof_1_1` / 34987.598 / 34576 | `X86Min.SeedB.iter_2_9._proof_1_1` / 35456.653 / 34582 | `X86Min.SeedA.iter_false_13._proof_1_1` / 42113.931 / 34576 |
| 18 | `X86Min.SeedB.iter_2_28._proof_1_1` / 34965.153 / 34576 | `X86Min.SeedB.iter_2_17._proof_1_1` / 35451.232 / 34582 | `X86Min.SeedB.iter_2_6._proof_1_1` / 41171.561 / 34576 |
| 19 | `X86Min.SeedA.iter_false_13._proof_1_1` / 34902.506 / 34576 | `X86Min.SeedB.iter_2_7._proof_1_1` / 35422.462 / 34582 | `X86Min.SeedB.iter_2_20._proof_1_1` / 41166.523 / 34576 |
| 20 | `X86Min.SeedB.iter_2_25._proof_1_1` / 34805.875 / 34576 | `X86Min.SeedB.iter_2_10._proof_1_1` / 35422.190 / 34582 | `X86Min.SeedB.iter_2_10._proof_1_1` / 41129.922 / 34576 |

## Anomalies and limits

Merged root export 34397 stopped before producing a stream. `uncaught exception: import Bootstrap.SporosCheckDiff failed, environment already contains 'main' from Sporos.Examples`.

Merged root export 34412 stopped before producing a stream. `uncaught exception: import Bootstrap.SporosCheckDiff failed, environment already contains 'main' from Sporos.Examples`.

Merged lean4 export 34401 retained the shared theorem names once each. Audit 34459 reports `TOTAL unique=21301 inventory=21301 missingOwners=5 extra=0`. The independently audited primary groups retain both owners.

Export 34385, job 34406, k2 rc 2. First unsupported declaration `Sporos.Chain._unsafe_rec` in export order. `unsafe and partial definitions not supported; found Partial`.

Export 34401, job 34403, k2 rc 2. First unsupported declaration `Det.evalList._unsafe_rec` in export order. `unsafe and partial definitions not supported; found Partial`.

Export 34503, job 34505, k2 rc 2. First unsupported declaration `Det.evalList._unsafe_rec` in export order. `unsafe and partial definitions not supported; found Partial`.

Export 34572, job 34574, k2 rc 2. First unsupported declaration `AArch64Env.freeSlot._unsafe_rec` in export order. `unsafe and partial definitions not supported; found Partial`.

Export 34584, job 34586, k2 rc 2. First unsupported declaration `SporosCheckBin.growCountAux._unsafe_rec` in export order. `unsafe and partial definitions not supported; found Partial`.

Export 34596, job 34598, k2 rc 2. First unsupported declaration `Sporos.stepsOk._unsafe_rec` in export order. `unsafe and partial definitions not supported; found Partial`.

Export 34608, job 34610, k2 rc 2. First unsupported declaration `SporosX1.CodeSeq._unsafe_rec` in export order. `unsafe and partial definitions not supported; found Partial`.

Export 34620, job 34622, k2 rc 2. First unsupported declaration `Sporos.runAll._unsafe_rec` in export order. `unsafe and partial definitions not supported; found Partial`.

Export 34632, job 34634, k2 rc 2. First unsupported declaration `X86Bridge.leBytesLt256._unsafe_rec` in export order. `unsafe and partial definitions not supported; found Partial`.

Export 34644, job 34646, k2 rc 2. First unsupported declaration `SporosCheckFlat.annsOK._unsafe_rec` in export order. `unsafe and partial definitions not supported; found Partial`.

Export 34680, job 34682, k2 rc 2. First unsupported declaration `SporosX1.LenLay._unsafe_rec` in export order. `unsafe and partial definitions not supported; found Partial`.

Export 34692, job 34694, k2 rc 2. First unsupported declaration `SporosVmCore.takeQwords._unsafe_rec` in export order. `unsafe and partial definitions not supported; found Partial`.

Observer job 34431 initially failed to open the optional nanoda pretty-printer destination, and its ops binary was still being built. Those exit codes describe setup. Subsequent observer results are listed separately in evidence/observers.txt.

Checked-environment pilot 34559 used a frontend lookup that could not see replayed constants. Job 34569 queried the kernel environment directly and returned the axiom sets for both label theorems.

## NOT ESTABLISHED

- A declaration inventory or kernel result for the 15 failed registered targets. A three-way timing ratio for the entire pinned corpus is therefore unavailable.
- Complete three-kernel type checking of unsafe and partial entries. The primary replays demonstrate the difference in tool support.
- Peak RSS per declaration. Memory samples cover entire processes or Slurm steps.
- Intrinsic necessity of literal operations for every declaration. The profile measures syntax, checker paths and the specified paired intervention.
- The truth of the admitted project axioms or native compiler certificates. The closure measurements identify assumptions.

The baseline refers to the supplied stage-1 elaboration measurement of approximately 39 minutes and 45 GiB. A full package or a two-theorem closure has a different denominator.

All artifacts are local to this worktree or p1-codex on CephFS.
