# L11 station B1 receipt — native NIfTI-1/2 reader/writer, typed header units

Date: 2026-12-29. Base: origin/main ffccb07433. Station: line 11, B1
"Leitor/escritor NIfTI-1/2 nativo com unidades do cabeçalho tipadas
(TR em s, voxel em mm, qform/sform)" — specified 2026-12-08, not started.

## What landed

`stdlib/fmri/nifti.sio` grew a volume layer beside the unchanged bounded
fixture layer (every previous public signature kept):

- Full header parse, both versions, both endiannesses (pixdim, scl, xyzt_units, quaternion, qoffset, srow).
  - The pre-existing parser discarded pixdim and the loader hardcoded
    dx=dy=dz=2.0, tr=1.0, identity xform. That was the first fix.
- Typed units: `NiftiSpaceUnit`/`NiftiTimeUnit` decode xyzt_units; spacing is
  reported in mm and TR in s (msec/µsec scaled, Hz reciprocated, ppm and
  rad/s report NaN TR — they are not durations). Unknown units stay visible
  in the type; the stored value is reported, not silently assumed. Values
  are additionally exposed through compile-time units: `nifti_volume_tr ->
  s`, `nifti_volume_voxel_size -> (mm, mm, mm)`. Misuse is refused with
  E041 (`tests/compile-fail/fmri_nifti_tr_as_voxel_mm.sio`).
- Multi-datatype decode to f64 (2, 4, 8, 16, 64, 256, 512, 768, 1024, 1280)
  with the NIfTI scaling rule (integer types only; slope 0 or NaN means no
  scaling). `NiftiVolume` carries the payload in a budgeted NumericBuffer;
  refusals travel in its `status` field (a `Result<NiftiVolume, _>` pattern
  is refused by the backend under the KL-20 payload rule).
- Affines: qform via the nifti1.h quaternion method with qfac from
  pixdim[0], sform from rows, precedence sform > qform > pixdim diagonal.
  An sform coded present with all-zero rows counts as unset — the repo's
  tiny fixtures do exactly this, and so do real-world files. This heuristic
  is a founder-visible choice, not spec text.
- Writer: little-endian NIfTI-1/2, datatypes 2/4/16/64, units normalized to
  mm/s, affine in the sform (and qform when a positive diagonal), 8 MiB
  bounded output buffer; larger volumes get UnsupportedFeature.

## Evidence

- `tests/stdlib/fmri/test_b1_nifti.sio`: 60+ checks — B1_NIFTI_OK.
- C++23 twin `tests/stdlib/fmri/twins/b1_nifti_twin.cpp` (independent parse):
  TWIN_OK on all 5 fixtures (2 manifest tiny slices + 3 twin-generated:
  scaled int16 sform, rotated qform with negative qfac, big-endian float32
  NIfTI-2 in meters). Voxels compared bit for bit, affine/spacing ≤ 1e-12.
  A one-byte sabotage of the Sounio dump is refused.
- Gate `scripts/ci/fmri_b1_nifti_gate.sh` green end to end
  (FMRI_B1_NIFTI_GATE_PASS); registered in ci.yml beside the A1/A2 gates.
- nibabel 5.5.0 corroboration (oracle role per the station spec): fixtures
  and all three Sounio-written round-trip files load with matching data,
  zooms, units and affines. One apparent mismatch was the check script's
  wrong expectation — nibabel `get_zooms()` reports in the file's declared
  unit (0.002 meter), which is the 2 mm Sounio reports.
- No regression: `tests/stdlib/fmri/test_pipeline_real_e2e.sio` still
  prints `SCIENCE_FMRI_OK`.
- Lint: new files clean except the repo-wide `[no_semicolons]` false
  positive on array-repeat syntax (`[0; N]`), same class as the 24
  pre-existing reports in this file at HEAD.

## Compiler defects found on the way (not fixed here; out of B1 scope)

1. **Nested-array f64 load bitcasts in expression context** (Madaros
   v0.80.0). For `vol.affine: [[f64; 4]; 4]` holding exactly 2.0 at [0][0]:
   `vol.affine[0][0] - 2.0` evaluates to 4611686018427387904.0 (the i64 bit
   pattern of 2.0, converted), and `== 2.0` is false, while the same element
   passed as a call argument or returned from a helper is exact (bits
   identical). 1-D array fields are unaffected. B1 routes every nested read
   through `nifti_volume_affine_at` / `nifti_xform_at`; the legacy
   `voxel_to_world` had the same latent exposure and was routed too.
   Minimal reproducer: load any 2.0-diagonal fixture via
   `nifti_load_volume`, compare `vol.affine[0][0] == 2.0` (false) against
   `f64_to_bits(vol.affine[0][0]) == f64_to_bits(2.0)` (true). Suggested
   backlog entry for the Madaros lowering of nested-array element loads in
   arithmetic/comparison position.
2. **`str_len` is NUL-terminated on `read_file` payloads** (returns 2 for a
   NIfTI-1 file: bytes 5C 01 00…). The pre-existing
   `nifti_read_file_buffer_into` truncated every binary load on this guard;
   it was never exercised by its test, which only parsed synthetic buffers.
   Fixed in this change (file_size is the byte count; indexing reaches all
   bytes). Worth a guide note: binary `read_file` consumers must not bound
   by `str_len`.

## Bounds kept deliberately

Single-file `.nii` only (`ni1` pairs refused by the volume loader); no gzip;
writer cap 8 MiB total file; uint64 decode exists but is exempt from the
bitwise twin claim above 2^53 (two legitimate roundings) and has no fixture.
