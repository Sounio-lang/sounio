Native BOLD→T1 boundary-based registration (line 11, station B5):
`stdlib/fmri/surface_geom` reads triangular FreeSurfer binary surfaces
and computes area-weighted vertex normals, and `stdlib/fmri/bbr`
estimates the rigid surface→EPI alignment that maximizes the mean
intensity contrast across the gray/white boundary (Greve & Fischl),
with a scorer for external transforms. Vertices are expected in the
EPI voxel-mm frame after an initial alignment; on the gate's synthetic
(10242-vertex boundary, 3 mm voxels) recovery measures 0.07 mm /
0.03 rad against the planted rigid, which is the sampled cost's own
discretization floor.
