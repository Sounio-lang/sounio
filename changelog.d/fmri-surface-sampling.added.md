Native volume→surface sampling in `stdlib/fmri/surface_sample`
(line 11, station B6): ribbon sampling along white→pial segments
under a B5 alignment (mri_vol2surf projfrac-avg scheme) and
spherical barycentric resampling from a native sphere to a target
sphere such as fsaverage5 (mri_surf2surf). Output uses the
vertex-major surface layout, so the full preprocessing chain now
reaches the existing surface analysis without fMRIPrep. One
accounting detail: targets that fall in the micro-gaps between
adjacent triangles' projection prisms take the least-outside face's
clamped weights and are counted separately as `clamped`.
