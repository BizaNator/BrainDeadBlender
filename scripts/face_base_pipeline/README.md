# face_base_pipeline/ — bring your own scripts

This directory is intentionally empty in the public BrainDeadBlender repo. The
addon's Face Base Pipeline panel expects pipeline scripts to live here (or at a
path pointed to by the `STUDIO_PIPELINE_DIR` environment variable).

Place pipeline scripts here, or set `STUDIO_PIPELINE_DIR` to the directory that
contains them. Those scripts are not shipped in this repository.

Scripts the panel expects:
- `face_base_apply.py` — orchestrator with a `main(config_override=...)` entrypoint
- `calibrate_faceplate_uv.py` — provides `bake_edge_mask`, `beautify_faces`, `fit_canonical_eyes`, `calibrate_full`, etc.
- `build_faceplate_albedo.py` — atlas builder
- `donor_registry.py` — central object-name registry
- Plus various helpers the orchestrator imports

If your scripts have a different shape, replace the operator wrappers in
`braindead_blender/__init__.py` accordingly.
