---
name: braindead-blender
description: Operate the BrainDead Blender add-on for mesh processing, vertex colors, masks, Face Base, AutoRig, and native Fortnite skeleton conversion. Use when the task is in the BrainDeadBlender repository or in an installed copy of the add-on.
---

# BrainDead Blender

Do the work from the current repository files. This skill is a map. Panels, export behavior, and the Fortnite skeleton rules live in the repo and can change. Read those files before converting, exporting, or baking.

Repository: https://github.com/BizaNator/BrainDeadBlender

## Find this skill

- Git checkout: `skills/braindead-blender/SKILL.md`
- Installed add-on: `skills/braindead-blender/SKILL.md` beside `blender_manifest.toml`

The GitHub Actions zip packs only `braindead_blender/`. `README.md`, `docs/`, and `skills/native-fortnite-pipeline/` stay in the git repository. When a checkout is available, read those files. When only the installed add-on is available, open the same paths on GitHub at `main`. The copy inside the zip is this map, so Install from Disk still has it. It does not replace the README or the docs.

## Install

Blender 5.0. The manifest also allows 4.2 and newer.

1. Download `braindead_blender-<version>.zip` from [GitHub Releases](https://github.com/BizaNator/BrainDeadBlender/releases). `<version>` is the `version` field in `braindead_blender/blender_manifest.toml` for that release.
2. In Blender: **Edit > Preferences > Add-ons > Install from Disk**, and select the zip. The zip root is the extension. Leave `blender_manifest.toml` at the top of the archive.
3. Enable **BrainDead Blender Tools**.

A GitHub Release is published when a `v*` tag is pushed. A local zip built from `braindead_blender/` installs the same way. The sidebar is the 3D Viewport `N` panel, category **BrainDead**.

## What the add-on does

Read `README.md` for the mesh, color, and mask workflows. The panels defined in code are:

**BrainDead Tools** (`BD_PT_main`) shows the active mesh or armature counts and **Mesh Stats** (`braindead.mesh_stats`). Its child panels are:

- **Decimation** — planar, collapse, full decimate, mark sharp edges
- **Remesh** — sharp, voxel, quadriflow (`braindead.remesh`)
- **Cleanup** — holes, internal faces, manifold, n-gons, loose geometry
- **Normals** — fix and verify
- **Vertex Colors** — transfer, bake, paint, solidify, smooth, domain convert
- **UEFN Pipeline** — `braindead.uefn_setup_project`, `braindead.uefn_convert`, `braindead.uefn_modular_body`, `braindead.uefn_segmentation`, `braindead.uefn_export`, plus hierarchy and bone-axis utilities
- **Texture Project** — `braindead.texture_project`
- **Mask Colors** — analyze, auto, manual, and material mask
- **Face Base Pipeline** — setup, auto, finish, full pipeline, parts library, morph layers, merge and split, rig test, symmetrize, fit eyes, edge-mask bake, and FBX re-export

Also in the same sidebar, not nested under BrainDead Tools:

- **BD AutoRig** — `braindead.autorig_mesh`, `braindead.install_local_autorig`, `braindead.run_full_uefn_pipeline`, `braindead.conform_mesh_to_uefn`, `braindead.transfer_to_uefn`, `braindead.set_rest_pose`, `braindead.export_uefn_fbx`
- **Skeleton Contract** — `bd.audit_rig_contract` writes `BDB_Rig_Contract.json` and does not modify the rig
- **Fortnite Skeleton Target** — `bd.load_target_reference`, `bd.convert_target_copy`

Face Base operators load scripts from `STUDIO_PIPELINE_DIR`, or from `scripts/face_base_pipeline/` beside the add-on package. That directory ships with a README and no pipeline scripts. If the scripts are absent, the operator reports the directory it checked. Set `STUDIO_PIPELINE_DIR`, or place the scripts, before running Face Base.

## Paths that are not built in

No reference directory is compiled into the add-on. Set the value before the step that needs it. An empty value is an error from that operator.

| Need | Panel field | Environment variable |
|---|---|---|
| Native Device, Native Player, or Fab reference manifest | Fortnite Skeleton Target and AutoRig reference fields | `BDB_SKELETON_REFERENCE` |
| ComfyUI server when AutoRig backend is Custom | AutoRig URL | `BDB_COMFY_URL` |
| UEFN mannequin donor `.blend` when Source has no donor | AutoRig Donor | `BDB_DONOR_BLEND` |
| Fab or custom rest-pose FBX | AutoRig Reference FBX | `BDB_POSE_REFERENCE_FBX` |
| Face Base eye-fit discovery root | Eye Calibration Char root | `BDB_CHARACTERS_ROOT` |
| Face Base pipeline scripts | — | `STUDIO_PIPELINE_DIR` |
| Animation bake job | — | `BDB_ANIMATION_JOB` |

`braindead_blender/reference_paths.py` reads `manifest_path`, then `BDB_SKELETON_REFERENCE`, then `reference_root/skeleton_reference_v1.json` when that file is already in the directory passed as `reference_root`. It checks schema `1.0.0`, one `authoring_derivatives` row per profile, and the SHA256 of each file. It does not create an FBX path. With no manifest, the Blender path fields stay empty and the rest of the add-on still loads.

AutoRig **Local (managed venv)** needs no server. **Local ComfyUI** uses `http://127.0.0.1:8188`. **Custom URL** uses the URL field and stops with an error when that URL is empty.

## Fortnite skeleton rules

Follow the current wording in these repository-root files. Do not keep a second copy of the rules here:

- `README.md` section **UEFN skeletons** (PlayerBasics names, rest pose, and do not overwrite a Fortnite skeleton) — https://github.com/BizaNator/BrainDeadBlender/blob/main/README.md
- `docs/skeleton-contract.md` — https://github.com/BizaNator/BrainDeadBlender/blob/main/docs/skeleton-contract.md
- `docs/native-device-target.md` — https://github.com/BizaNator/BrainDeadBlender/blob/main/docs/native-device-target.md
- `docs/native-device-animation-bake.md` — https://github.com/BizaNator/BrainDeadBlender/blob/main/docs/native-device-animation-bake.md
- `skills/native-fortnite-pipeline/SKILL.md` and its `references/` — https://github.com/BizaNator/BrainDeadBlender/blob/main/skills/native-fortnite-pipeline/SKILL.md

Recorded Character-device and player package paths stay the ones already written in those files and in `braindead_blender/target_conversion.py` (`PROFILES`). Open the PlayerBasics asset and read its object path. Do not invent a `/Game` path for Medium Base Skeleton or `FN_Medium_Base`. Do not invent a height, pose angles, or a full bone list.

Native **Set Rest Pose** and **Convert Copy to Target** create a copy. They do not regenerate weights. The Skeleton Contract audit does not rename bones, change a rest pose, transfer weights, or export. Animation rebaking is `scripts/utils/native_device_animation_batch.py`, separate from the character conversion buttons.
