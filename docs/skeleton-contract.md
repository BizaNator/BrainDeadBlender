# Skeleton Contract audit

BrainDead sidebar > Skeleton Contract. Import the original reference and your candidate into the same scene with their original transforms. Select the two armatures in the panel and run **Audit Skeleton and Skin**. The report appears in the Text Editor as `BDB_Rig_Contract.json`. Turn off the finger requirement when checking a part without both hands.

This audit reads bone names, parents and world rest matrices, checks physical scale and orientation, and inspects actual weights, geometry, UVs, materials and morph deltas. It never renames bones, changes a rest pose, transfers weights or exports. A structural pass does not establish animation quality or successful Unreal playback.

Position tolerance is 0.02 mm, axis tolerance 0.02 degrees, relative scale tolerance 0.00002, and maximum eight skin influences. These tolerances permit measured Blender FBX round-trip rounding; they are not a substitute for checking the target engine.

CPU CLI example (run from this repository):

```bash
CUDA_VISIBLE_DEVICES='' blender --background --factory-startup --disable-autoexec --threads 4 --python-exit-code 1 --python scripts/utils/audit_rig_contract.py -- --reference original.fbx --target candidate.fbx --output audit.json --require-fingers --require-morph BodyMass
python3 tests/test_rig_contract.py
```

`rig_contract.snapshot(armature, meshes)` and `rig_contract.compare(reference, target)` are reusable by pipeline scripts. The comparison layer has no Blender dependency. Default CLI import/export analysis clears only its disposable background scene. Keep the reference FBX untouched.

Developed and exercised on the fresh codex male base, using the owner's Epic UEFN mannequin file. Negative controls move a rest bone and remove real finger weights; passing bone counts alone cannot hide either defect.

## Fortnite reference named in the Content Browser

In UEFN these assets are under the Content Browser path **All > Fortnite > Characters > PlayerBasics** (`/All/Fortnite/Characters/PlayerBasics`). **M Medium Base** is the skeletal mesh. **Medium Base Skeleton** is the skeleton. The same folder also shows **F Medium Base** (Skeletal Mesh), **FN Mannequin** (Skeletal Mesh), and **FN Mannequin Skeleton** (Skeleton). Open the PlayerBasics asset and read its object path. Do not invent a `/Game` package path for Medium Base Skeleton or `FN_Medium_Base`. The device and player package paths already recorded in [native-device-target.md](native-device-target.md) stay as written there.

The 88-bone skeleton is the Character device. The 280-bone skeleton is the player skeleton. Compatibility of the 280-bone player skeleton with the 88-bone Character device means the player skeleton keeps the 88-bone chain and adds bones for the player and for facial animation. It does not mean the rest poses can differ. Same names with a different rest pose still need a bake or retarget. The Fab versus Device arm-collapse measurement in [native-device-animation-bake.md](native-device-animation-bake.md) stays.

Never overwrite a Fortnite skeleton asset, and never copy one into the project under Fortnite's asset name. Extra bones are allowed only when every native bone keeps its name, parent, and rest transform. This audit reads that match. It does not state a height, pose angles, or a full bone list, and it does not prove engine playback.
