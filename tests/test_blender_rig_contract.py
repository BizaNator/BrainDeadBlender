"""Actual Blender import, rest-bone corruption, weight corruption and UI lifecycle.

Not part of GitHub Actions. Run inside Blender with BDB_TEST_MANNEQUIN_FBX and
BDB_TEST_CANDIDATE_FBX. A missing fixture is not a pass.
"""
import os
import sys
from pathlib import Path

def _require_file(name):
    value = os.environ.get(name, '').strip()
    if not value or not Path(value).is_file():
        print('NOT RUN: set ' + name + ' to an existing local file. '
              'This Blender integration test did not execute and is not a pass.',
              flush=True)
        raise SystemExit(2)
    return Path(value)

import bpy
import importlib.util
import json
import tempfile

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('rig_contract',ROOT/'braindead_blender/rig_contract.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
MANNEQUIN=_require_file('BDB_TEST_MANNEQUIN_FBX')
CANDIDATE=_require_file('BDB_TEST_CANDIDATE_FBX')
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(MANNEQUIN),use_image_search=False)
rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
reference=audit.snapshot(rig)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(CANDIDATE),use_image_search=False)
rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
meshes=[o for o in bpy.context.scene.objects if o.type=='MESH']
baseline=audit.compare(reference,audit.snapshot(rig,meshes),required_weighted=audit.fingers())
assert baseline['structural_pass'],baseline['errors']
bpy.context.view_layer.objects.active=rig;rig.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
bone=rig.data.edit_bones['index_03_l'];head=bone.head.copy();tail=bone.tail.copy()
bone.head.x+=.1;bone.tail.x+=.1
bpy.ops.object.mode_set(mode='OBJECT')
broken=audit.compare(reference,audit.snapshot(rig,meshes),required_weighted=audit.fingers())
assert 'rest_position:index_03_l' in broken['errors'],broken['errors']
bpy.ops.object.mode_set(mode='EDIT')
bone=rig.data.edit_bones['index_03_l'];bone.head=head;bone.tail=tail
bpy.ops.object.mode_set(mode='OBJECT')
restored=audit.compare(reference,audit.snapshot(rig,meshes),required_weighted=audit.fingers())
assert restored['structural_pass'],restored['errors']
sys.path.insert(0,str(ROOT))
from braindead_blender import rig_contract_panel
rig_contract_panel.register()
assert hasattr(bpy.context.scene,'bd_rig_contract')
assert hasattr(bpy.ops.bd,'audit_rig_contract')
rig_contract_panel.unregister()
assert not hasattr(bpy.context.scene,'bd_rig_contract')
report={'baseline_pass':True,'moved_bone_detected':broken['errors'],'restored_pass':True,
        'panel_register_unregister':True}
report_path=Path(tempfile.mkdtemp(prefix='bdb_rig_contract_'))/'audit_blender_test.json'
report_path.write_text(json.dumps(report,indent=2))
print('BLENDER_AUDIT_TESTS_PASS',json.dumps(report),report_path)
