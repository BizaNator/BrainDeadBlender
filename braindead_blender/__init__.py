"""
BrainDead Blender Tools - by BiloxiStudios Inc

Comprehensive mesh processing and character pipeline tools for Blender.

Features:
- UEFN Character Pipeline (Mixamo → UEFN Manny skeleton)
- Mesh decimation with color preservation
- Vertex color operations (bake, transfer, project, masks)
- Mesh cleanup and repair
- Remeshing (voxel, sharp, quadriflow)

Compatible with Blender 4.2+ extension system.
"""

bl_info = {
    "name": "BrainDead Blender Tools",
    "author": "BiloxiStudios Inc",
    "version": (1, 3, 1),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > BrainDead",
    "description": "Mesh processing and character pipeline tools",
    "category": "Mesh",
}

import os

import bpy
from bpy.props import (
    IntProperty, FloatProperty, BoolProperty, EnumProperty,
    StringProperty, PointerProperty, CollectionProperty, FloatVectorProperty
)
from bpy.types import PropertyGroup, Panel, Operator

# Import mesh operations
from . import mesh_ops
from .mesh_ops import utils, colors, remesh, cleanup, normals, decimate, masks
from . import autorig as _bd_autorig_mod
from . import rig_contract_panel as _bd_rig_contract_mod


# ============================================================================
# PROPERTY GROUPS - Configuration exposed in UI
# ============================================================================

class BD_DecimateSettings(PropertyGroup):
    """Decimation settings"""
    target_faces: IntProperty(
        name="Target Faces",
        description="Target face count after decimation",
        default=5000,
        min=100,
        max=1000000
    )
    planar_angle: FloatProperty(
        name="Planar Angle",
        description="Angle threshold for merging coplanar faces (degrees)",
        default=7.0,
        min=0.0,
        max=45.0,
        subtype='ANGLE'
    )
    sharp_angle: FloatProperty(
        name="Sharp Angle",
        description="Angle threshold for marking sharp edges (degrees)",
        default=14.0,
        min=0.0,
        max=180.0,
        subtype='ANGLE'
    )
    preserve_boundaries: BoolProperty(
        name="Preserve Boundaries",
        description="Preserve mesh boundary edges during decimation",
        default=True
    )


class BD_RemeshSettings(PropertyGroup):
    """Remesh settings"""
    mode: EnumProperty(
        name="Mode",
        items=[
            ('NONE', "None", "Skip remesh"),
            ('SHARP', "Sharp", "Octree remesh - preserves thin geometry (recommended)"),
            ('VOXEL', "Voxel", "Voxel remesh - watertight but destroys thin geo"),
            ('VOXEL_HIGH', "Voxel High", "High-res voxel then decimate"),
            ('QUAD', "Quadriflow", "Clean quad topology"),
        ],
        default='NONE'
    )
    octree_depth: IntProperty(
        name="Octree Depth",
        description="Sharp remesh detail (6=~50K, 7=~200K, 8=~800K faces)",
        default=8,
        min=4,
        max=10
    )
    sharpness: FloatProperty(
        name="Sharpness",
        description="Edge sharpness threshold for sharp remesh",
        default=1.0,
        min=0.0,
        max=2.0
    )
    voxel_size: FloatProperty(
        name="Voxel Size",
        description="Voxel size (0 = auto-calculate)",
        default=0.0,
        min=0.0,
        max=0.1
    )
    target_polys: IntProperty(
        name="Target Polys",
        description="Target polygon count for voxel/quad remesh",
        default=100000,
        min=1000,
        max=2000000
    )


class BD_CleanupSettings(PropertyGroup):
    """Cleanup settings"""
    fill_holes: BoolProperty(
        name="Fill Holes",
        description="Fill holes in mesh",
        default=True
    )
    fill_holes_max_sides: IntProperty(
        name="Max Hole Sides",
        description="Maximum edges for a hole to be filled (0 = all)",
        default=100,
        min=0,
        max=1000
    )
    remove_internal: BoolProperty(
        name="Remove Internal",
        description="Remove internal/hidden geometry",
        default=True
    )
    internal_method: EnumProperty(
        name="Method",
        items=[
            ('RAYCAST', "Raycast", "Accurate ray-based detection"),
            ('SIMPLE', "Simple", "Fast built-in detection"),
        ],
        default='RAYCAST'
    )
    fix_manifold: BoolProperty(
        name="Fix Non-Manifold",
        description="Fix non-manifold geometry",
        default=True
    )
    aggressive_manifold: BoolProperty(
        name="Aggressive Fix",
        description="More aggressive manifold fixing (may lose geometry)",
        default=False
    )
    # Loose geometry settings
    remove_loose_verts: BoolProperty(
        name="Loose Vertices",
        description="Remove vertices not connected to any edge",
        default=True
    )
    remove_loose_edges: BoolProperty(
        name="Loose Edges",
        description="Remove edges not connected to any face (wire edges)",
        default=True
    )
    remove_loose_faces: BoolProperty(
        name="Isolated Faces",
        description="Remove faces not connected to other faces",
        default=False
    )
    # Island settings
    island_threshold: IntProperty(
        name="Face Threshold",
        description="Threshold for island selection (see Invert toggle for direction)",
        default=10,
        min=1,
        max=10000
    )
    island_keep_largest: BoolProperty(
        name="Keep Largest",
        description="Always keep the largest island when removing",
        default=True
    )
    island_invert: BoolProperty(
        name="Select > (More)",
        description="OFF: Select islands with FEWER faces. ON: Select islands with MORE faces",
        default=False
    )
    # N-gon settings
    ngon_max_verts: IntProperty(
        name="Vert Threshold",
        description="Vertex count threshold for face selection",
        default=6,
        min=3,
        max=500
    )
    ngon_method: EnumProperty(
        name="Method",
        description="How to process selected faces",
        items=[
            ('TRIANGULATE', "Triangulate", "Split into triangles (recommended)"),
            ('DELETE', "Delete", "Remove faces entirely (creates holes)"),
            ('DISSOLVE', "Dissolve", "Limited dissolve - may create LARGER n-gons"),
        ],
        default='TRIANGULATE'
    )
    ngon_invert: BoolProperty(
        name="Select <= (Fewer)",
        description="OFF: Select faces with threshold OR MORE verts (>=). ON: Select faces with threshold OR FEWER verts (<=)",
        default=False
    )
    # Merge settings
    merge_distance: FloatProperty(
        name="Merge Distance",
        description="Distance threshold for merging vertices (remove doubles)",
        default=0.0001,
        min=0.0,
        max=1.0,
        precision=5,
        step=0.001  # Arrow increment = step/100 = 0.00001
    )
    # Embedded faces settings
    embedded_max_verts: IntProperty(
        name="Vert Threshold",
        description="Vertex count threshold for embedded face selection",
        default=4,
        min=3,
        max=20
    )
    embedded_invert: BoolProperty(
        name="Select > (More)",
        description="OFF: Select faces with FEWER verts. ON: Select faces with MORE verts (large faces in small regions)",
        default=False
    )
    embedded_clear_sharp: BoolProperty(
        name="Clear Sharp",
        description="Clear sharp edges on affected faces before dissolving",
        default=True
    )
    embedded_repeat: BoolProperty(
        name="Repeat Until Stable",
        description="Keep dissolving until no more faces can be dissolved (may take longer)",
        default=False
    )
    # Similar facing (flood fill) settings
    similar_facing_angle: FloatProperty(
        name="Angle",
        description="Maximum angle between neighbor normals to expand selection (degrees)",
        default=90.0,
        min=1.0,
        max=180.0,
        precision=1
    )
    # Edge marking settings
    edge_color_threshold: FloatProperty(
        name="Color Threshold",
        description="Color difference threshold for detecting boundaries (0-1)",
        default=0.15,
        min=0.01,
        max=1.0,
        precision=2
    )
    edge_mark_mode: EnumProperty(
        name="Mark Mode",
        description="How to handle existing edge marks",
        items=[
            ('ADD', "Add", "Add to existing marks"),
            ('REPLACE', "Replace", "Clear existing marks first"),
        ],
        default='ADD'
    )
    edge_mark_type: EnumProperty(
        name="Mark Type",
        description="What type of edge marking to apply",
        items=[
            ('CREASE', "Crease", "Edge crease - affects subdivision/remesh (recommended)"),
            ('SHARP', "Sharp", "Sharp edges - affects shading only"),
            ('BOTH', "Both", "Mark as both crease and sharp"),
        ],
        default='CREASE'
    )
    edge_crease_value: FloatProperty(
        name="Crease Value",
        description="Crease strength (0 = no crease, 1 = full crease)",
        default=1.0,
        min=0.0,
        max=1.0,
        precision=2
    )
    edge_angle_threshold: FloatProperty(
        name="Angle Threshold",
        description="Face angle threshold in degrees for edge marking",
        default=7.0,
        min=0.0,
        max=180.0,
        precision=1
    )
    # Smart Cleanup settings
    smart_remove_loose: BoolProperty(
        name="Remove Loose",
        description="Remove loose vertices and wire edges",
        default=True
    )
    smart_remove_islands: BoolProperty(
        name="Remove Islands",
        description="Remove small disconnected islands (keeps largest)",
        default=True
    )
    smart_merge_vertices: BoolProperty(
        name="Merge Vertices",
        description="Merge vertices within merge distance (remove doubles)",
        default=True
    )
    smart_fill_holes: BoolProperty(
        name="Fill Holes",
        description="Fill small holes in mesh",
        default=False
    )
    smart_fill_max_sides: IntProperty(
        name="Max Hole Sides",
        description="Maximum edges for a hole to be filled (smaller = safer)",
        default=8,
        min=3,
        max=100
    )
    smart_fix_normals: BoolProperty(
        name="Fix Normals",
        description="Fix flipped face normals",
        default=True
    )
    smart_dissolve_embedded: BoolProperty(
        name="Dissolve Embedded",
        description="Dissolve small embedded faces (repeat until stable)",
        default=False
    )
    smart_triangulate_ngons: BoolProperty(
        name="Triangulate N-gons",
        description="Triangulate faces with more than N vertices",
        default=False
    )
    smart_ngon_threshold: IntProperty(
        name="N-gon Threshold",
        description="Faces with more vertices than this will be triangulated",
        default=6,
        min=4,
        max=20
    )


class BD_NormalSettings(PropertyGroup):
    """Normal settings"""
    fix_normals: BoolProperty(
        name="Fix Normals",
        description="Fix face normals to point outward",
        default=True
    )
    method: EnumProperty(
        name="Method",
        items=[
            ('BLENDER', "Blender", "Topology-based (best for clean meshes)"),
            ('DIRECTION', "Direction", "Center-based (fails on cavities)"),
            ('BOTH', "Both", "Try Blender first, then direction"),
        ],
        default='BOTH'
    )
    threshold: IntProperty(
        name="Threshold %",
        description="Only fix if inverted percentage exceeds this",
        default=0,
        min=0,
        max=100
    )


class BD_ColorSettings(PropertyGroup):
    """Vertex color settings"""
    # Transfer settings
    output_name: StringProperty(
        name="Output Name",
        description="Name for output color attribute",
        default="Color"
    )
    transfer_mode: EnumProperty(
        name="Transfer Mode",
        description="How colors are sampled and applied",
        items=[
            ('FACE', "Face (Solid)", "Each face gets ONE solid color - clean, no blending"),
            ('VERTEX', "Vertex (Blended)", "Per-vertex colors, blended across faces"),
            ('CORNER', "Corner (Per-Loop)", "Each face-corner sampled independently"),
        ],
        default='FACE'
    )
    apply_flat_shading: BoolProperty(
        name="Apply Flat Shading",
        description="Apply flat shading after transfer (required for solid face colors to display correctly)",
        default=True
    )
    weld_after_colors: BoolProperty(
        name="Weld After",
        description="Merge coincident vertices after color operations (fixes disconnected faces from split normals/edges)",
        default=True
    )
    # Solidify settings
    solidify_method: EnumProperty(
        name="Solidify Method",
        description="How to determine the solid face color",
        items=[
            ('DOMINANT', "Dominant", "Most common color among face vertices"),
            ('AVERAGE', "Average", "Average of all vertex colors"),
            ('FIRST', "First", "Use first vertex color (fastest)"),
        ],
        default='DOMINANT'
    )
    smooth_iterations: IntProperty(
        name="Smooth Iterations",
        description="Number of smoothing passes",
        default=1,
        min=1,
        max=10
    )
    # Bake settings
    bake_before_remesh: BoolProperty(
        name="Bake Before Remesh",
        description="Bake texture to vertex colors before remesh",
        default=True
    )
    preserve_through_remesh: BoolProperty(
        name="Preserve Through Remesh",
        description="Transfer colors back after remesh",
        default=True
    )
    # Edge detection settings
    detect_color_edges: BoolProperty(
        name="Detect Color Edges",
        description="Mark color boundaries as sharp edges",
        default=True
    )
    color_edge_threshold: FloatProperty(
        name="Edge Threshold",
        description="Color difference threshold for edge detection (0-1)",
        default=0.15,
        min=0.0,
        max=1.0
    )
    color_source: EnumProperty(
        name="Color Source",
        items=[
            ('TEXTURE', "Texture", "Sample from UV-mapped texture"),
            ('VERTEX_COLOR', "Vertex Color", "Use existing vertex colors"),
            ('MATERIAL', "Material", "Use material boundaries"),
        ],
        default='TEXTURE'
    )
    # Paint color
    paint_color: FloatVectorProperty(
        name="Paint Color",
        subtype='COLOR',
        size=4,
        min=0.0,
        max=1.0,
        default=(1.0, 0.0, 0.0, 1.0),
        description="Color to paint on selected faces"
    )
    # Favorite colors (up to 8)
    favorite_color_1: FloatVectorProperty(name="Favorite 1", subtype='COLOR', size=4, min=0.0, max=1.0, default=(1.0, 0.0, 0.0, 1.0))
    favorite_color_2: FloatVectorProperty(name="Favorite 2", subtype='COLOR', size=4, min=0.0, max=1.0, default=(0.0, 1.0, 0.0, 1.0))
    favorite_color_3: FloatVectorProperty(name="Favorite 3", subtype='COLOR', size=4, min=0.0, max=1.0, default=(0.0, 0.0, 1.0, 1.0))
    favorite_color_4: FloatVectorProperty(name="Favorite 4", subtype='COLOR', size=4, min=0.0, max=1.0, default=(1.0, 1.0, 0.0, 1.0))
    favorite_color_5: FloatVectorProperty(name="Favorite 5", subtype='COLOR', size=4, min=0.0, max=1.0, default=(1.0, 0.0, 1.0, 1.0))
    favorite_color_6: FloatVectorProperty(name="Favorite 6", subtype='COLOR', size=4, min=0.0, max=1.0, default=(0.0, 1.0, 1.0, 1.0))
    favorite_color_7: FloatVectorProperty(name="Favorite 7", subtype='COLOR', size=4, min=0.0, max=1.0, default=(1.0, 1.0, 1.0, 1.0))
    favorite_color_8: FloatVectorProperty(name="Favorite 8", subtype='COLOR', size=4, min=0.0, max=1.0, default=(0.0, 0.0, 0.0, 1.0))


class BD_UEFNSettings(PropertyGroup):
    """UEFN Pipeline settings"""
    # Collections
    source_collection: StringProperty(
        name="Source Collection",
        description="Collection containing UEFN mannequin reference (body skeleton donor)",
        default="Skeleton (UEFN Mannequin)"
    )
    target_collection: StringProperty(
        name="Target Collection",
        description="Collection containing the body mesh being rigged",
        default=""
    )
    export_collection: StringProperty(
        name="Export Collection",
        description="Collection for the export-ready body mesh",
        default=""
    )
    # Pipeline options
    scale_to_mannequin: BoolProperty(
        name="Scale to Mannequin",
        description="Scale target mesh to match UEFN mannequin height",
        default=True
    )
    align_armatures: BoolProperty(
        name="Align Armatures",
        description="Align target armature to UEFN armature",
        default=True
    )
    transfer_weights: BoolProperty(
        name="Transfer Weights",
        description="Transfer weights from UEFN mannequin",
        default=True
    )
    # Segmentation
    create_materials: BoolProperty(
        name="Create Segment Materials",
        description="Create colored materials for body segments",
        default=True
    )
    create_uv_islands: BoolProperty(
        name="Create UV Islands",
        description="Create UV seams at segment boundaries",
        default=True
    )


class BD_FaceBaseSettings(PropertyGroup):
    """Face Base Pipeline settings -- collection-driven workflow for
    Fortnite-compatible per-head character rigging."""
    # Donor collections. Each holds the donor armature/mesh for one role.
    # The pipeline auto-picks the first armature/mesh inside each.
    skeleton_collection: StringProperty(
        name="Skeleton Donor",
        description="Collection with the Fortnite-compatible armature + head mesh donor "
                    "(female or male Fortnite head). Provides bones + Fortnite-native blendshapes.",
        default="Skeleton (Fortnite)"
    )
    arkit_collection: StringProperty(
        name="ARKit Donor (optional)",
        description="Collection with an ARKit-blendshape donor head (e.g. MechanicGirl). "
                    "Optional -- skip if not layering ARKit morphs.",
        default="ARKit (MechanicGirl)"
    )
    mutable_collection: StringProperty(
        name="Mutable Donor (optional)",
        description="Collection with the Mutable BaseBody customization donor "
                    "(nose / ear / cheek shape morphs). Optional -- normally only needed once "
                    "to build a template character.",
        default="Customization (Mutable)"
    )
    target_collection: StringProperty(
        name="Target Head",
        description="Collection containing the head being rigged "
                    "(LowPolyHead_Rigged + Eye_L/R + CustomLips + accessories).",
        default=""
    )
    # Setup
    project_name: StringProperty(
        name="Character Name",
        description="Used to name the Heads/<name>/ collection on setup",
        default="NewCharacter"
    )


def _bd_edge_mask_update_threshold(self, context):
    """Push EdgeLineThreshold into the FacePlate_Preview material if it exists."""
    mat = bpy.data.materials.get("FacePlate_Preview")
    if not mat or not mat.use_nodes:
        return
    node = mat.node_tree.nodes.get("EdgeLineThreshold")
    if node and hasattr(node, "outputs") and len(node.outputs) > 0:
        try:
            node.outputs[0].default_value = self.preview_line_threshold
        except Exception:
            pass


def _bd_edge_mask_update_color(self, context):
    """Push LineColor into the FacePlate_Preview material if it exists."""
    mat = bpy.data.materials.get("FacePlate_Preview")
    if not mat or not mat.use_nodes:
        return
    node = mat.node_tree.nodes.get("LineColor")
    if node and hasattr(node, "outputs") and len(node.outputs) > 0:
        try:
            node.outputs[0].default_value = self.preview_line_color
        except Exception:
            pass


class BD_EdgeMaskSettings(PropertyGroup):
    """Edge Mask bake settings -- wraps calibrate_faceplate_uv.bake_edge_mask."""
    target_object: StringProperty(
        name="Target Object",
        description="Mesh to bake edge mask onto. If empty, uses the active object.",
        default=""
    )
    sharp_angle_deg: FloatProperty(
        name="Sharp Angle (deg)",
        description="Angle threshold between adjacent face normals for an edge to count as sharp",
        default=12.0,
        min=0.0,
        max=180.0,
        precision=1
    )
    min_face_area: FloatProperty(
        name="Min Face Area",
        description="Drop sharp marks where either adjacent face area is below this (world units^2). 0 disables.",
        default=0.00004,
        min=0.0,
        max=1.0,
        precision=6,
        step=0.001
    )
    max_face_area: FloatProperty(
        name="Max Face Area",
        description="Drop sharp marks where both adjacent face areas are above this. 0 disables.",
        default=0.0,
        min=0.0,
        max=10.0,
        precision=6,
        step=0.001
    )
    include_boundary: BoolProperty(
        name="Include Boundary",
        description="Treat edges with only one adjacent face as sharp",
        default=False
    )
    include_uv_seams: BoolProperty(
        name="Include UV Seams",
        description="Also mark UV seam edges as sharp",
        default=False
    )
    exclude_front: BoolProperty(name="Exclude Front", default=True)
    exclude_side:  BoolProperty(name="Exclude Side",  default=False)
    exclude_top:   BoolProperty(name="Exclude Top",   default=False)
    exclude_back:  BoolProperty(name="Exclude Back",  default=False)
    run_in_full_pipeline: BoolProperty(
        name="Run as Part of Full Pipeline",
        description="Bake the edge mask automatically during Run Full Pipeline "
                    "(after decimate_back_zone, before fit_canonical_eyes). "
                    "Uncheck to skip and bake manually via the Bake Edge Mask button.",
        default=True
    )
    run_beautify_in_full_pipeline: BoolProperty(
        name="Beautify before bake",
        description="Run beautify_faces (flip triangle diagonals toward equilateral) "
                    "between decimate_back_zone and bake_edge_mask. Improves the "
                    "uniformity of the baked edge lines and lit shading. "
                    "Skin-pin (dissolved planar) faces are always excluded.",
        default=True
    )
    beautify_angle_limit_deg: FloatProperty(
        name="Beautify angle limit",
        description="Max angle (deg) between adjacent face normals for beautify_fill "
                    "to consider flipping a shared diagonal. 180 = unlimited.",
        default=180.0,
        min=0.0,
        max=180.0,
        precision=1
    )
    back_seam_offset: FloatProperty(
        name="Back seam offset (m)",
        description="Pulls the back-of-head skin-pin boundary forward/back along the "
                    "anterior-posterior axis. Positive = behind the ear; negative = in "
                    "front of the ear. Lowering this sweeps more behind-the-ear polys "
                    "into the planar skin-pin region (dissolved + decimated).",
        default=0.02,
        min=-0.05,
        max=0.10,
        soft_min=-0.02,
        soft_max=0.06,
        precision=3,
        step=0.1
    )
    manual_sharp_flags: EnumProperty(
        name="Manual Sharp Mode",
        description="How to combine the angle-based sharp set with edges the user has manually marked sharp",
        items=[
            ('augment', "Augment", "Use angle-based detection AND any manually-marked sharp edges"),
            ('only',    "Only",    "Use ONLY manually-marked sharp edges, ignore angle detection"),
            ('ignore',  "Ignore",  "Use ONLY angle-based detection, ignore manual sharp marks"),
        ],
        default='augment'
    )
    suppress_with_seam: BoolProperty(
        name="Suppress with Seam",
        description="UV seam edges suppress the line (force NOT sharp), useful for UV-island cuts",
        default=True
    )
    preview_line_threshold: FloatProperty(
        name="Line Threshold",
        description="Updates EdgeLineThreshold node in FacePlate_Preview material",
        default=0.010,
        min=0.0,
        max=1.0,
        precision=4,
        step=0.01,
        update=_bd_edge_mask_update_threshold
    )
    preview_line_color: FloatVectorProperty(
        name="Line Color",
        description="Updates LineColor node in FacePlate_Preview material",
        subtype='COLOR',
        size=4,
        min=0.0,
        max=1.0,
        default=(0.0, 0.0, 0.0, 1.0),
        update=_bd_edge_mask_update_color
    )


class BD_SymmetrizeSettings(PropertyGroup):
    """Symmetrize Head Mesh settings -- wraps calibrate_faceplate_uv.symmetrize_head_mesh."""
    target_object: StringProperty(
        name="Head",
        description="Head mesh to symmetrize. If empty, uses the active object.",
        default=""
    )
    direction: EnumProperty(
        name="Mirror from",
        description="Which side of the face is the master that gets mirrored to the other.",
        items=[
            ('POSITIVE_X', "+X (right) → -X (left)",
             "Keep character's right side, mirror onto left. Most riggers' default."),
            ('NEGATIVE_X', "-X (left) → +X (right)",
             "Keep character's left side, mirror onto right."),
        ],
        default='POSITIVE_X',
    )
    center_first: BoolProperty(
        name="Center on X=0 first",
        description="Translate the head so its X-bbox center sits exactly at X=0 "
                    "before symmetrizing. Trellis/InstaLOD sources often have a "
                    "1-5mm X offset which would otherwise misplace the symmetry plane.",
        default=True,
    )
    merge_threshold: FloatProperty(
        name="Seam weld threshold (m)",
        description="Distance within which mirrored verts get welded to existing "
                    "verts on the centerline. Larger values collapse more verts "
                    "but risk losing fine center detail (e.g. nose bridge ridges).",
        default=0.0001,
        min=0.0,
        max=0.005,
        precision=5,
        step=0.001,
    )


class BD_FitEyesSettings(PropertyGroup):
    """Fit Canonical Eyes settings -- wraps calibrate_faceplate_uv.fit_canonical_eyes.

    All three offsets are RELATIVE to the MediaPipe-detected eye centroid:
      - eye_x_scale shrinks/expands the L-R distance about the midline
      - eye_y_offset nudges both eyes forward (-Y) or back (+Y)
      - eye_z_offset nudges both eyes up (+Z) or down (-Z)
      - inset_mul multiplies the default 0.50× eye-width Y inset (back into socket).
    """
    target_object: StringProperty(
        name="Target Head",
        description="Head mesh to fit eyes to. If empty, uses the active object.",
        default=""
    )
    eye_x_scale: FloatProperty(
        name="Eye apart",
        description="Scale the L-R eye distance about the face midline. "
                    "1.0 = MP landmark distance (default). "
                    "<1 pulls eyes inward (use when one eye pokes out the side of the head). "
                    ">1 spreads them apart.",
        default=1.0,
        min=0.5,
        max=2.0,
        soft_min=0.85,
        soft_max=1.15,
        precision=3,
        step=0.5,
    )
    eye_y_offset: FloatProperty(
        name="Eye forward (m)",
        description="Additional Y offset on top of the inset. Head faces -Y, so "
                    "NEGATIVE = more forward (eyes more visible), POSITIVE = more "
                    "recessed. Default 0 = use inset alone.",
        default=0.0,
        min=-0.020,
        max=0.020,
        soft_min=-0.010,
        soft_max=0.010,
        precision=4,
        step=0.05,
    )
    eye_z_offset: FloatProperty(
        name="Eye up/down (m)",
        description="Z nudge — positive = up, negative = down. Useful if MP "
                    "landmarks land slightly off-vertical on stylised heads.",
        default=0.0,
        min=-0.015,
        max=0.015,
        soft_min=-0.008,
        soft_max=0.008,
        precision=4,
        step=0.05,
    )
    inset_mul: FloatProperty(
        name="Inset × eye width",
        description="Multiplier for how far the eye center sits behind the socket plane "
                    "(in units of eye width). "
                    "0.55 = legacy Fortnite concave eye recess. "
                    "0.50 = back of sphere tangent to plane, full hemisphere visible (default). "
                    "0.40 = sphere ~5mm forward, more stylised. "
                    "0.0 = half sphere protrudes — usually too much.",
        default=0.50,
        min=0.0,
        max=1.0,
        soft_min=0.30,
        soft_max=0.60,
        precision=3,
        step=0.5,
    )
    overlap_check: BoolProperty(
        name="Check overlap",
        description="After fit, do two intersection tests: (1) BVHTree triangle "
                    "vs triangle — reports pairs of eye + head triangles that "
                    "physically cross. (2) Per-vert nearest-point normal test "
                    "— reports any vert outside the head shell that isn't in "
                    "the intended front-cap iris cone (60° around -Y). Both "
                    "must be clean for 'ok'.",
        default=True,
    )
    front_json_path: StringProperty(
        name="MP front JSON",
        description="Path to the MediaPipe front-view landmarks JSON "
                    "(*_mp_front_1.json). Leave blank to auto-discover from "
                    "the character folder using the Face Base 'Character Name' "
                    "setting.",
        default="",
        subtype='FILE_PATH',
    )
    characters_root: StringProperty(
        name="Characters folder",
        description="Optional local folder used to find a character's "
                    "MediaPipe front JSON at "
                    "<root>/<Character Name>/images/2d/front/. "
                    "Leave empty and set the JSON path, or set "
                    "BDB_CHARACTERS_ROOT.",
        default=os.environ.get("BDB_CHARACTERS_ROOT", ""),
        subtype='DIR_PATH',
    )


class BD_MaskSettings(PropertyGroup):
    """Mask color settings"""
    mode: EnumProperty(
        name="Mode",
        items=[
            ('ANALYZE', "Analyze", "Show color distribution (no changes)"),
            ('AUTO_MASK', "Auto Mask", "K-means cluster and assign by rank"),
            ('MANUAL', "Manual", "Assign specific colors to channels"),
            ('MATERIAL', "Material", "Map material slots to channels"),
        ],
        default='AUTO_MASK'
    )
    num_clusters: IntProperty(
        name="Clusters",
        description="Number of color clusters to find",
        default=4,
        min=2,
        max=12
    )
    face_based: BoolProperty(
        name="Face Based",
        description="All vertices of a face get same mask (contiguous regions)",
        default=True
    )
    face_method: EnumProperty(
        name="Method",
        items=[
            ('DOMINANT', "Dominant", "Most common color among face vertices"),
            ('AVERAGE', "Average", "Average of all face vertex colors"),
            ('CENTER', "Center", "First vertex color (fastest)"),
        ],
        default='DOMINANT'
    )
    input_layer: StringProperty(
        name="Input",
        description="Source color layer name",
        default="Color"
    )
    output_layer: StringProperty(
        name="Output",
        description="Output mask layer name",
        default="Mask"
    )
    tolerance: FloatProperty(
        name="Tolerance",
        description="Color match tolerance for manual mode",
        default=0.15,
        min=0.0,
        max=1.0
    )
    delete_source: BoolProperty(
        name="Delete Source",
        description="Delete source color layer after mask creation",
        default=False
    )
    create_debug_mat: BoolProperty(
        name="Debug Material",
        description="Create material to visualize mask channels",
        default=True
    )
    base_rank: IntProperty(
        name="Base",
        description="Cluster rank for BASE (no mask). -1 to skip",
        default=0,
        min=-1,
        max=11
    )
    primary_rank: IntProperty(
        name="Primary",
        description="Cluster rank for PRIMARY (R channel). -1 to skip",
        default=1,
        min=-1,
        max=11
    )
    secondary_rank: IntProperty(
        name="Secondary",
        description="Cluster rank for SECONDARY (G channel). -1 to skip",
        default=2,
        min=-1,
        max=11
    )
    accent_rank: IntProperty(
        name="Accent",
        description="Cluster rank for ACCENT (B channel). -1 to skip",
        default=3,
        min=-1,
        max=11
    )
    emissive_rank: IntProperty(
        name="Emissive",
        description="Cluster rank for EMISSIVE (A channel). -1 to skip",
        default=-1,
        min=-1,
        max=11
    )
    manual_color: FloatVectorProperty(
        name="Color",
        description="Color to match for manual assignment",
        subtype='COLOR',
        size=4,
        default=(1.0, 0.0, 0.0, 1.0),
        min=0.0,
        max=1.0
    )
    manual_channel: EnumProperty(
        name="Channel",
        items=[
            ('PRIMARY', "Primary", "Assign to R channel"),
            ('SECONDARY', "Secondary", "Assign to G channel"),
            ('ACCENT', "Accent", "Assign to B channel"),
            ('EMISSIVE', "Emissive", "Assign to A channel"),
            ('BASE', "Base", "Assign to unmasked (0,0,0,0)"),
        ],
        default='PRIMARY'
    )


class BD_TextureProjectSettings(PropertyGroup):
    """Texture projection settings"""
    front_image: StringProperty(
        name="Front Image",
        description="Front view image name in Blender"
    )
    back_image: StringProperty(
        name="Back Image",
        description="Back view image name in Blender"
    )
    left_image: StringProperty(
        name="Left Image",
        description="Left view image name in Blender"
    )
    right_image: StringProperty(
        name="Right Image",
        description="Right view image name in Blender"
    )
    output_resolution: IntProperty(
        name="Output Resolution",
        description="Output texture resolution (square)",
        default=2048,
        min=256,
        max=8192
    )
    uv_margin: FloatProperty(
        name="UV Margin",
        description="Padding between UV islands",
        default=0.02,
        min=0.0,
        max=0.1
    )


# ============================================================================
# OPERATORS - DECIMATION
# ============================================================================

class BD_OT_decimate_full(Operator):
    """Run full stylized decimation pipeline with all settings"""
    bl_idname = "braindead.decimate_full"
    bl_label = "Full Decimate Pipeline"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_decimate
        report = []

        decimate.decimate_stylized(
            obj,
            target_faces=settings.target_faces,
            planar_angle=settings.planar_angle,
            sharp_angle=settings.sharp_angle,
            preserve_boundaries=settings.preserve_boundaries,
            report=report
        )

        self.report({'INFO'}, f"Decimated to {utils.get_face_count(obj):,} faces")
        return {'FINISHED'}


class BD_OT_planar_decimate(Operator):
    """Merge coplanar faces"""
    bl_idname = "braindead.planar_decimate"
    bl_label = "Planar Decimate"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_decimate
        report = []

        decimate.apply_planar_decimate(obj, angle=settings.planar_angle, report=report)
        self.report({'INFO'}, f"Reduced to {utils.get_face_count(obj):,} faces")
        return {'FINISHED'}


class BD_OT_collapse_decimate(Operator):
    """Reduce to target face count"""
    bl_idname = "braindead.collapse_decimate"
    bl_label = "Collapse Decimate"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_decimate
        report = []

        decimate.apply_collapse_decimate(
            obj,
            target_faces=settings.target_faces,
            preserve_boundaries=settings.preserve_boundaries,
            report=report
        )
        self.report({'INFO'}, f"Reduced to {utils.get_face_count(obj):,} faces")
        return {'FINISHED'}


class BD_OT_mark_sharp_edges(Operator):
    """Mark edges as sharp based on angle"""
    bl_idname = "braindead.mark_sharp_edges"
    bl_label = "Mark Sharp Edges"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_decimate
        report = []

        marked = decimate.mark_sharp_edges(obj, angle=settings.sharp_angle, report=report)
        self.report({'INFO'}, f"Marked {marked} sharp edges")
        return {'FINISHED'}


# ============================================================================
# OPERATORS - REMESH
# ============================================================================

class BD_OT_remesh(Operator):
    """Apply remesh with current settings"""
    bl_idname = "braindead.remesh"
    bl_label = "Remesh"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_remesh
        report = []

        if settings.mode == 'NONE':
            self.report({'INFO'}, "Remesh mode is NONE, skipping")
            return {'CANCELLED'}
        elif settings.mode == 'SHARP':
            remesh.apply_sharp_remesh(
                obj,
                octree_depth=settings.octree_depth,
                sharpness=settings.sharpness,
                report=report
            )
        elif settings.mode == 'VOXEL':
            voxel_size = settings.voxel_size if settings.voxel_size > 0 else None
            remesh.apply_voxel_remesh(
                obj,
                voxel_size=voxel_size,
                target_polys=settings.target_polys,
                report=report
            )
        elif settings.mode == 'VOXEL_HIGH':
            remesh.apply_voxel_high_remesh(
                obj,
                target_faces=settings.target_polys,
                report=report
            )
        elif settings.mode == 'QUAD':
            remesh.apply_quadriflow_remesh(
                obj,
                target_faces=settings.target_polys,
                report=report
            )

        self.report({'INFO'}, f"Remeshed to {utils.get_face_count(obj):,} faces")
        return {'FINISHED'}


# ============================================================================
# OPERATORS - CLEANUP
# ============================================================================

class BD_OT_fill_holes(Operator):
    """Fill holes in mesh"""
    bl_idname = "braindead.fill_holes"
    bl_label = "Fill Holes"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        filled = cleanup.fill_holes(obj, max_sides=settings.fill_holes_max_sides, report=report)
        self.report({'INFO'}, f"Filled {filled} holes")
        return {'FINISHED'}


class BD_OT_remove_internal(Operator):
    """Remove internal/hidden faces"""
    bl_idname = "braindead.remove_internal"
    bl_label = "Remove Internal Geometry"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        removed = cleanup.remove_internal_geometry(obj, method=settings.internal_method, report=report)
        self.report({'INFO'}, f"Removed {removed} internal faces")
        return {'FINISHED'}


class BD_OT_fix_manifold(Operator):
    """Fix non-manifold geometry"""
    bl_idname = "braindead.fix_manifold"
    bl_label = "Fix Non-Manifold"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        cleanup.fix_non_manifold(obj, aggressive=settings.aggressive_manifold, report=report)
        self.report({'INFO'}, "Non-manifold geometry fixed")
        return {'FINISHED'}


class BD_OT_triangulate(Operator):
    """Triangulate n-gons"""
    bl_idname = "braindead.triangulate"
    bl_label = "Triangulate N-gons"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        report = []

        count = cleanup.triangulate_ngons(obj, report=report)
        self.report({'INFO'}, f"Triangulated {count} n-gons")
        return {'FINISHED'}


class BD_OT_full_cleanup(Operator):
    """Run full cleanup pipeline"""
    bl_idname = "braindead.full_cleanup"
    bl_label = "Full Cleanup"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        if settings.fill_holes:
            cleanup.fill_holes(obj, max_sides=settings.fill_holes_max_sides, report=report)

        if settings.remove_internal:
            cleanup.remove_internal_geometry(obj, method=settings.internal_method, report=report)

        if settings.fix_manifold:
            cleanup.fix_non_manifold(obj, aggressive=settings.aggressive_manifold, report=report)

        self.report({'INFO'}, f"Cleanup complete: {utils.get_face_count(obj):,} faces")
        return {'FINISHED'}


class BD_OT_remove_loose(Operator):
    """Remove loose/disconnected geometry (vertices, edges, isolated faces)"""
    bl_idname = "braindead.remove_loose"
    bl_label = "Remove Loose Geometry"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        result = cleanup.remove_loose_geometry(
            obj,
            verts=settings.remove_loose_verts,
            edges=settings.remove_loose_edges,
            faces=settings.remove_loose_faces,
            report=report
        )

        for line in report:
            print(line)

        total = result['verts'] + result['edges'] + result['faces']
        self.report({'INFO'}, f"Removed {total} loose elements ({result['verts']} verts, {result['edges']} edges, {result['faces']} faces)")
        return {'FINISHED'}


class BD_OT_select_loose(Operator):
    """Select loose geometry for inspection (enters Edit Mode)"""
    bl_idname = "braindead.select_loose"
    bl_label = "Select Loose Geometry"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        report = []

        result = cleanup.select_loose_geometry(obj, report=report)

        for line in report:
            print(line)

        total = result['verts'] + result['edges'] + result['faces']
        if total > 0:
            self.report({'INFO'}, f"Selected {total} loose elements - review in Edit Mode")
        else:
            self.report({'INFO'}, "No loose geometry found")
        return {'FINISHED'}


class BD_OT_remove_small_islands(Operator):
    """Remove small disconnected mesh islands"""
    bl_idname = "braindead.remove_small_islands"
    bl_label = "Remove Small Islands"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        removed = cleanup.remove_small_islands(
            obj,
            min_faces=settings.island_threshold,
            keep_largest=settings.island_keep_largest,
            report=report
        )

        for line in report:
            print(line)

        self.report({'INFO'}, f"Removed {removed} small islands (threshold: {settings.island_threshold} faces)")
        return {'FINISHED'}


class BD_OT_select_small_islands(Operator):
    """Select small mesh islands for inspection (enters Edit Mode)"""
    bl_idname = "braindead.select_small_islands"
    bl_label = "Select Small Islands"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        selected = cleanup.select_small_islands(
            obj,
            min_faces=settings.island_threshold,
            invert=settings.island_invert,
            report=report
        )

        for line in report:
            print(line)

        comparison = ">" if settings.island_invert else "<"
        if selected > 0:
            self.report({'INFO'}, f"Selected {selected} islands ({comparison}{settings.island_threshold} faces) - review in Edit Mode")
        else:
            self.report({'INFO'}, "No matching islands found")
        return {'FINISHED'}


class BD_OT_handle_ngons(Operator):
    """Handle faces with too many vertices (triangulate, dissolve, or delete)"""
    bl_idname = "braindead.handle_ngons"
    bl_label = "Handle Large N-gons"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        processed = cleanup.dissolve_large_ngons(
            obj,
            max_verts=settings.ngon_max_verts,
            method=settings.ngon_method,
            report=report
        )

        for line in report:
            print(line)

        self.report({'INFO'}, f"Processed {processed} n-gons (>{settings.ngon_max_verts} verts) using {settings.ngon_method}")
        return {'FINISHED'}


class BD_OT_select_ngons(Operator):
    """Select faces based on vertex count for inspection (enters Edit Mode)"""
    bl_idname = "braindead.select_ngons"
    bl_label = "Select N-gons"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        selected = cleanup.select_large_ngons(
            obj,
            max_verts=settings.ngon_max_verts,
            invert=settings.ngon_invert,
            report=report
        )

        for line in report:
            print(line)

        comparison = "<=" if settings.ngon_invert else ">="
        if selected > 0:
            self.report({'INFO'}, f"Selected {selected} faces with {comparison}{settings.ngon_max_verts} verts - review in Edit Mode")
        else:
            self.report({'INFO'}, f"No faces with {comparison}{settings.ngon_max_verts} verts found")
        return {'FINISHED'}


class BD_OT_ngon_stats(Operator):
    """Show statistics about face vertex counts"""
    bl_idname = "braindead.ngon_stats"
    bl_label = "N-gon Statistics"

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        report = []

        stats = cleanup.get_ngon_statistics(obj, report=report)

        for line in report:
            print(line)

        # Build summary
        tris = stats.get(3, 0)
        quads = stats.get(4, 0)
        ngons = sum(count for verts, count in stats.items() if verts > 4)

        self.report({'INFO'}, f"Tris: {tris:,}, Quads: {quads:,}, N-gons (>4): {ngons:,} - see console for details")
        return {'FINISHED'}


# ============================================================================
# OPERATORS - EDGE MARKING (Sharp, Crease)
# ============================================================================

class BD_OT_clear_edge_marks(Operator):
    """Clear edge marks (sharp and/or crease)"""
    bl_idname = "braindead.clear_edge_marks"
    bl_label = "Clear Edge Marks"
    bl_options = {'REGISTER', 'UNDO'}

    clear_sharp: BoolProperty(name="Clear Sharp", default=True)
    clear_crease: BoolProperty(name="Clear Crease", default=True)

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        report = []

        result = cleanup.clear_edge_marks(
            obj,
            clear_sharp=self.clear_sharp,
            clear_crease=self.clear_crease,
            report=report
        )

        for line in report:
            print(line)

        total = result.get('sharp', 0) + result.get('crease', 0)
        self.report({'INFO'}, f"Cleared {total} edge marks")
        return {'FINISHED'}


class BD_OT_mark_edges_from_colors(Operator):
    """Mark edges where vertex colors change (crease, sharp, or both)"""
    bl_idname = "braindead.mark_edges_from_colors"
    bl_label = "Mark Edges from Colors"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        marked = cleanup.mark_edges_from_colors(
            obj,
            threshold=settings.edge_color_threshold,
            mode=settings.edge_mark_mode,
            mark_type=settings.edge_mark_type,
            crease_value=settings.edge_crease_value,
            report=report
        )

        for line in report:
            print(line)

        type_str = settings.edge_mark_type.lower()
        self.report({'INFO'}, f"Marked {marked} edges as {type_str} from color boundaries")
        return {'FINISHED'}


class BD_OT_mark_edges_from_angle(Operator):
    """Mark edges based on face angle (crease, sharp, or both)"""
    bl_idname = "braindead.mark_edges_from_angle"
    bl_label = "Mark Edges from Angle"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        marked = cleanup.mark_edges_from_angle(
            obj,
            angle_threshold=settings.edge_angle_threshold,
            mode=settings.edge_mark_mode,
            mark_type=settings.edge_mark_type,
            crease_value=settings.edge_crease_value,
            report=report
        )

        for line in report:
            print(line)

        type_str = settings.edge_mark_type.lower()
        self.report({'INFO'}, f"Marked {marked} edges as {type_str} (angle > {settings.edge_angle_threshold}°)")
        return {'FINISHED'}


class BD_OT_convert_sharp_to_crease(Operator):
    """Convert existing sharp edges to edge crease"""
    bl_idname = "braindead.convert_sharp_to_crease"
    bl_label = "Sharp to Crease"
    bl_options = {'REGISTER', 'UNDO'}

    clear_sharp: BoolProperty(
        name="Clear Sharp After",
        description="Also remove sharp marking after converting",
        default=False
    )

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        converted = cleanup.convert_sharp_to_crease(
            obj,
            crease_value=settings.edge_crease_value,
            clear_sharp=self.clear_sharp,
            report=report
        )

        for line in report:
            print(line)

        self.report({'INFO'}, f"Converted {converted} sharp edges to crease")
        return {'FINISHED'}


class BD_OT_convert_crease_to_sharp(Operator):
    """Convert edge crease to sharp edges"""
    bl_idname = "braindead.convert_crease_to_sharp"
    bl_label = "Crease to Sharp"
    bl_options = {'REGISTER', 'UNDO'}

    threshold: FloatProperty(
        name="Threshold",
        description="Minimum crease value to convert",
        default=0.5,
        min=0.0,
        max=1.0
    )
    clear_crease: BoolProperty(
        name="Clear Crease After",
        description="Also remove crease after converting",
        default=False
    )

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        report = []

        converted = cleanup.convert_crease_to_sharp(
            obj,
            threshold=self.threshold,
            clear_crease=self.clear_crease,
            report=report
        )

        for line in report:
            print(line)

        self.report({'INFO'}, f"Converted {converted} creased edges to sharp")
        return {'FINISHED'}


class BD_OT_keep_largest_island(Operator):
    """Keep only the largest connected mesh island - removes all loose geometry and small islands"""
    bl_idname = "braindead.keep_largest_island"
    bl_label = "Keep Largest Island Only"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        report = []

        stats = cleanup.keep_largest_island(obj, report=report)

        for line in report:
            print(line)

        total = stats['loose_verts'] + stats['loose_edges'] + stats['faces_removed']
        self.report({'INFO'}, f"Removed {total} elements: {stats['loose_verts']} verts, {stats['loose_edges']} edges, {stats['islands_removed']} islands")
        return {'FINISHED'}


class BD_OT_smart_cleanup(Operator):
    """Smart cleanup: configurable multi-step mesh cleanup"""
    bl_idname = "braindead.smart_cleanup"
    bl_label = "Smart Cleanup"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        stats = cleanup.smart_cleanup(
            obj,
            remove_loose=settings.smart_remove_loose,
            keep_largest=settings.island_keep_largest,
            min_island_faces=settings.island_threshold if settings.smart_remove_islands else 0,
            merge_verts=settings.smart_merge_vertices,
            merge_distance=settings.merge_distance,
            do_fill_holes=settings.smart_fill_holes,
            fill_max_sides=settings.smart_fill_max_sides,
            do_fix_normals=settings.smart_fix_normals,
            dissolve_embedded=settings.smart_dissolve_embedded,
            embedded_max_verts=settings.embedded_max_verts,
            triangulate_ngons=settings.smart_triangulate_ngons,
            ngon_threshold=settings.smart_ngon_threshold,
            report=report
        )

        for line in report:
            print(line)

        # Build summary message
        changes = []
        if stats.get('merged_verts', 0) > 0:
            changes.append(f"{stats['merged_verts']} merged")
        if stats.get('loose_verts', 0) > 0 or stats.get('loose_edges', 0) > 0:
            changes.append(f"{stats['loose_verts']}v/{stats['loose_edges']}e loose")
        if stats.get('islands_removed', 0) > 0:
            changes.append(f"{stats['islands_removed']} islands")
        if stats.get('holes_filled', 0) > 0:
            changes.append(f"{stats['holes_filled']} holes")
        if stats.get('embedded_dissolved', 0) > 0:
            changes.append(f"{stats['embedded_dissolved']} embedded")
        if stats.get('ngons_triangulated', 0) > 0:
            changes.append(f"{stats['ngons_triangulated']} ngons")
        if stats.get('normals_fixed', 0) > 0:
            changes.append(f"{stats['normals_fixed']} normals")

        summary = ", ".join(changes) if changes else "no changes"
        self.report({'INFO'}, f"Cleanup: {stats['initial_faces']} -> {stats['final_faces']} faces ({summary})")
        return {'FINISHED'}


class BD_OT_merge_vertices(Operator):
    """Merge vertices that are very close together (remove doubles)"""
    bl_idname = "braindead.merge_vertices"
    bl_label = "Merge Vertices"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        removed = cleanup.merge_by_distance(
            obj,
            distance=settings.merge_distance,
            report=report
        )

        for line in report:
            print(line)

        self.report({'INFO'}, f"Merged {removed} vertices")
        return {'FINISHED'}


class BD_OT_select_interior(Operator):
    """Select faces that appear to be interior (facing inward) - enters Edit Mode"""
    bl_idname = "braindead.select_interior"
    bl_label = "Select Interior Faces"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        report = []

        selected = cleanup.select_interior_faces(obj, report=report)

        for line in report:
            print(line)

        if selected > 0:
            self.report({'INFO'}, f"Selected {selected} interior-facing faces - review in Edit Mode")
        else:
            self.report({'INFO'}, "No interior faces found")
        return {'FINISHED'}


class BD_OT_delete_interior(Operator):
    """Delete faces that appear to be interior (facing inward toward mesh center)"""
    bl_idname = "braindead.delete_interior"
    bl_label = "Delete Interior Faces"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        report = []

        deleted = cleanup.delete_interior_faces(obj, report=report)

        for line in report:
            print(line)

        self.report({'INFO'}, f"Deleted {deleted} interior faces")
        return {'FINISHED'}


class BD_OT_flip_selected(Operator):
    """Flip normals of selected faces (Edit Mode)"""
    bl_idname = "braindead.flip_selected"
    bl_label = "Flip Selected Faces"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj and obj.type == 'MESH' and obj.mode == 'EDIT'

    def execute(self, context):
        obj = context.active_object
        report = []

        flipped = cleanup.flip_selected_faces(obj, report=report)

        for line in report:
            print(line)

        if flipped > 0:
            self.report({'INFO'}, f"Flipped {flipped} selected faces")
        else:
            self.report({'WARNING'}, "No faces selected")
        return {'FINISHED'}


class BD_OT_flip_interior(Operator):
    """Flip normals of interior-facing faces (instead of deleting)"""
    bl_idname = "braindead.flip_interior"
    bl_label = "Flip Interior Faces"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        report = []

        flipped = cleanup.flip_interior_faces(obj, report=report)

        for line in report:
            print(line)

        self.report({'INFO'}, f"Flipped {flipped} interior faces")
        return {'FINISHED'}


class BD_OT_select_similar_facing(Operator):
    """Flood-fill select connected faces with similar normal direction"""
    bl_idname = "braindead.select_similar_facing"
    bl_label = "Select Similar Facing"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj and obj.type == 'MESH' and obj.mode == 'EDIT'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        selected = cleanup.select_similar_facing(
            obj,
            angle_threshold=settings.similar_facing_angle,
            report=report
        )

        for line in report:
            print(line)

        if selected > 0:
            self.report({'INFO'}, f"Selected {selected} similar-facing faces")
        else:
            self.report({'WARNING'}, "No faces selected as seed")
        return {'FINISHED'}


class BD_OT_select_embedded(Operator):
    """Select faces embedded within regions of different-sized faces"""
    bl_idname = "braindead.select_embedded"
    bl_label = "Select Embedded Faces"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        selected = cleanup.select_embedded_faces(
            obj,
            max_verts=settings.embedded_max_verts,
            invert=settings.embedded_invert,
            report=report
        )

        for line in report:
            print(line)

        comparison = ">" if settings.embedded_invert else "<"
        if selected > 0:
            self.report({'INFO'}, f"Selected {selected} embedded faces ({comparison}{settings.embedded_max_verts} verts)")
        else:
            self.report({'INFO'}, f"No embedded faces found ({comparison}{settings.embedded_max_verts} verts)")
        return {'FINISHED'}


class BD_OT_dissolve_embedded(Operator):
    """Dissolve embedded faces (merge into neighbors)"""
    bl_idname = "braindead.dissolve_embedded"
    bl_label = "Dissolve Embedded Faces"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_cleanup
        report = []

        dissolved = cleanup.dissolve_embedded_faces(
            obj,
            max_verts=settings.embedded_max_verts,
            invert=settings.embedded_invert,
            clear_sharp=settings.embedded_clear_sharp,
            repeat=settings.embedded_repeat,
            report=report
        )

        for line in report:
            print(line)

        self.report({'INFO'}, f"Dissolved {dissolved} embedded faces")
        return {'FINISHED'}


# ============================================================================
# OPERATORS - NORMALS
# ============================================================================

class BD_OT_fix_normals(Operator):
    """Fix face normals to point outward"""
    bl_idname = "braindead.fix_normals"
    bl_label = "Fix Normals"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_normals
        report = []

        normals.fix_normals(obj, method=settings.method, threshold=settings.threshold, report=report)
        self.report({'INFO'}, "Normals fixed")
        return {'FINISHED'}


class BD_OT_verify_normals(Operator):
    """Check normal orientation"""
    bl_idname = "braindead.verify_normals"
    bl_label = "Verify Normals"

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        stats = normals.check_normal_orientation(obj)
        self.report({'INFO'}, f"Normals: {stats['outward']} out, {stats['inward']} in ({stats['inward_pct']:.1f}% inverted)")
        return {'FINISHED'}


# ============================================================================
# OPERATORS - VERTEX COLORS
# ============================================================================

class BD_OT_transfer_vertex_colors(Operator):
    """Transfer vertex colors: Click source (with colors), then Ctrl+click target (receives colors)"""
    bl_idname = "braindead.transfer_vertex_colors"
    bl_label = "Transfer Vertex Colors"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.selected_objects) >= 2 and context.active_object.type == 'MESH'

    def execute(self, context):
        # Workflow: Click source first, Ctrl+click target
        # After Ctrl+click: Active = TARGET, Other = SOURCE
        target_obj = context.active_object
        settings = context.scene.bd_colors
        source_obj = None

        for obj in context.selected_objects:
            if obj != target_obj and obj.type == 'MESH':
                source_obj = obj
                break

        if not source_obj:
            self.report({'ERROR'}, "Click source mesh (with colors), then Ctrl+click target mesh")
            return {'CANCELLED'}

        # Check if source has color attributes
        source_mesh = source_obj.data
        if not hasattr(source_mesh, 'color_attributes') or len(source_mesh.color_attributes) == 0:
            self.report({'ERROR'}, f"Source '{source_obj.name}' has no vertex colors! Bake colors first.")
            return {'CANCELLED'}

        # List available colors for info
        color_names = [a.name for a in source_mesh.color_attributes]
        print(f"[Transfer] Source '{source_obj.name}' color attributes: {color_names}")
        print(f"[Transfer] Target '{target_obj.name}' will receive colors as '{settings.output_name}'")
        print(f"[Transfer] Mode: {settings.transfer_mode}")

        report = []
        success = colors.transfer_vertex_colors(
            source_obj, target_obj,
            output_name=settings.output_name,
            mode=settings.transfer_mode,
            report=report
        )

        # Print report to console
        for line in report:
            print(line)

        if success:
            # Apply flat shading if enabled (required for solid face colors)
            if settings.apply_flat_shading and settings.transfer_mode == 'FACE':
                colors.apply_flat_shading(target_obj, report=report)

            # Weld split vertices back together
            if settings.weld_after_colors:
                merged = cleanup.merge_by_distance(target_obj, distance=0.0001, report=report)
                if merged > 0:
                    print(f"[Transfer] Welded {merged} split vertices")

            self.report({'INFO'}, f"Transferred colors from '{source_obj.name}' to '{target_obj.name}'")
            return {'FINISHED'}
        else:
            # Get the last error from report
            error_msg = "Transfer failed - check console for details"
            for line in report:
                if "WARNING" in line or "ERROR" in line:
                    error_msg = line.split("]")[-1].strip() if "]" in line else line
            self.report({'ERROR'}, error_msg)
            return {'CANCELLED'}


class BD_OT_bake_vertex_colors(Operator):
    """Bake texture to vertex colors"""
    bl_idname = "braindead.bake_vertex_colors"
    bl_label = "Bake Vertex Colors"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        report = []

        success = colors.bake_texture_to_vertex_colors(obj, report=report)
        if success:
            self.report({'INFO'}, "Vertex colors baked from texture")
            return {'FINISHED'}
        else:
            self.report({'ERROR'}, "Bake failed - check for UVs and texture")
            return {'CANCELLED'}


class BD_OT_detect_color_edges(Operator):
    """Detect and mark color boundaries as sharp edges"""
    bl_idname = "braindead.detect_color_edges"
    bl_label = "Detect Color Edges"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_colors
        report = []

        marked = colors.detect_color_edges(
            obj,
            threshold=settings.color_edge_threshold,
            source=settings.color_source,
            report=report
        )
        self.report({'INFO'}, f"Marked {marked} color boundary edges")
        return {'FINISHED'}


class BD_OT_finalize_colors(Operator):
    """Finalize vertex colors to standard name for export"""
    bl_idname = "braindead.finalize_colors"
    bl_label = "Finalize Colors"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_colors
        report = []

        colors.finalize_color_attribute(obj, target_name=settings.output_name, report=report)
        self.report({'INFO'}, f"Color attribute finalized to '{settings.output_name}'")
        return {'FINISHED'}


class BD_OT_create_color_material(Operator):
    """Create material that displays vertex colors"""
    bl_idname = "braindead.create_color_material"
    bl_label = "Create Color Material"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_colors
        report = []

        colors.create_vertex_color_material(obj, layer_name=settings.output_name, report=report)
        self.report({'INFO'}, "Vertex color material created")
        return {'FINISHED'}


class BD_OT_apply_flat_shading(Operator):
    """Apply flat shading - required for solid face colors to display correctly"""
    bl_idname = "braindead.apply_flat_shading"
    bl_label = "Apply Flat Shading"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        report = []

        colors.apply_flat_shading(obj, report=report)

        for line in report:
            print(line)

        self.report({'INFO'}, f"Applied flat shading to {obj.name}")
        return {'FINISHED'}


class BD_OT_solidify_colors(Operator):
    """Convert vertex colors to solid face colors (no blending within faces)"""
    bl_idname = "braindead.solidify_colors"
    bl_label = "Solidify Face Colors"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if not obj or obj.type != 'MESH':
            return False
        return hasattr(obj.data, 'color_attributes') and len(obj.data.color_attributes) > 0

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_colors
        report = []

        faces = colors.solidify_face_colors(
            obj,
            color_attr_name=settings.output_name if settings.output_name else None,
            method=settings.solidify_method,
            report=report
        )

        for line in report:
            print(line)

        if faces > 0:
            # Weld split vertices back together
            if settings.weld_after_colors:
                merged = cleanup.merge_by_distance(obj, distance=0.0001, report=report)
                if merged > 0:
                    print(f"[Solidify] Welded {merged} split vertices")

            self.report({'INFO'}, f"Solidified {faces:,} faces using {settings.solidify_method} method")
            return {'FINISHED'}
        else:
            self.report({'ERROR'}, "No color attribute found")
            return {'CANCELLED'}


class BD_OT_smooth_colors(Operator):
    """Smooth/blend vertex colors across the mesh"""
    bl_idname = "braindead.smooth_colors"
    bl_label = "Smooth Vertex Colors"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if not obj or obj.type != 'MESH':
            return False
        return hasattr(obj.data, 'color_attributes') and len(obj.data.color_attributes) > 0

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_colors
        report = []

        verts = colors.smooth_vertex_colors(
            obj,
            color_attr_name=settings.output_name if settings.output_name else None,
            iterations=settings.smooth_iterations,
            report=report
        )

        for line in report:
            print(line)

        if verts > 0:
            self.report({'INFO'}, f"Smoothed {verts:,} vertices ({settings.smooth_iterations} iterations)")
            return {'FINISHED'}
        else:
            self.report({'ERROR'}, "No color attribute found")
            return {'CANCELLED'}


class BD_OT_weld_faces(Operator):
    """Merge coincident vertices to reconnect faces split by color/normal operations"""
    bl_idname = "braindead.weld_faces"
    bl_label = "Weld Faces"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        report = []

        merged = cleanup.merge_by_distance(obj, distance=0.0001, report=report)

        for line in report:
            print(line)

        if merged > 0:
            self.report({'INFO'}, f"Welded {merged} vertices")
        else:
            self.report({'INFO'}, "No coincident vertices found")
        return {'FINISHED'}


# ============================================================================
# OPERATORS - EDIT MODE COLOR OPERATIONS
# ============================================================================

class BD_OT_solidify_selected(Operator):
    """Solidify colors on selected faces only (Edit Mode)"""
    bl_idname = "braindead.solidify_selected"
    bl_label = "Solidify Selected"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj and obj.type == 'MESH' and obj.mode == 'EDIT'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_colors
        report = []

        faces = colors.solidify_selected_faces(
            obj,
            color_attr_name=settings.output_name if settings.output_name else None,
            method=settings.solidify_method,
            report=report
        )

        for line in report:
            print(line)

        if faces > 0:
            self.report({'INFO'}, f"Solidified {faces} selected faces")
            return {'FINISHED'}
        else:
            self.report({'WARNING'}, "No faces selected or no color layer found")
            return {'CANCELLED'}


class BD_OT_smooth_selected(Operator):
    """Smooth colors on selected faces only (Edit Mode)"""
    bl_idname = "braindead.smooth_selected"
    bl_label = "Smooth Selected"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj and obj.type == 'MESH' and obj.mode == 'EDIT'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_colors
        report = []

        verts = colors.smooth_selected_faces(
            obj,
            color_attr_name=settings.output_name if settings.output_name else None,
            iterations=settings.smooth_iterations,
            report=report
        )

        for line in report:
            print(line)

        if verts > 0:
            self.report({'INFO'}, f"Smoothed {verts} vertices on selected faces")
            return {'FINISHED'}
        else:
            self.report({'WARNING'}, "No faces selected or no color layer found")
            return {'CANCELLED'}


class BD_OT_flat_shading_selected(Operator):
    """Apply flat shading to selected faces only (Edit Mode)"""
    bl_idname = "braindead.flat_shading_selected"
    bl_label = "Flat Shading Selected"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj and obj.type == 'MESH' and obj.mode == 'EDIT'

    def execute(self, context):
        obj = context.active_object
        report = []

        changed = colors.apply_flat_shading_selected(obj, report=report)

        for line in report:
            print(line)

        self.report({'INFO'}, f"Set {changed} faces to flat shading")
        return {'FINISHED'}


class BD_OT_smooth_shading_selected(Operator):
    """Apply smooth shading to selected faces only (Edit Mode)"""
    bl_idname = "braindead.smooth_shading_selected"
    bl_label = "Smooth Shading Selected"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj and obj.type == 'MESH' and obj.mode == 'EDIT'

    def execute(self, context):
        obj = context.active_object
        report = []

        changed = colors.apply_smooth_shading_selected(obj, report=report)

        for line in report:
            print(line)

        self.report({'INFO'}, f"Set {changed} faces to smooth shading")
        return {'FINISHED'}


class BD_OT_convert_color_domain(Operator):
    """Convert color attribute domain (Corner/Vertex)"""
    bl_idname = "braindead.convert_color_domain"
    bl_label = "Convert Color Domain"
    bl_options = {'REGISTER', 'UNDO'}

    target_domain: EnumProperty(
        name="Target Domain",
        items=[
            ('CORNER', "Corner (Per Face-Corner)", "Each face corner has its own color - allows solid faces"),
            ('POINT', "Vertex (Per Vertex)", "Each vertex has one color - always blends across faces"),
        ],
        default='CORNER'
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if not obj or obj.type != 'MESH':
            return False
        return hasattr(obj.data, 'color_attributes') and len(obj.data.color_attributes) > 0

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_colors
        report = []

        success = colors.convert_color_domain(
            obj,
            target_domain=self.target_domain,
            color_attr_name=settings.output_name if settings.output_name else None,
            report=report
        )

        for line in report:
            print(line)

        if success:
            self.report({'INFO'}, f"Converted to {self.target_domain} domain")
            return {'FINISHED'}
        else:
            self.report({'ERROR'}, "Conversion failed")
            return {'CANCELLED'}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)


class BD_OT_paint_faces(Operator):
    """Paint selected faces with the current paint color (Edit Mode)"""
    bl_idname = "braindead.paint_faces"
    bl_label = "Paint Selected Faces"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj and obj.type == 'MESH' and obj.mode == 'EDIT'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_colors
        report = []

        color = tuple(settings.paint_color)
        faces = colors.paint_selected_faces(
            obj,
            color=color,
            color_attr_name=settings.output_name if settings.output_name else None,
            report=report
        )

        for line in report:
            print(line)

        if faces > 0:
            self.report({'INFO'}, f"Painted {faces} faces")
            return {'FINISHED'}
        else:
            self.report({'WARNING'}, "No faces selected or no color layer found")
            return {'CANCELLED'}


class BD_OT_sample_color(Operator):
    """Sample color from the selected face (Edit Mode) - Eye Dropper"""
    bl_idname = "braindead.sample_color"
    bl_label = "Sample Face Color"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj and obj.type == 'MESH' and obj.mode == 'EDIT'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_colors
        report = []

        color = colors.sample_face_color(obj, report=report)

        for line in report:
            print(line)

        if color:
            settings.paint_color = color
            self.report({'INFO'}, f"Sampled color: ({color[0]:.2f}, {color[1]:.2f}, {color[2]:.2f})")
            return {'FINISHED'}
        else:
            self.report({'WARNING'}, "No face selected or no color layer found")
            return {'CANCELLED'}


class BD_OT_use_favorite_color(Operator):
    """Use a favorite color as the paint color"""
    bl_idname = "braindead.use_favorite_color"
    bl_label = "Use Favorite"
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty(name="Favorite Index", default=1, min=1, max=8)

    def execute(self, context):
        settings = context.scene.bd_colors

        # Get the favorite color by index
        color = getattr(settings, f"favorite_color_{self.index}", None)
        if color:
            settings.paint_color = tuple(color)
            self.report({'INFO'}, f"Using favorite color {self.index}")
            return {'FINISHED'}
        return {'CANCELLED'}


class BD_OT_save_favorite_color(Operator):
    """Save current paint color as a favorite"""
    bl_idname = "braindead.save_favorite_color"
    bl_label = "Save to Favorite"
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty(name="Favorite Index", default=1, min=1, max=8)

    def execute(self, context):
        settings = context.scene.bd_colors

        # Set the favorite color by index
        setattr(settings, f"favorite_color_{self.index}", tuple(settings.paint_color))
        self.report({'INFO'}, f"Saved to favorite {self.index}")
        return {'FINISHED'}


# ============================================================================
# OPERATORS - UEFN PIPELINE (Placeholder - needs scripts imported)
# ============================================================================

class BD_OT_uefn_setup_project(Operator):
    """Create the unified Character project collection structure
    (Face + Body donors, Characters/<Name>/{Head,Body,Export}, _PartsLibrary,
    _Reference). Calls the same setup as Face Base Pipeline -- both buttons
    produce the same scaffold because body + face are one process."""
    bl_idname = "braindead.uefn_setup_project"
    bl_label = "Setup New Project"
    bl_options = {'REGISTER'}

    def execute(self, context):
        # Use the face base project name (shared) -- defaults to "NewCharacter"
        name = (context.scene.bd_facebase.project_name or "NewCharacter").strip()
        try:
            _setup_character_project(context, name)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        self.report({'INFO'},
                    f"Character '{name}' project ready (face + body collections created)")
        return {'FINISHED'}


class BD_OT_uefn_convert(Operator):
    """Convert mesh to UEFN skeleton"""
    bl_idname = "braindead.uefn_convert"
    bl_label = "Convert to UEFN"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        # TODO: Import and run Pipeline_v31
        self.report({'WARNING'}, "UEFN conversion - run scripts/uefn_pipeline/Pipeline_v31.py")
        return {'CANCELLED'}


class BD_OT_uefn_modular_body(Operator):
    """Attach modular body parts"""
    bl_idname = "braindead.uefn_modular_body"
    bl_label = "Modular Body"
    bl_options = {'REGISTER', 'UNDO'}

    mode: EnumProperty(
        name="Mode",
        items=[
            ('hands', "Hands", "Attach detailed hand meshes"),
            ('feet', "Feet", "Attach detailed foot meshes"),
            ('head', "Head", "Separate head from body"),
            ('all', "All", "Run all operations"),
        ],
        default='all'
    )

    def execute(self, context):
        # TODO: Import and run ModularBody_v1
        self.report({'WARNING'}, f"Modular body ({self.mode}) - run scripts/uefn_pipeline/ModularBody_v1.py")
        return {'CANCELLED'}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)


class BD_OT_uefn_segmentation(Operator):
    """Create body segments"""
    bl_idname = "braindead.uefn_segmentation"
    bl_label = "Body Segmentation"
    bl_options = {'REGISTER', 'UNDO'}

    mode: EnumProperty(
        name="Mode",
        items=[
            ('ALL', "Materials + UVs", "Create materials and UV islands"),
            ('MATERIALS', "Materials Only", "Create segment materials"),
            ('UV_ISLANDS', "UV Islands", "Create UV seams and unwrap"),
            ('SEAMS_ONLY', "Seams Only", "Just mark seams"),
        ],
        default='ALL'
    )

    def execute(self, context):
        # TODO: Import and run Segmentation_v1
        self.report({'WARNING'}, f"Segmentation ({self.mode}) - run scripts/uefn_pipeline/Segmentation_v1.py")
        return {'CANCELLED'}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)


class BD_OT_uefn_export(Operator):
    """Export for UEFN"""
    bl_idname = "braindead.uefn_export"
    bl_label = "Export UEFN FBX"
    bl_options = {'REGISTER'}

    def execute(self, context):
        # TODO: Import and run ExportUEFN_v1
        self.report({'WARNING'}, "UEFN export - run scripts/uefn_pipeline/ExportUEFN_v1.py")
        return {'CANCELLED'}


# ============================================================================
# OPERATORS - TEXTURE PROJECT
# ============================================================================

class BD_OT_texture_project(Operator):
    """Project images to texture"""
    bl_idname = "braindead.texture_project"
    bl_label = "Project to Texture"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        settings = context.scene.bd_texture_project
        # TODO: Import and run TextureProject_v1
        self.report({'WARNING'}, "Texture projection - run scripts/vertex_colors/TextureProject_v1.py")
        return {'CANCELLED'}


class BD_OT_list_images(Operator):
    """List available images in Blender"""
    bl_idname = "braindead.list_images"
    bl_label = "List Images"

    def execute(self, context):
        images = [img.name for img in bpy.data.images if img.type == 'IMAGE' and img.size[0] > 0]
        if images:
            self.report({'INFO'}, f"Images: {', '.join(images)}")
        else:
            self.report({'WARNING'}, "No images loaded")
        return {'FINISHED'}


# ============================================================================
# OPERATORS - MASK COLORS
# ============================================================================

class BD_OT_analyze_colors(Operator):
    """Analyze vertex color distribution and report statistics"""
    bl_idname = "braindead.analyze_colors"
    bl_label = "Analyze Colors"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_mask
        report = []

        try:
            colors_by_loop, colors_list = masks.extract_vertex_colors(
                obj, layer_name=settings.input_layer, report=report
            )
            stats = masks.analyze_color_distribution(colors_list, report=report)
        except RuntimeError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        for line in report:
            print(line)

        unique_count = len(stats)
        self.report({'INFO'}, f"Found {unique_count} unique colors (see console)")
        return {'FINISHED'}


class BD_OT_auto_mask(Operator):
    """Generate mask layer using k-means color clustering"""
    bl_idname = "braindead.auto_mask"
    bl_label = "Auto Mask"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_mask
        report = []

        channel_mapping = {
            "BASE": settings.base_rank,
            "PRIMARY": settings.primary_rank,
            "SECONDARY": settings.secondary_rank,
            "ACCENT": settings.accent_rank,
            "EMISSIVE": settings.emissive_rank,
        }

        try:
            masks.auto_mask(
                obj,
                num_clusters=settings.num_clusters,
                face_based=settings.face_based,
                face_method=settings.face_method,
                channel_mapping=channel_mapping,
                output_name=settings.output_layer,
                delete_source=settings.delete_source,
                create_debug_mat=settings.create_debug_mat,
                input_layer=settings.input_layer,
                report=report
            )
        except RuntimeError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        for line in report:
            print(line)

        self.report({'INFO'}, f"Created mask layer '{settings.output_layer}'")
        return {'FINISHED'}


class BD_OT_manual_mask(Operator):
    """Assign matching colors to a specific mask channel"""
    bl_idname = "braindead.manual_mask"
    bl_label = "Assign Color"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_mask
        report = []

        try:
            colors_by_loop, _ = masks.extract_vertex_colors(
                obj, layer_name=settings.input_layer, report=report
            )
        except RuntimeError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        pick_color = (settings.manual_color[0], settings.manual_color[1], settings.manual_color[2])

        # Find matching loops
        matched_assignments = {}
        for loop_idx, color in colors_by_loop.items():
            dist = masks.color_distance(color, pick_color)
            if dist <= settings.tolerance:
                matched_assignments[loop_idx] = settings.manual_channel

        if not matched_assignments:
            self.report({'WARNING'}, "No vertices matched within tolerance")
            return {'CANCELLED'}

        # Get or create mask layer
        mesh = obj.data
        mask_attr = mesh.color_attributes.get(settings.output_layer)
        if not mask_attr:
            mask_attr = mesh.color_attributes.new(
                name=settings.output_layer,
                type='BYTE_COLOR',
                domain='CORNER'
            )

        # Only update matched loops (preserve existing)
        for loop_idx, channel in matched_assignments.items():
            mask_color = masks.CHANNEL_COLORS.get(channel, (0, 0, 0, 0))
            mask_attr.data[loop_idx].color = mask_color

        mesh.update()
        bpy.context.view_layer.update()

        self.report({'INFO'}, f"Assigned {len(matched_assignments)} loops to {settings.manual_channel}")
        return {'FINISHED'}


class BD_OT_clear_mask(Operator):
    """Reset all mask values to (0,0,0,0) BASE"""
    bl_idname = "braindead.clear_mask"
    bl_label = "Clear Mask"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_mask
        report = []

        masks.clear_mask(obj, output_name=settings.output_layer, report=report)

        for line in report:
            print(line)

        self.report({'INFO'}, f"Cleared mask layer '{settings.output_layer}'")
        return {'FINISHED'}


class BD_OT_mask_from_material(Operator):
    """Map material slots to mask channels by index order"""
    bl_idname = "braindead.mask_from_material"
    bl_label = "Material Mask"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj and obj.type == 'MESH' and len(obj.data.materials) > 0

    def execute(self, context):
        obj = context.active_object
        settings = context.scene.bd_mask
        report = []

        loop_assignments = masks.assign_by_material(obj, material_map=None, report=report)
        masks.create_mask_vertex_colors(
            obj, loop_assignments,
            output_name=settings.output_layer, report=report
        )

        if settings.create_debug_mat:
            masks.create_mask_debug_material(obj, output_name=settings.output_layer, report=report)

        for line in report:
            print(line)

        self.report({'INFO'}, f"Created mask from {len(obj.data.materials)} material slots")
        return {'FINISHED'}


# ============================================================================
# OPERATORS - UTILS
# ============================================================================

class BD_OT_debug_bones(Operator):
    """Debug bone orientations"""
    bl_idname = "braindead.debug_bones"
    bl_label = "Debug Bone Axes"

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'ARMATURE'

    def execute(self, context):
        # TODO: Import and run debug_bone_axes
        self.report({'WARNING'}, "Debug bones - run scripts/utils/debug_bone_axes.py")
        return {'CANCELLED'}


class BD_OT_check_hierarchy(Operator):
    """Check export hierarchy"""
    bl_idname = "braindead.check_hierarchy"
    bl_label = "Check Hierarchy"

    def execute(self, context):
        # Print hierarchy of Export collection
        export_col = bpy.data.collections.get("Export")
        if not export_col:
            self.report({'WARNING'}, "No 'Export' collection found")
            return {'CANCELLED'}

        def print_obj(obj, indent=0):
            prefix = "  " * indent
            print(f"{prefix}{obj.name} [{obj.type}]")
            for child in obj.children:
                print_obj(child, indent + 1)

        print("=== EXPORT HIERARCHY ===")
        for obj in export_col.objects:
            if obj.parent is None:
                print_obj(obj)

        self.report({'INFO'}, "Hierarchy printed to console")
        return {'FINISHED'}


class BD_OT_mesh_stats(Operator):
    """Show mesh statistics"""
    bl_idname = "braindead.mesh_stats"
    bl_label = "Mesh Stats"

    @classmethod
    def poll(cls, context):
        return context.active_object and context.active_object.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data

        stats = (
            f"Mesh: {obj.name}\n"
            f"Vertices: {len(mesh.vertices):,}\n"
            f"Edges: {len(mesh.edges):,}\n"
            f"Faces: {len(mesh.polygons):,}\n"
            f"Materials: {len(mesh.materials)}\n"
            f"UV Layers: {len(mesh.uv_layers)}\n"
        )

        if hasattr(mesh, 'color_attributes'):
            stats += f"Color Attributes: {len(mesh.color_attributes)}"
            for attr in mesh.color_attributes:
                stats += f"\n  - {attr.name} ({attr.domain})"

        print(stats)
        self.report({'INFO'}, f"Stats printed to console ({len(mesh.polygons):,} faces)")
        return {'FINISHED'}


# ============================================================================
# PANELS
# ============================================================================

class BD_PT_main(Panel):
    """BrainDead Tools Main Panel"""
    bl_label = "BrainDead Tools"
    bl_idname = "BD_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BrainDead'

    def draw(self, context):
        layout = self.layout
        obj = context.active_object

        if obj and obj.type == 'MESH':
            box = layout.box()
            box.label(text=f"{obj.name}", icon='MESH_DATA')
            row = box.row()
            row.label(text=f"V: {len(obj.data.vertices):,}")
            row.label(text=f"F: {len(obj.data.polygons):,}")
            layout.operator("braindead.mesh_stats", icon='INFO')
        elif obj and obj.type == 'ARMATURE':
            box = layout.box()
            box.label(text=f"{obj.name}", icon='ARMATURE_DATA')
            box.label(text=f"Bones: {len(obj.data.bones)}")
        else:
            layout.label(text="Select a mesh or armature", icon='INFO')


class BD_PT_decimate(Panel):
    """Decimation Panel"""
    bl_label = "Decimation"
    bl_idname = "BD_PT_decimate"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BrainDead'
    bl_parent_id = "BD_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.bd_decimate

        layout.prop(settings, "target_faces")
        layout.prop(settings, "planar_angle")
        layout.prop(settings, "sharp_angle")
        layout.prop(settings, "preserve_boundaries")

        layout.separator()
        layout.operator("braindead.decimate_full", icon='MOD_DECIM')

        row = layout.row(align=True)
        row.operator("braindead.planar_decimate", text="Planar")
        row.operator("braindead.collapse_decimate", text="Collapse")

        layout.operator("braindead.mark_sharp_edges", icon='EDGESEL')


class BD_PT_remesh(Panel):
    """Remesh Panel"""
    bl_label = "Remesh"
    bl_idname = "BD_PT_remesh"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BrainDead'
    bl_parent_id = "BD_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.bd_remesh

        layout.prop(settings, "mode")

        if settings.mode == 'SHARP':
            layout.prop(settings, "octree_depth")
            layout.prop(settings, "sharpness")
        elif settings.mode in ('VOXEL', 'VOXEL_HIGH', 'QUAD'):
            layout.prop(settings, "target_polys")
            if settings.mode == 'VOXEL':
                layout.prop(settings, "voxel_size")

        layout.separator()
        layout.operator("braindead.remesh", icon='MOD_REMESH')


class BD_PT_cleanup(Panel):
    """Cleanup Panel"""
    bl_label = "Cleanup"
    bl_idname = "BD_PT_cleanup"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BrainDead'
    bl_parent_id = "BD_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.bd_cleanup

        # Quick Actions - Most Common Operations
        box = layout.box()
        box.label(text="Quick Actions", icon='AUTO')
        box.operator("braindead.keep_largest_island", text="Keep Largest Only", icon='SNAP_FACE')

        # Smart Cleanup Section
        box = layout.box()
        box.label(text="Smart Cleanup", icon='BRUSH_DATA')

        # Operations checkboxes (2 columns)
        row = box.row()
        col1 = row.column(align=True)
        col2 = row.column(align=True)

        col1.prop(settings, "smart_remove_loose", text="Loose Geom")
        col1.prop(settings, "smart_remove_islands", text="Small Islands")
        col1.prop(settings, "smart_merge_vertices", text="Merge Verts")
        col1.prop(settings, "smart_fill_holes", text="Fill Holes")

        col2.prop(settings, "smart_fix_normals", text="Fix Normals")
        col2.prop(settings, "smart_dissolve_embedded", text="Dissolve Embedded")
        col2.prop(settings, "smart_triangulate_ngons", text="Triangulate N-gons")

        # Conditional settings
        col = box.column(align=True)
        if settings.smart_merge_vertices:
            col.prop(settings, "merge_distance", text="Merge Dist")
        if settings.smart_fill_holes:
            col.prop(settings, "smart_fill_max_sides", text="Max Hole Sides")
        if settings.smart_triangulate_ngons:
            col.prop(settings, "smart_ngon_threshold", text="N-gon Threshold")
        if settings.smart_remove_islands:
            row = col.row(align=True)
            row.prop(settings, "island_threshold", text="Min Faces")
            row.prop(settings, "island_keep_largest", toggle=True, text="Keep Largest")

        box.operator("braindead.smart_cleanup", text="Run Smart Cleanup", icon='PLAY')

        # Interior Faces (inward-facing)
        box = layout.box()
        box.label(text="Interior Faces", icon='NORMALS_FACE')
        row = box.row(align=True)
        row.operator("braindead.select_interior", text="Select", icon='RESTRICT_SELECT_OFF')
        row.operator("braindead.flip_interior", text="Flip", icon='NORMALS_FACE')
        row.operator("braindead.delete_interior", text="Delete", icon='X')
        # Select similar + flip selected (edit mode only)
        obj = context.active_object
        if obj and obj.mode == 'EDIT':
            row = box.row(align=True)
            row.prop(settings, "similar_facing_angle")
            row.operator("braindead.select_similar_facing", text="Select Similar", icon='SELECT_EXTEND')
            box.operator("braindead.flip_selected", text="Flip Selected", icon='NORMALS_FACE')

        # Merge Vertices
        box = layout.box()
        box.label(text="Merge Vertices", icon='AUTOMERGE_ON')
        box.prop(settings, "merge_distance")
        box.operator("braindead.merge_vertices", text="Merge by Distance", icon='AUTOMERGE_ON')

        # Embedded Faces (faces breaking up regions of different-sized faces)
        box = layout.box()
        box.label(text="Embedded Faces", icon='SNAP_FACE_CENTER')
        col = box.column(align=True)
        col.prop(settings, "embedded_max_verts")
        col.prop(settings, "embedded_invert", toggle=True)
        row = col.row(align=True)
        row.prop(settings, "embedded_clear_sharp", toggle=True)
        row.prop(settings, "embedded_repeat", toggle=True)
        row = box.row(align=True)
        row.operator("braindead.select_embedded", text="Select", icon='RESTRICT_SELECT_OFF')
        row.operator("braindead.dissolve_embedded", text="Dissolve", icon='X')

        # Loose Geometry Section
        box = layout.box()
        box.label(text="Loose Geometry", icon='OUTLINER_OB_POINTCLOUD')

        col = box.column(align=True)
        col.prop(settings, "remove_loose_verts")
        col.prop(settings, "remove_loose_edges")
        col.prop(settings, "remove_loose_faces")

        row = box.row(align=True)
        row.operator("braindead.select_loose", text="Select", icon='RESTRICT_SELECT_OFF')
        row.operator("braindead.remove_loose", text="Remove", icon='X')

        # Mesh Islands Section
        box = layout.box()
        box.label(text="Mesh Islands", icon='MESH_ICOSPHERE')

        col = box.column(align=True)
        col.prop(settings, "island_threshold")
        row = col.row(align=True)
        row.prop(settings, "island_invert", toggle=True)
        row.prop(settings, "island_keep_largest", toggle=True)

        row = box.row(align=True)
        row.operator("braindead.select_small_islands", text="Select", icon='RESTRICT_SELECT_OFF')
        row.operator("braindead.remove_small_islands", text="Remove", icon='X')

        # N-gon Section
        box = layout.box()
        box.label(text="N-gons", icon='MESH_PLANE')

        col = box.column(align=True)
        col.prop(settings, "ngon_max_verts")
        col.prop(settings, "ngon_invert", toggle=True)
        col.prop(settings, "ngon_method")

        row = box.row(align=True)
        row.operator("braindead.select_ngons", text="Select", icon='RESTRICT_SELECT_OFF')
        row.operator("braindead.handle_ngons", text="Process", icon='MOD_TRIANGULATE')

        box.operator("braindead.ngon_stats", text="Statistics", icon='INFO')

        # Basic Cleanup Section (expanded)
        box = layout.box()
        box.label(text="Mesh Repair", icon='TOOL_SETTINGS')

        col = box.column(align=True)
        col.prop(settings, "fill_holes")
        if settings.fill_holes:
            col.prop(settings, "fill_holes_max_sides")

        col = box.column(align=True)
        col.prop(settings, "remove_internal")
        if settings.remove_internal:
            col.prop(settings, "internal_method")

        col = box.column(align=True)
        col.prop(settings, "fix_manifold")
        if settings.fix_manifold:
            col.prop(settings, "aggressive_manifold")

        box.operator("braindead.full_cleanup", text="Full Repair", icon='MODIFIER')

        row = box.row(align=True)
        row.operator("braindead.fill_holes", text="Holes")
        row.operator("braindead.remove_internal", text="Internal")

        row = box.row(align=True)
        row.operator("braindead.fix_manifold", text="Manifold")
        row.operator("braindead.triangulate", text="Triangulate")

        # Edge Marking Section (Sharp & Crease)
        box = layout.box()
        box.label(text="Edge Marking", icon='MOD_EDGESPLIT')

        col = box.column(align=True)
        col.prop(settings, "edge_mark_type")
        if settings.edge_mark_type in ('CREASE', 'BOTH'):
            col.prop(settings, "edge_crease_value")
        col.prop(settings, "edge_mark_mode")

        # Color threshold + button
        row = box.row(align=True)
        row.prop(settings, "edge_color_threshold", text="Color")
        row.operator("braindead.mark_edges_from_colors", text="Mark", icon='COLOR')

        # Angle threshold + button
        row = box.row(align=True)
        row.prop(settings, "edge_angle_threshold", text="Angle")
        row.operator("braindead.mark_edges_from_angle", text="Mark", icon='DRIVER_ROTATIONAL_DIFFERENCE')

        box.label(text="Convert:")
        row = box.row(align=True)
        row.operator("braindead.convert_sharp_to_crease", text="Sharp→Crease", icon='FORWARD')
        row.operator("braindead.convert_crease_to_sharp", text="Crease→Sharp", icon='BACK')

        box.operator("braindead.clear_edge_marks", text="Clear All Marks", icon='X')


class BD_PT_normals(Panel):
    """Normals Panel"""
    bl_label = "Normals"
    bl_idname = "BD_PT_normals"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BrainDead'
    bl_parent_id = "BD_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.bd_normals

        layout.prop(settings, "method")
        layout.prop(settings, "threshold")

        layout.separator()
        row = layout.row(align=True)
        row.operator("braindead.fix_normals", icon='NORMALS_FACE')
        row.operator("braindead.verify_normals", text="", icon='ZOOM_ALL')


class BD_PT_colors(Panel):
    """Vertex Colors Panel"""
    bl_label = "Vertex Colors"
    bl_idname = "BD_PT_colors"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BrainDead'
    bl_parent_id = "BD_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.bd_colors

        layout.prop(settings, "output_name")

        layout.separator()
        layout.label(text="Transfer:", icon='BRUSH_DATA')

        # Show source/target info
        # Workflow: Click source first, Ctrl+click target
        # After Ctrl+click: Active = TARGET, Other = SOURCE
        box = layout.box()
        active = context.active_object
        other_selected = [o for o in context.selected_objects if o.type == 'MESH' and o != active]

        # Source = other selected (should have colors)
        if other_selected:
            source = other_selected[0]
            has_colors = hasattr(source.data, 'color_attributes') and len(source.data.color_attributes) > 0
            if has_colors:
                color_names = [a.name for a in source.data.color_attributes]
                box.label(text=f"Source: {source.name}", icon='BRUSH_DATA')
                box.label(text=f"  Colors: {', '.join(color_names)}")
            else:
                box.label(text=f"Source: {source.name} (NO COLORS!)", icon='ERROR')
        else:
            box.label(text="Source: (click mesh with colors first)", icon='BRUSH_DATA')

        # Target = active object (receives colors)
        if active and active.type == 'MESH':
            box.label(text=f"Target: {active.name}", icon='FORWARD')
        else:
            box.label(text="Target: (then Ctrl+click target)", icon='FORWARD')

        layout.prop(settings, "transfer_mode")
        if settings.transfer_mode == 'FACE':
            layout.prop(settings, "apply_flat_shading")
        layout.prop(settings, "weld_after_colors")
        layout.operator("braindead.transfer_vertex_colors", icon='UV_SYNC_SELECT')

        layout.separator()
        layout.label(text="Bake:")
        layout.operator("braindead.bake_vertex_colors", icon='TEXTURE')

        # Solidify / Smooth section
        layout.separator()

        # Check if in edit mode for selected-only operations
        obj = context.active_object
        in_edit_mode = obj and obj.mode == 'EDIT'

        if in_edit_mode:
            layout.label(text="Edit Mode (Selected Faces):", icon='EDITMODE_HLT')

            # Paint section
            box = layout.box()
            box.label(text="Paint:", icon='BRUSH_DATA')
            row = box.row(align=True)
            row.prop(settings, "paint_color", text="")
            row.operator("braindead.sample_color", text="", icon='EYEDROPPER')
            row.operator("braindead.paint_faces", text="Paint")

            # Favorite colors - 2 rows of 4
            row = box.row(align=True)
            for i in range(1, 5):
                col = row.column(align=True)
                col.prop(settings, f"favorite_color_{i}", text="")
                op = col.operator("braindead.use_favorite_color", text="", icon='FORWARD')
                op.index = i
            row = box.row(align=True)
            for i in range(5, 9):
                col = row.column(align=True)
                col.prop(settings, f"favorite_color_{i}", text="")
                op = col.operator("braindead.use_favorite_color", text="", icon='FORWARD')
                op.index = i

            # Save to favorite
            row = box.row(align=True)
            row.label(text="Save to:")
            for i in range(1, 9):
                op = row.operator("braindead.save_favorite_color", text=str(i))
                op.index = i

            layout.separator()

            # Solidify/Smooth section
            row = layout.row(align=True)
            row.prop(settings, "solidify_method", text="")
            row.operator("braindead.solidify_selected", text="Solidify")

            row = layout.row(align=True)
            row.prop(settings, "smooth_iterations", text="Iterations")
            row.operator("braindead.smooth_selected", text="Smooth")

            row = layout.row(align=True)
            row.operator("braindead.flat_shading_selected", text="Flat", icon='MESH_PLANE')
            row.operator("braindead.smooth_shading_selected", text="Smooth", icon='SMOOTHCURVE')

        else:
            layout.label(text="Adjust Colors (Whole Mesh):", icon='MOD_SMOOTH')

            row = layout.row(align=True)
            row.prop(settings, "solidify_method", text="")
            row.operator("braindead.solidify_colors", text="Solidify")

            row = layout.row(align=True)
            row.prop(settings, "smooth_iterations", text="Iterations")
            row.operator("braindead.smooth_colors", text="Smooth")

            layout.operator("braindead.apply_flat_shading", text="Apply Flat Shading", icon='MESH_PLANE')

        # Domain conversion (works in both modes but requires object mode)
        layout.separator()
        layout.label(text="Color Domain:")
        layout.operator("braindead.convert_color_domain", text="Convert Domain", icon='MOD_DATA_TRANSFER')

        layout.separator()
        layout.label(text="Edge Detection:")
        layout.prop(settings, "color_source")
        layout.prop(settings, "color_edge_threshold")
        layout.operator("braindead.detect_color_edges", icon='EDGESEL')

        layout.separator()
        row = layout.row(align=True)
        row.operator("braindead.weld_faces", text="Weld", icon='AUTOMERGE_ON')
        row.operator("braindead.finalize_colors", text="Finalize")
        row.operator("braindead.create_color_material", text="Material")


class BD_PT_uefn(Panel):
    """UEFN Pipeline Panel"""
    bl_label = "UEFN Pipeline"
    bl_idname = "BD_PT_uefn"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BrainDead'
    bl_parent_id = "BD_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.bd_uefn

        box = layout.box()
        box.label(text="New Project:", icon='ADD')
        box.operator("braindead.uefn_setup_project", icon='COLLECTION_NEW')

        layout.separator()
        box = layout.box()
        box.label(text="Collections:", icon='OUTLINER_COLLECTION')
        box.prop_search(settings, "source_collection", bpy.data, "collections", icon='ARMATURE_DATA')
        box.prop_search(settings, "target_collection", bpy.data, "collections", icon='OUTLINER_OB_MESH')
        box.prop_search(settings, "export_collection", bpy.data, "collections", icon='EXPORT')

        layout.separator()
        layout.label(text="Pipeline:")
        layout.operator("braindead.uefn_convert", icon='ARMATURE_DATA')
        layout.operator("braindead.uefn_modular_body", icon='MOD_BUILD')
        layout.operator("braindead.uefn_segmentation", icon='UV_FACESEL')
        layout.operator("braindead.uefn_export", icon='EXPORT')

        layout.separator()
        layout.label(text="Utils:")
        layout.operator("braindead.check_hierarchy", icon='OUTLINER')
        layout.operator("braindead.debug_bones", icon='BONE_DATA')


class BD_PT_texture_project(Panel):
    """Texture Projection Panel"""
    bl_label = "Texture Project"
    bl_idname = "BD_PT_texture_project"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BrainDead'
    bl_parent_id = "BD_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.bd_texture_project

        layout.operator("braindead.list_images", icon='IMAGE_DATA')

        layout.separator()
        layout.label(text="View Images:")
        layout.prop(settings, "front_image")
        layout.prop(settings, "back_image")
        layout.prop(settings, "left_image")
        layout.prop(settings, "right_image")

        layout.separator()
        layout.prop(settings, "output_resolution")
        layout.prop(settings, "uv_margin")

        layout.separator()
        layout.operator("braindead.texture_project", icon='TEXTURE')


class BD_PT_masks(Panel):
    """Mask Colors Panel"""
    bl_label = "Mask Colors"
    bl_idname = "BD_PT_masks"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BrainDead'
    bl_parent_id = "BD_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.bd_mask

        # Mode selector
        layout.prop(settings, "mode")

        # Input/Output layers
        row = layout.row(align=True)
        row.prop(settings, "input_layer")
        row.prop(settings, "output_layer")

        layout.separator()

        # Mode-specific settings
        if settings.mode == 'AUTO_MASK':
            box = layout.box()
            box.label(text="Auto Settings", icon='PARTICLES')
            box.prop(settings, "num_clusters")

            row = box.row()
            row.prop(settings, "face_based")
            sub = row.row()
            sub.enabled = settings.face_based
            sub.prop(settings, "face_method", text="")

            # Channel rank assignments
            col = box.column(align=True)
            col.label(text="Channel Ranks:")
            row = col.row(align=True)
            row.prop(settings, "base_rank")
            row.prop(settings, "primary_rank")
            row = col.row(align=True)
            row.prop(settings, "secondary_rank")
            row.prop(settings, "accent_rank")
            row = col.row(align=True)
            row.prop(settings, "emissive_rank")

        elif settings.mode == 'MANUAL':
            box = layout.box()
            box.label(text="Manual Settings", icon='EYEDROPPER')
            box.prop(settings, "manual_color")
            box.prop(settings, "tolerance")
            box.prop(settings, "manual_channel")
            box.operator("braindead.manual_mask", icon='CHECKMARK')

        elif settings.mode == 'MATERIAL':
            box = layout.box()
            box.label(text="Material Mapping", icon='MATERIAL')
            box.label(text="Slot 0=Base, 1=Primary, 2=Secondary, 3=Accent")

        layout.separator()

        # Options
        row = layout.row()
        row.prop(settings, "create_debug_mat")
        row.prop(settings, "delete_source")

        layout.separator()

        # Action buttons
        row = layout.row(align=True)
        row.operator("braindead.analyze_colors", text="Analyze", icon='VIEWZOOM')
        row.operator("braindead.auto_mask", text="Auto Mask", icon='MOD_MASK')
        row = layout.row(align=True)
        row.operator("braindead.clear_mask", text="Clear", icon='X')
        row.operator("braindead.mask_from_material", text="Material Mask", icon='MATERIAL')


# ============================================================================
# OPERATORS - FACE BASE PIPELINE (Fortnite-compatible character rigging)
# ============================================================================
# These wrap the standalone scripts in scripts/face_base_pipeline/. They
# load each script fresh on execution so iteration on the scripts doesn't
# require a Blender restart.

# Pipeline scripts location.
#
# This addon is a public wrapper. The pipeline scripts it drives are not
# shipped in this repo. Provide them at one of the locations below.
#
# Resolution order:
#   1. STUDIO_PIPELINE_DIR env var
#   2. ../scripts/face_base_pipeline/ relative to this file (place scripts in
#      the repository `scripts/face_base_pipeline/` directory)
#
# If neither location has the expected scripts, the Face Base Pipeline operators
# will show a friendly error message rather than crashing on import.
def _resolve_face_base_dir():
    env_dir = os.environ.get("STUDIO_PIPELINE_DIR")
    if env_dir and os.path.isdir(env_dir):
        return os.path.normpath(env_dir)
    # Fallback: addon-relative (public-repo default; ships empty)
    return os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "scripts", "face_base_pipeline",
    ))

_FACE_BASE_DIR = _resolve_face_base_dir()


def _face_base_scripts_available(script_name="face_base_apply.py"):
    """Quick check whether the pipeline scripts are reachable."""
    return os.path.exists(os.path.join(_FACE_BASE_DIR, script_name))


def _report_pipeline_missing(self):
    """Standard report when an operator runs but pipeline scripts aren't set up."""
    self.report({'ERROR'},
        f"Face Base Pipeline scripts not found at {_FACE_BASE_DIR}. "
        f"Set the STUDIO_PIPELINE_DIR environment variable to the directory "
        f"containing your pipeline scripts (face_base_apply.py, "
        f"calibrate_faceplate_uv.py, etc.), or copy your scripts to that path. "
        f"See <addon>/scripts/face_base_pipeline/README.md for details.")


def _run_face_base_script(script_name, fn_name, config_override=None):
    """Exec a script in scripts/face_base_pipeline/ and call its entry function.
    Returns whatever the function returns. Raises on script errors."""
    path = os.path.join(_FACE_BASE_DIR, script_name)
    ns = {"__file__": path, "__name__": "__face_base_invoked__"}
    exec(compile(open(path).read(), script_name, 'exec'), ns)
    cfg = dict(ns["CONFIG"])
    if config_override:
        cfg.update(config_override)
    return ns[fn_name](cfg)


# ----- Collection-driven donor resolution -----
def _find_in_collection(coll_name, obj_type):
    """Return the name of the first object of obj_type inside `coll_name`,
    searching child collections recursively. Returns None if missing."""
    coll = bpy.data.collections.get(coll_name)
    if coll is None:
        return None
    for o in coll.objects:
        if o.type == obj_type:
            return o.name
    for child in coll.children:
        r = _find_in_collection(child.name, obj_type)
        if r:
            return r
    return None


def _facebase_overrides(scene):
    """Build a CONFIG override dict from BD_FaceBaseSettings collection
    pickers. Falls back to donor_registry defaults for anything not set."""
    s = scene.bd_facebase
    override = {}
    # Skeleton donor
    if s.skeleton_collection:
        arm = _find_in_collection(s.skeleton_collection, 'ARMATURE')
        head = _find_in_collection(s.skeleton_collection, 'MESH')
        if arm:  override["armature"] = arm
        if head: override["src_body"] = head
    # Shape key donors
    donors = []
    if s.arkit_collection:
        ark = _find_in_collection(s.arkit_collection, 'MESH')
        if ark: donors.append(ark)
    if s.mutable_collection:
        mut = _find_in_collection(s.mutable_collection, 'MESH')
        if mut: donors.append(mut)
    if donors:
        override["shape_key_donors"] = donors
    # Calibration tuning -- forward back_seam_offset so any pipeline step that
    # ends up calling calibrate_faceplate_uv.calibrate_full can read it from
    # CONFIG (via overrides.calibrate_full.back_seam_offset).
    em = scene.bd_edge_mask
    cf_over = {"back_seam_offset": em.back_seam_offset}
    override.setdefault("overrides", {})["calibrate_full"] = cf_over
    return override


def _ensure_coll(name, parent=None):
    """Get or create a collection by name and make `parent` its SOLE parent.
    If the collection already exists somewhere else, it's moved -- never
    linked into two parents (avoids the double-parented-collection mess
    Blender allows but is almost always a bug)."""
    target_parent = parent or bpy.context.scene.collection
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        target_parent.children.link(c)
        return c
    # Already exists. Walk all collections, unlink from anyone other than
    # the target parent, then ensure it's linked under target.
    already_under_target = False
    for other in list(bpy.data.collections) + [bpy.context.scene.collection]:
        if other == c:
            continue
        if c.name in [ch.name for ch in other.children]:
            if other == target_parent:
                already_under_target = True
            else:
                other.children.unlink(c)
    if not already_under_target:
        target_parent.children.link(c)
    return c


def _setup_character_project(context, name):
    """Create the unified Character project collection structure -- head AND
    body together since they're rigged in one pass. Both the Face Base and
    UEFN setup buttons call this so they produce the same scaffold.

    Collection names are globally unique (Blender's name-lookup is global,
    so "Face" alone would collide between donors and parts library).

    Layout:
        _Donors/
            Face Donors/
                Skeleton (Fortnite)/      <- Fortnite-compatible head donor
                ARKit (MechanicGirl)/     <- 52 ARKit blendshape donor
                Customization (Mutable)/  <- Mutable mesh morph donor
            Body Donors/
                Skeleton (UEFN Mannequin)/<- UEFN body skeleton donor
        Characters/<Name>/
            <Name> Head/    <- where the rigged face parts land
            <Name> Body/    <- where the rigged body parts land
            <Name> Export/  <- FBX-ready merged result
        _PartsLibrary/
            Face Parts/     <- reusable face parts (lips, eyelids, brows, ears)
            Body Parts/     <- reusable body parts
        _Reference/         <- archived alternates / scrap
    """
    if not name:
        raise ValueError("Character Name is empty")

    scene_coll = context.scene.collection
    donors_root = _ensure_coll("_Donors", scene_coll)
    face_donors = _ensure_coll("Face Donors", donors_root)
    body_donors = _ensure_coll("Body Donors", donors_root)

    face_settings = context.scene.bd_facebase
    body_settings = context.scene.bd_uefn

    face_skel = _ensure_coll(face_settings.skeleton_collection or "Skeleton (Fortnite)", face_donors)
    face_ark  = _ensure_coll(face_settings.arkit_collection or "ARKit (MechanicGirl)", face_donors)
    face_mut  = _ensure_coll(face_settings.mutable_collection or "Customization (Mutable)", face_donors)
    body_skel = _ensure_coll(body_settings.source_collection or "Skeleton (UEFN Mannequin)", body_donors)

    chars_root = _ensure_coll("Characters", scene_coll)
    char_coll = _ensure_coll(name, chars_root)
    head_coll = _ensure_coll(f"{name} Head", char_coll)
    body_coll = _ensure_coll(f"{name} Body", char_coll)
    export_coll = _ensure_coll(f"{name} Export", char_coll)

    parts_root = _ensure_coll("_PartsLibrary", scene_coll)
    _ensure_coll("Face Parts", parts_root)
    _ensure_coll("Body Parts", parts_root)
    _ensure_coll("_Reference", scene_coll)

    # Auto-point both settings at the new character's sub-collections
    face_settings.target_collection = head_coll.name
    face_settings.skeleton_collection = face_skel.name
    face_settings.arkit_collection = face_ark.name
    face_settings.mutable_collection = face_mut.name
    body_settings.source_collection = body_skel.name
    body_settings.target_collection = body_coll.name
    body_settings.export_collection = export_coll.name
    return name


class BD_OT_facebase_setup_project(Operator):
    """Create the unified Character project collection structure
    (Face + Body donors, Characters/<Name>/{Head,Body,Export}, _PartsLibrary,
    _Reference). Both Face Base and UEFN setup buttons do the same thing."""
    bl_idname = "braindead.facebase_setup_project"
    bl_label = "Setup New Project"
    bl_options = {'REGISTER'}

    def execute(self, context):
        s = context.scene.bd_facebase
        name = (s.project_name or "NewCharacter").strip()
        try:
            _setup_character_project(context, name)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        self.report({'INFO'},
                    f"Character '{name}' project ready. Drop donors into _Donors/Face/* "
                    f"and _Donors/Body/* and the new meshes into Characters/{name}/"
                    f"{{Head, Body}}.")
        return {'FINISHED'}


class BD_OT_facebase_auto(Operator):
    """Run Face Base AUTO phase: align landmarks, headswap_transfer (preserve
    geometry), restore geometry, mesh cleanup, weight cleanup, retarget bones,
    split face parts, fit CustomLips. Stop before user repositions parts."""
    bl_idname = "braindead.facebase_auto"
    bl_label = "Auto Phase"
    bl_options = {'REGISTER'}

    def execute(self, context):
        try:
            override = _facebase_overrides(context.scene)
            override.update({"auto_phase": True, "finish_phase": False})
            _run_face_base_script("face_base_apply.py", "face_base_apply", override)
            self.report({'INFO'}, "Face Base auto phase complete")
        except Exception as e:
            self.report({'ERROR'}, f"Auto phase failed: {e}")
            return {'CANCELLED'}
        return {'FINISHED'}


class BD_OT_facebase_finish(Operator):
    """Run Face Base FINISH phase: cut eye/mouth holes, fit_face_parts,
    retarget_bones_to_parts, clean_head_shell_weights, rebind_lip_weights,
    fit_accessories, transfer_shape_keys per donor, rebuild RigTest."""
    bl_idname = "braindead.facebase_finish"
    bl_label = "Finish Phase"
    bl_options = {'REGISTER'}

    def execute(self, context):
        try:
            override = _facebase_overrides(context.scene)
            override.update({"auto_phase": False, "finish_phase": True})
            _run_face_base_script("face_base_apply.py", "face_base_apply", override)
            self.report({'INFO'}, "Face Base finish phase complete")
        except Exception as e:
            self.report({'ERROR'}, f"Finish phase failed: {e}")
            return {'CANCELLED'}
        return {'FINISHED'}


def _run_beautify_faces_from_settings(scene):
    """Shared implementation: load calibrate_faceplate_uv.py and call
    beautify_faces using the current scene.bd_edge_mask settings. Returns the
    result dict. Used by the Run Full Pipeline button between
    decimate_back_zone and bake_edge_mask. Skin-pin faces (the dissolved
    planar plates at uv = (0.99, 0.99)) are always excluded so beautify
    doesn't re-fragment them."""
    s = scene.bd_edge_mask
    obj_name = s.target_object
    if not obj_name:
        ao = bpy.context.active_object
        if not ao or ao.type != 'MESH':
            raise RuntimeError("Beautify: no target object set and no mesh active")
        obj_name = ao.name

    obj = bpy.data.objects.get(obj_name)
    if obj is None:
        raise RuntimeError(f"Beautify: object not found: {obj_name}")

    if obj.mode != 'OBJECT':
        try:
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            pass

    from importlib import util
    path = os.path.join(_FACE_BASE_DIR, "calibrate_faceplate_uv.py")
    spec = util.spec_from_file_location("calibrate_faceplate_uv", path)
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.beautify_faces(
        obj_name=obj_name,
        angle_limit_deg=s.beautify_angle_limit_deg,
        exclude_skin_pin=True,
    )


def _run_bake_edge_mask_from_settings(scene):
    """Shared implementation: load calibrate_faceplate_uv.py and call
    bake_edge_mask using the current scene.bd_edge_mask settings. Returns the
    result dict. Used by both the standalone bake operator and the
    Run Full Pipeline button (between decimate_back_zone and fit_canonical_eyes)."""
    s = scene.bd_edge_mask
    obj_name = s.target_object
    if not obj_name:
        ao = bpy.context.active_object
        if not ao or ao.type != 'MESH':
            raise RuntimeError("Edge mask bake: no target object set and no mesh active")
        obj_name = ao.name

    obj = bpy.data.objects.get(obj_name)
    if obj is None:
        raise RuntimeError(f"Edge mask bake: object not found: {obj_name}")

    # bake_edge_mask expects Object Mode
    if obj.mode != 'OBJECT':
        try:
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            pass

    zones = []
    if s.exclude_front: zones.append("front")
    if s.exclude_side:  zones.append("side")
    if s.exclude_top:   zones.append("top")
    if s.exclude_back:  zones.append("back")

    from importlib import util
    path = os.path.join(_FACE_BASE_DIR, "calibrate_faceplate_uv.py")
    spec = util.spec_from_file_location("calibrate_faceplate_uv", path)
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.bake_edge_mask(
        obj_name=obj_name,
        sharp_angle_deg=s.sharp_angle_deg,
        min_face_area=s.min_face_area,
        max_face_area=s.max_face_area,
        exclude_zones=tuple(zones),
        include_uv_seams=s.include_uv_seams,
        include_boundary=s.include_boundary,
        manual_sharp_flags=s.manual_sharp_flags,
        suppress_with_seam=s.suppress_with_seam,
    )


class BD_OT_facebase_full(Operator):
    """Run the full Face Base pipeline (auto + finish in one call). Skips the
    manual user-positioning step in between, so this is only useful when no
    manual positioning is needed (re-runs on already-positioned scenes).

    Sequence: face_base_apply (steps 1-16) → beautify_faces (flip diagonals
    toward equilateral; opt-in via 'Beautify before bake') → bake_edge_mask
    (between decimate_back_zone and fit_canonical_eyes; opt-in via the Edge
    Mask panel's 'Run as Part of Full Pipeline' toggle)."""
    bl_idname = "braindead.facebase_full"
    bl_label = "Run Full Pipeline"
    bl_options = {'REGISTER'}

    def execute(self, context):
        try:
            override = _facebase_overrides(context.scene)
            override.update({"auto_phase": True, "finish_phase": True})
            _run_face_base_script("face_base_apply.py", "face_base_apply", override)
        except Exception as e:
            self.report({'ERROR'}, f"Pipeline failed: {e}")
            return {'CANCELLED'}

        em = context.scene.bd_edge_mask

        # Beautify -- runs AFTER decimate_back_zone (inside face_base_apply)
        # and BEFORE the edge-mask bake, so the bake sees uniform triangulation.
        # Skin-pin (dissolved planar) faces are excluded so beautify doesn't
        # re-fragment them.
        if em.run_beautify_in_full_pipeline:
            try:
                bres = _run_beautify_faces_from_settings(context.scene)
                bcount = 0
                if isinstance(bres, dict):
                    bcount = bres.get("selected_for_beautify", 0)
                self.report({'INFO'},
                            f"Beautify complete ({bcount} faces flipped toward equilateral)")
            except Exception as e:
                self.report({'WARNING'},
                            f"Pipeline continues; beautify skipped: {e}")

        # Edge mask bake -- runs AFTER decimate_back_zone and BEFORE
        # fit_canonical_eyes (eye-fit happens on separate objects so order
        # is preserved by running here, after face_base_apply).
        if em.run_in_full_pipeline:
            try:
                result = _run_bake_edge_mask_from_settings(context.scene)
                count = 0
                if isinstance(result, dict):
                    count = result.get("sharp_edges", result.get("count", 0))
                self.report({'INFO'},
                            f"Face Base full pipeline complete (edge mask: {count} sharp edges)")
            except Exception as e:
                self.report({'WARNING'},
                            f"Pipeline complete; edge mask bake skipped: {e}")
        else:
            self.report({'INFO'}, "Face Base full pipeline complete (edge mask skipped)")
        return {'FINISHED'}


class BD_OT_facebase_build_parts_library(Operator):
    """Copy each face submesh (CustomLips, eyelids, brows, ears, etc.) into
    a _PartsLibrary collection so they can be reused on future heads."""
    bl_idname = "braindead.facebase_build_parts_library"
    bl_label = "Build Parts Library"
    bl_options = {'REGISTER'}

    def execute(self, context):
        try:
            _run_face_base_script("build_parts_library.py", "build_parts_library")
            self.report({'INFO'}, "Parts library updated")
        except Exception as e:
            self.report({'ERROR'}, f"Build library failed: {e}")
            return {'CANCELLED'}
        return {'FINISHED'}


class BD_OT_facebase_layer_arkit(Operator):
    """Layer 52 ARKit blendshapes from ARKit_Head onto LowPolyHead_Rigged +
    CustomLips + Eyelids + Eyebrows via MediaPipe-driven RBF transfer
    (fallback to naive bbox transfer for tiny sub-meshes)."""
    bl_idname = "braindead.facebase_layer_arkit"
    bl_label = "Layer ARKit Morphs"
    bl_options = {'REGISTER'}

    def execute(self, context):
        try:
            # Use the ARKit donor on the main head + sub-targets
            from importlib import util
            reg_path = os.path.join(_FACE_BASE_DIR, "donor_registry.py")
            spec = util.spec_from_file_location("donor_registry", reg_path)
            reg = util.module_from_spec(spec); spec.loader.exec_module(reg)
            donor = reg.donor("arkit")
            for target in ["LowPolyHead_Rigged", "CustomLips",
                           "Eyelid_L_Upper", "Eyelid_L_Lower",
                           "Eyelid_R_Upper", "Eyelid_R_Lower",
                           "Eyebrow_L", "Eyebrow_R"]:
                try:
                    _run_face_base_script("transfer_shape_keys_mp.py",
                                          "transfer_shape_keys_mp",
                                          {"target": target, "donor": donor})
                except Exception:
                    _run_face_base_script("transfer_shape_keys.py",
                                          "transfer_shape_keys",
                                          {"target": target, "donor": donor,
                                           "max_bind_distance": 0})
            self.report({'INFO'}, "ARKit morphs layered")
        except Exception as e:
            self.report({'ERROR'}, f"Layer ARKit failed: {e}")
            return {'CANCELLED'}
        return {'FINISHED'}


class BD_OT_facebase_layer_mutable(Operator):
    """Layer Mutable BaseBody customization morphs (nose size, ear shape,
    cheek bone height, etc.) onto the rigged head."""
    bl_idname = "braindead.facebase_layer_mutable"
    bl_label = "Layer Mutable Morphs"
    bl_options = {'REGISTER'}

    def execute(self, context):
        try:
            from importlib import util
            reg_path = os.path.join(_FACE_BASE_DIR, "donor_registry.py")
            spec = util.spec_from_file_location("donor_registry", reg_path)
            reg = util.module_from_spec(spec); spec.loader.exec_module(reg)
            donor = reg.donor("customization")
            _run_face_base_script("transfer_shape_keys.py", "transfer_shape_keys",
                                   {"target": "LowPolyHead_Rigged", "donor": donor,
                                    "max_bind_distance": 0})
            self.report({'INFO'}, "Mutable morphs layered")
        except Exception as e:
            self.report({'ERROR'}, f"Layer Mutable failed: {e}")
            return {'CANCELLED'}
        return {'FINISHED'}


class BD_OT_facebase_merge_meshes(Operator):
    """Merge CustomLips + Eyelid_* + Eyebrow_* + Ear_* into the head shell
    for continuous deformation. Each face is tagged with a `_section` attribute
    so split_merged_face can round-trip the merge. Library copies are preserved."""
    bl_idname = "braindead.facebase_merge_meshes"
    bl_label = "Merge Face Sub-meshes"
    bl_options = {'REGISTER'}

    def execute(self, context):
        try:
            _run_face_base_script("merge_face_meshes.py", "merge_face_meshes")
            self.report({'INFO'}, "Face sub-meshes merged into head shell")
        except Exception as e:
            self.report({'ERROR'}, f"Merge failed: {e}")
            return {'CANCELLED'}
        return {'FINISHED'}


class BD_OT_facebase_split_meshes(Operator):
    """Split a merged head back into independent sub-mesh objects using the
    `_section` face attribute. Use when you need to edit lips / eyelids /
    etc. in isolation, then re-run Merge."""
    bl_idname = "braindead.facebase_split_meshes"
    bl_label = "Split Merged Head"
    bl_options = {'REGISTER'}

    def execute(self, context):
        try:
            _run_face_base_script("split_merged_face.py", "split_merged_face")
            self.report({'INFO'}, "Merged head split into parts")
        except Exception as e:
            self.report({'ERROR'}, f"Split failed: {e}")
            return {'CANCELLED'}
        return {'FINISHED'}


class BD_OT_facebase_test_rig(Operator):
    """Rebuild the RigTest action (jaw / eyes / smile + body bend / arms /
    walk pose) on the active armature so the timeline can be played to
    verify the rig. Optionally record a viewport playblast MP4 so you can
    watch the result without scrubbing the timeline."""
    bl_idname = "braindead.facebase_test_rig"
    bl_label = "Rebuild Test Animation"
    bl_options = {'REGISTER'}

    playblast: bpy.props.BoolProperty(
        name="Record MP4",
        description="Render the viewport timeline to MP4 after building the action",
        default=False,
    )

    def execute(self, context):
        try:
            override = {"playblast": bool(self.playblast)}
            _run_face_base_script("rig_test_animation.py", "rig_test_animation", override)
            if self.playblast:
                self.report({'INFO'}, "RigTest rebuilt + playblast MP4 written")
            else:
                self.report({'INFO'}, "RigTest action rebuilt - play timeline to verify")
        except Exception as e:
            self.report({'ERROR'}, f"Test rig failed: {e}")
            return {'CANCELLED'}
        return {'FINISHED'}


# ----------------------------------------------------------------------------
# Edge Mask operators -- wrap calibrate_faceplate_uv.bake_edge_mask + helpers
# ----------------------------------------------------------------------------

class BD_OT_facebase_bake_edge_mask(Operator):
    """Bake per-corner edge-distance values into UV2+UV3 so Unreal can draw
    clean anti-aliased lines along sharp planar-region boundaries."""
    bl_idname = "braindead.facebase_bake_edge_mask"
    bl_label = "Bake Edge Mask"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        s = context.scene.bd_edge_mask
        if s.target_object and bpy.data.objects.get(s.target_object):
            return True
        return bool(context.active_object and context.active_object.type == 'MESH')

    def execute(self, context):
        try:
            result = _run_bake_edge_mask_from_settings(context.scene)
        except Exception as e:
            self.report({'ERROR'}, f"Bake edge mask failed: {e}")
            return {'CANCELLED'}

        count = 0
        if isinstance(result, dict):
            count = result.get("sharp_edges", result.get("count", 0))
        obj_name = context.scene.bd_edge_mask.target_object or (
            context.active_object.name if context.active_object else "?")
        self.report({'INFO'}, f"Baked edge mask on {obj_name} -- {count} sharp edges")
        return {'FINISHED'}


class BD_OT_facebase_edge_export_fbx(Operator):
    """Re-run the UEFN FBX export so the freshly-baked edge mask UVs land in
    the exported FBX."""
    bl_idname = "braindead.facebase_edge_export_fbx"
    bl_label = "Re-export FBX"
    bl_options = {'REGISTER'}

    def execute(self, context):
        try:
            bpy.ops.braindead.uefn_export()
        except Exception as e:
            self.report({'ERROR'}, f"FBX export failed: {e}")
            return {'CANCELLED'}
        return {'FINISHED'}


def _run_symmetrize_head_from_settings(scene):
    """Load calibrate_faceplate_uv.py and call symmetrize_head_mesh with the
    current scene.bd_symmetrize settings."""
    s = scene.bd_symmetrize
    obj_name = s.target_object
    if not obj_name:
        ao = bpy.context.active_object
        if not ao or ao.type != 'MESH':
            raise RuntimeError("Symmetrize: no target head set and no mesh active")
        obj_name = ao.name

    obj = bpy.data.objects.get(obj_name)
    if obj is not None and obj.mode != 'OBJECT':
        try:
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            pass

    from importlib import util
    path = os.path.join(_FACE_BASE_DIR, "calibrate_faceplate_uv.py")
    spec = util.spec_from_file_location("calibrate_faceplate_uv", path)
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.symmetrize_head_mesh(
        obj_name=obj_name,
        direction=s.direction,
        center_first=s.center_first,
        merge_threshold=s.merge_threshold,
    )


class BD_OT_facebase_symmetrize(Operator):
    """Mirror the head mesh across X=0 so face-plate textures (which are
    mirror-symmetric about U=0.5) land correctly on both sides. Run EARLY —
    before normalize/calibrate — so downstream UV projection, eye fit, and
    edge bake operate on symmetric geometry. Destructive on the non-keeper
    side; pick the right Mirror-from direction before clicking."""
    bl_idname = "braindead.facebase_symmetrize"
    bl_label = "Symmetrize Head"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        s = context.scene.bd_symmetrize
        if s.target_object and bpy.data.objects.get(s.target_object):
            return True
        return bool(context.active_object and context.active_object.type == 'MESH')

    def execute(self, context):
        try:
            result = _run_symmetrize_head_from_settings(context.scene)
        except Exception as e:
            self.report({'ERROR'}, f"Symmetrize failed: {e}")
            return {'CANCELLED'}
        vb = result.get("verts_before", "?"); va = result.get("verts_after", "?")
        pb = result.get("polys_before", "?"); pa = result.get("polys_after", "?")
        xs = result.get("x_shift_m", 0.0)
        msg = f"Symmetrized: verts {vb}→{va}, polys {pb}→{pa}"
        if abs(xs) > 0.0001:
            msg += f", x-shift {xs*1000:.2f}mm"
        self.report({'INFO'}, msg)
        return {'FINISHED'}


def _run_fit_canonical_eyes_from_settings(scene):
    """Load calibrate_faceplate_uv.py and call fit_canonical_eyes with the
    current scene.bd_fit_eyes settings. Returns the result dict (which
    includes per-eye location, size, and an overlap report when enabled)."""
    s = scene.bd_fit_eyes
    obj_name = s.target_object
    if not obj_name:
        ao = bpy.context.active_object
        if not ao or ao.type != 'MESH':
            raise RuntimeError("Fit eyes: no target head set and no mesh active")
        obj_name = ao.name

    # Resolve the front MediaPipe JSON. Priority:
    #   1. Explicit path in BD_FitEyesSettings.front_json_path (file picker)
    #   2. Auto-discover under <characters_root>/<character_name>/images/2d/front/
    #   3. Fall back to scanning the blend's project folder
    import glob

    front_json = bpy.path.abspath(s.front_json_path) if s.front_json_path else ""
    if not front_json or not os.path.isfile(front_json):
        fb = getattr(scene, "bd_facebase", None)
        char_name = (fb.project_name if fb else "") or ""
        characters_root = (s.characters_root or "").strip() or os.environ.get("BDB_CHARACTERS_ROOT", "").strip()
        if characters_root:
            characters_root = bpy.path.abspath(characters_root)
        tried_dirs = []
        # 2a: character folder under the characters root
        if char_name and characters_root and os.path.isdir(characters_root):
            char_front_dir = os.path.join(characters_root, char_name, "images", "2d", "front")
            tried_dirs.append(char_front_dir)
            if os.path.isdir(char_front_dir):
                hits = sorted(glob.glob(os.path.join(char_front_dir,
                                                      "*_mp_front_1.json")))
                if hits:
                    # Pick the newest version (sort puts latest version last)
                    front_json = hits[-1]
        # 2b: try the head object's source if it was appended from a known path
        if not front_json:
            head = bpy.data.objects.get(obj_name)
            if head and head.data and head.data.library:
                lib_dir = os.path.dirname(bpy.path.abspath(head.data.library.filepath))
                tried_dirs.append(lib_dir)
                hits = sorted(glob.glob(os.path.join(lib_dir, "**",
                                                     "*_mp_front_1.json"),
                                         recursive=True))
                if hits:
                    front_json = hits[-1]
        # 2c: blend project folder (last resort — slow recursive scan)
        if not front_json:
            proj = bpy.path.abspath("//")
            if proj:
                tried_dirs.append(proj)
                hits = sorted(glob.glob(os.path.join(proj, "**",
                                                     "*_mp_front_1.json"),
                                         recursive=True))
                if hits:
                    front_json = hits[-1]
        if not front_json:
            raise RuntimeError(
                "Fit eyes: MediaPipe front JSON not set on the Eye Calibration "
                "panel, and none auto-discovered under:\n  "
                + "\n  ".join(tried_dirs or ["(no dirs tried)"])
                + "\nSet Face Base → 'Character Name', or set MP front JSON "
                "directly on the Eye Calibration panel.")

    obj = bpy.data.objects.get(obj_name)
    if obj is not None and obj.mode != 'OBJECT':
        try:
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            pass

    from importlib import util
    path = os.path.join(_FACE_BASE_DIR, "calibrate_faceplate_uv.py")
    spec = util.spec_from_file_location("calibrate_faceplate_uv", path)
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fit_canonical_eyes(
        obj_name=obj_name,
        front_json=front_json,
        eye_x_scale=s.eye_x_scale,
        eye_y_offset=s.eye_y_offset,
        eye_z_offset=s.eye_z_offset,
        inset=mod.CANONICAL_EYE_WIDTH * s.inset_mul,
        check_overlap=s.overlap_check,
    )


class BD_OT_facebase_fit_eyes(Operator):
    """Append Lib_Eye_L/R, scale to canonical width, position at MediaPipe
    eye centroids, and apply the X-scale / Y-forward / Z-up nudges. With
    'Check overlap' on, raycasts each eye sphere vert through the head shell
    and reports any verts protruding outside (other than the intended
    front-of-socket cap)."""
    bl_idname = "braindead.facebase_fit_eyes"
    bl_label = "Fit Eyes"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        s = context.scene.bd_fit_eyes
        if s.target_object and bpy.data.objects.get(s.target_object):
            return True
        return bool(context.active_object and context.active_object.type == 'MESH')

    def execute(self, context):
        try:
            result = _run_fit_canonical_eyes_from_settings(context.scene)
        except Exception as e:
            msg = str(e)
            if "stale FacePlate UVs" in msg:
                self.report({'ERROR'},
                    "Fit eyes blocked: head was symmetrized after the last "
                    "calibrate. Re-run Run Full Pipeline (or Auto Phase) to "
                    "rebuild the FacePlate UV map, then click Fit Eyes again.")
            else:
                self.report({'ERROR'}, f"Fit eyes failed: {e}")
            return {'CANCELLED'}

        msg_parts = []
        any_clipping = False
        ov = result.get("overlap") if isinstance(result, dict) else None
        if ov:
            l = ov.get("eye_L") or {}
            r = ov.get("eye_R") or {}
            tri_l = l.get("tri_overlap_pairs", 0)
            tri_r = r.get("tri_overlap_pairs", 0)
            bad_l = l.get("bad_verts", 0); worst_l = l.get("worst_bad_mm", 0.0)
            bad_r = r.get("bad_verts", 0); worst_r = r.get("worst_bad_mm", 0.0)
            if tri_l == 0 and tri_r == 0 and bad_l == 0 and bad_r == 0:
                msg_parts.append("no clipping")
            else:
                any_clipping = True
                if tri_l or tri_r:
                    msg_parts.append(f"tri-intersect L:{tri_l} R:{tri_r}")
                if bad_l or bad_r:
                    msg_parts.append(f"verts-outside L:{bad_l} ({worst_l}mm) "
                                       f"R:{bad_r} ({worst_r}mm)")
                for label, eye in (("L", l), ("R", r)):
                    cats = eye.get("categories") or {}
                    detail = ", ".join(f"{k}={v}" for k, v in cats.items()
                                        if k != "front_visible" and v)
                    if detail:
                        msg_parts.append(f"{label}({detail})")
        if not msg_parts:
            msg_parts.append("done")
        self.report({'WARNING' if any_clipping else 'INFO'},
                    "Fit eyes: " + " | ".join(msg_parts))
        return {'FINISHED'}


class BD_OT_edge_mark_sharp(Operator):
    """Mark currently-selected edges as sharp (Edit Mode, Edge select)"""
    bl_idname = "braindead.edge_mark_sharp"
    bl_label = "Mark Selected SHARP"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        try:
            bpy.ops.mesh.mark_sharp()
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        return {'FINISHED'}


class BD_OT_edge_clear_sharp(Operator):
    """Clear sharp on selected edges (Edit Mode, Edge select)"""
    bl_idname = "braindead.edge_clear_sharp"
    bl_label = "Clear SHARP on Selection"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        try:
            bpy.ops.mesh.mark_sharp(clear=True)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        return {'FINISHED'}


class BD_OT_edge_mark_seam(Operator):
    """Mark currently-selected edges as UV seam (Edit Mode, Edge select)"""
    bl_idname = "braindead.edge_mark_seam"
    bl_label = "Mark Selected SEAM"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        try:
            bpy.ops.mesh.mark_seam()
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        return {'FINISHED'}


class BD_OT_edge_clear_seam(Operator):
    """Clear UV seam on selected edges (Edit Mode, Edge select)"""
    bl_idname = "braindead.edge_clear_seam"
    bl_label = "Clear SEAM on Selection"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        try:
            bpy.ops.mesh.mark_seam(clear=True)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        return {'FINISHED'}


# ============================================================================
# PANEL - FACE BASE PIPELINE
# ============================================================================

class BD_PT_facebase(Panel):
    """Face Base Pipeline Panel - Fortnite-compatible character rigging"""
    bl_label = "Face Base Pipeline"
    bl_idname = "BD_PT_facebase"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BrainDead'
    bl_parent_id = "BD_PT_main"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        s = context.scene.bd_facebase

        # New-project setup
        box = layout.box()
        box.label(text="New Project:", icon='ADD')
        box.prop(s, "project_name", text="Name")
        box.operator("braindead.facebase_setup_project", icon='COLLECTION_NEW')

        layout.separator()
        # Collections
        box = layout.box()
        box.label(text="Collections:", icon='OUTLINER_COLLECTION')
        box.prop_search(s, "skeleton_collection", bpy.data, "collections", icon='ARMATURE_DATA')
        box.prop_search(s, "arkit_collection",    bpy.data, "collections", icon='SHAPEKEY_DATA')
        box.prop_search(s, "mutable_collection",  bpy.data, "collections", icon='SHAPEKEY_DATA')
        box.prop_search(s, "target_collection",   bpy.data, "collections", icon='OUTLINER_OB_MESH')

        layout.separator()
        layout.label(text="Pipeline:", icon='PLAY')
        layout.operator("braindead.facebase_auto", icon='PLAY')
        layout.label(text="(position parts manually, then:)", icon='HAND')
        layout.operator("braindead.facebase_finish", icon='FILE_TICK')
        layout.separator()
        layout.operator("braindead.facebase_full", icon='ARMATURE_DATA')

        layout.separator()
        layout.label(text="Parts Library:")
        layout.operator("braindead.facebase_build_parts_library", icon='ASSET_MANAGER')

        layout.separator()
        layout.label(text="Re-layer Morphs:")
        layout.operator("braindead.facebase_layer_arkit", icon='SHAPEKEY_DATA')
        layout.operator("braindead.facebase_layer_mutable", icon='SHAPEKEY_DATA')

        layout.separator()
        layout.label(text="Mesh Consolidation:")
        layout.operator("braindead.facebase_merge_meshes", icon='AUTOMERGE_ON')
        layout.operator("braindead.facebase_split_meshes", icon='MOD_EXPLODE')

        layout.separator()
        layout.label(text="Rig Test:")
        row = layout.row(align=True)
        op = row.operator("braindead.facebase_test_rig", text="Rebuild", icon='ANIM')
        op.playblast = False
        op = row.operator("braindead.facebase_test_rig", text="Record MP4", icon='RENDER_ANIMATION')
        op.playblast = True

        # ---- Symmetrize Head ----
        layout.separator()
        sym = context.scene.bd_symmetrize
        box = layout.box()
        box.label(text="Symmetrize Head", icon='MOD_MIRROR')
        box.prop_search(sym, "target_object", bpy.data, "objects", text="Head")
        box.prop(sym, "direction", text="Mirror")
        row = box.row(align=True)
        row.prop(sym, "center_first")
        row.prop(sym, "merge_threshold", text="weld")
        box.operator("braindead.facebase_symmetrize", icon='MOD_MIRROR')

        # ---- Eye Calibration ----
        layout.separator()
        fe = context.scene.bd_fit_eyes
        box = layout.box()
        box.label(text="Eye Calibration", icon='HIDE_OFF')
        box.prop_search(fe, "target_object", bpy.data, "objects", text="Head")
        sub = box.box()
        sub.label(text="Position")
        sub.prop(fe, "eye_x_scale", slider=True)
        sub.prop(fe, "eye_y_offset", slider=True)
        sub.prop(fe, "eye_z_offset", slider=True)
        sub.prop(fe, "inset_mul", slider=True)
        sub = box.box()
        sub.label(text="MediaPipe inputs")
        sub.prop(fe, "front_json_path", text="JSON")
        sub.prop(fe, "characters_root", text="Char root")
        box.prop(fe, "overlap_check")
        box.operator("braindead.facebase_fit_eyes", icon='HIDE_OFF')

        # ---- Edge Mask ----
        layout.separator()
        em = context.scene.bd_edge_mask
        box = layout.box()
        box.label(text="Edge Mask", icon='MOD_EDGESPLIT')
        box.prop_search(em, "target_object", bpy.data, "objects", text="Target")

        sub = box.box()
        sub.label(text="Bake parameters")
        sub.prop(em, "sharp_angle_deg")
        sub.prop(em, "min_face_area")
        sub.prop(em, "max_face_area")
        sub.prop(em, "include_boundary")
        sub.prop(em, "include_uv_seams")

        sub = box.box()
        sub.label(text="Zone exclusion")
        row = sub.row(align=True)
        row.prop(em, "exclude_front", toggle=True)
        row.prop(em, "exclude_side",  toggle=True)
        row = sub.row(align=True)
        row.prop(em, "exclude_top",   toggle=True)
        row.prop(em, "exclude_back",  toggle=True)

        sub = box.box()
        sub.label(text="Manual overrides")
        sub.prop(em, "manual_sharp_flags")
        sub.prop(em, "suppress_with_seam")

        sub = box.box()
        sub.label(text="Calibration tuning:")
        sub.prop(em, "back_seam_offset")

        row = box.row(align=True)
        row.prop(em, "run_beautify_in_full_pipeline")
        row.prop(em, "beautify_angle_limit_deg", text="angle limit")
        box.prop(em, "run_in_full_pipeline")
        box.operator("braindead.facebase_bake_edge_mask", icon='UV')
        box.operator("braindead.facebase_edge_export_fbx", icon='EXPORT')

        sub = box.box()
        sub.label(text="Edge marking helpers (Edit Mode)")
        sub.enabled = (context.mode == 'EDIT_MESH')
        row = sub.row(align=True)
        row.operator("braindead.edge_mark_sharp",  icon='SHARPCURVE')
        row.operator("braindead.edge_clear_sharp", icon='X')
        row = sub.row(align=True)
        row.operator("braindead.edge_mark_seam",   icon='UV_EDGESEL')
        row.operator("braindead.edge_clear_seam",  icon='X')

        sub = box.box()
        sub.label(text="Preview material")
        sub.prop(em, "preview_line_threshold")
        sub.prop(em, "preview_line_color")


# ============================================================================
# REGISTRATION
# ============================================================================

classes = [
    # Property Groups
    BD_DecimateSettings,
    BD_RemeshSettings,
    BD_CleanupSettings,
    BD_NormalSettings,
    BD_ColorSettings,
    BD_UEFNSettings,
    BD_FaceBaseSettings,
    BD_EdgeMaskSettings,
    BD_SymmetrizeSettings,
    BD_FitEyesSettings,
    BD_MaskSettings,
    BD_TextureProjectSettings,
    # Operators - Decimation
    BD_OT_decimate_full,
    BD_OT_planar_decimate,
    BD_OT_collapse_decimate,
    BD_OT_mark_sharp_edges,
    # Operators - Remesh
    BD_OT_remesh,
    # Operators - Cleanup
    BD_OT_fill_holes,
    BD_OT_remove_internal,
    BD_OT_fix_manifold,
    BD_OT_triangulate,
    BD_OT_full_cleanup,
    BD_OT_remove_loose,
    BD_OT_select_loose,
    BD_OT_remove_small_islands,
    BD_OT_select_small_islands,
    BD_OT_handle_ngons,
    BD_OT_select_ngons,
    BD_OT_ngon_stats,
    BD_OT_clear_edge_marks,
    BD_OT_mark_edges_from_colors,
    BD_OT_mark_edges_from_angle,
    BD_OT_convert_sharp_to_crease,
    BD_OT_convert_crease_to_sharp,
    BD_OT_keep_largest_island,
    BD_OT_smart_cleanup,
    BD_OT_merge_vertices,
    BD_OT_select_interior,
    BD_OT_delete_interior,
    BD_OT_flip_selected,
    BD_OT_flip_interior,
    BD_OT_select_similar_facing,
    BD_OT_select_embedded,
    BD_OT_dissolve_embedded,
    # Operators - Normals
    BD_OT_fix_normals,
    BD_OT_verify_normals,
    # Operators - Colors
    BD_OT_transfer_vertex_colors,
    BD_OT_bake_vertex_colors,
    BD_OT_detect_color_edges,
    BD_OT_finalize_colors,
    BD_OT_create_color_material,
    BD_OT_apply_flat_shading,
    BD_OT_solidify_colors,
    BD_OT_smooth_colors,
    BD_OT_weld_faces,
    # Operators - Colors (Edit Mode)
    BD_OT_solidify_selected,
    BD_OT_smooth_selected,
    BD_OT_flat_shading_selected,
    BD_OT_smooth_shading_selected,
    BD_OT_convert_color_domain,
    BD_OT_paint_faces,
    BD_OT_sample_color,
    BD_OT_use_favorite_color,
    BD_OT_save_favorite_color,
    # Operators - UEFN
    BD_OT_uefn_setup_project,
    BD_OT_uefn_convert,
    BD_OT_uefn_modular_body,
    BD_OT_uefn_segmentation,
    BD_OT_uefn_export,
    # Operators - Face Base Pipeline
    BD_OT_facebase_setup_project,
    BD_OT_facebase_auto,
    BD_OT_facebase_finish,
    BD_OT_facebase_full,
    BD_OT_facebase_build_parts_library,
    BD_OT_facebase_layer_arkit,
    BD_OT_facebase_layer_mutable,
    BD_OT_facebase_merge_meshes,
    BD_OT_facebase_split_meshes,
    BD_OT_facebase_test_rig,
    BD_OT_facebase_bake_edge_mask,
    BD_OT_facebase_symmetrize,
    BD_OT_facebase_fit_eyes,
    BD_OT_facebase_edge_export_fbx,
    BD_OT_edge_mark_sharp,
    BD_OT_edge_clear_sharp,
    BD_OT_edge_mark_seam,
    BD_OT_edge_clear_seam,
    # Operators - Texture Project
    BD_OT_texture_project,
    BD_OT_list_images,
    # Operators - Masks
    BD_OT_analyze_colors,
    BD_OT_auto_mask,
    BD_OT_manual_mask,
    BD_OT_clear_mask,
    BD_OT_mask_from_material,
    # Operators - Utils
    BD_OT_debug_bones,
    BD_OT_check_hierarchy,
    BD_OT_mesh_stats,
    # Panels
    BD_PT_main,
    BD_PT_decimate,
    BD_PT_remesh,
    BD_PT_cleanup,
    BD_PT_normals,
    BD_PT_colors,
    BD_PT_uefn,
    BD_PT_facebase,
    BD_PT_texture_project,
    BD_PT_masks,
]


# Holds the loaded module namespaces for sidecar panels from
# scripts/face_base_pipeline/ that bring their own classes/PropertyGroups
# and register themselves. We exec them via the same _FACE_BASE_DIR
# pattern as the one-shot operators so script edits don't require a
# Blender restart -- just disable/enable the add-on.
_SIDECAR_PANELS = ("pose_editor_panel.py", "mesh_section_select.py",
                   "procedural_body_panel.py", "character_segmenter_panel.py")
_sidecar_ns = {}


def _register_sidecar_panels():
    import os
    for fname in _SIDECAR_PANELS:
        path = os.path.join(_FACE_BASE_DIR, fname)
        if not os.path.isfile(path):
            print(f"[BDB] sidecar panel not found: {path}")
            continue
        ns = {"__file__": path, "__name__": "__bdb_sidecar__"}
        try:
            exec(compile(open(path).read(), fname, 'exec'), ns)
            ns["register"]()
            _sidecar_ns[fname] = ns
            print(f"[BDB] registered sidecar: {fname}")
        except Exception as e:
            print(f"[BDB] sidecar register failed for {fname}: {e}")


def _unregister_sidecar_panels():
    for fname, ns in list(_sidecar_ns.items()):
        try:
            ns["unregister"]()
        except Exception as e:
            print(f"[BDB] sidecar unregister failed for {fname}: {e}")
        _sidecar_ns.pop(fname, None)


def register():
    _bd_rig_contract_mod.register()
    for cls in classes:
        bpy.utils.register_class(cls)

    # Register property groups
    bpy.types.Scene.bd_decimate = PointerProperty(type=BD_DecimateSettings)
    bpy.types.Scene.bd_remesh = PointerProperty(type=BD_RemeshSettings)
    bpy.types.Scene.bd_cleanup = PointerProperty(type=BD_CleanupSettings)
    bpy.types.Scene.bd_normals = PointerProperty(type=BD_NormalSettings)
    bpy.types.Scene.bd_colors = PointerProperty(type=BD_ColorSettings)
    bpy.types.Scene.bd_uefn = PointerProperty(type=BD_UEFNSettings)
    bpy.types.Scene.bd_facebase = PointerProperty(type=BD_FaceBaseSettings)
    bpy.types.Scene.bd_edge_mask = PointerProperty(type=BD_EdgeMaskSettings)
    bpy.types.Scene.bd_symmetrize = PointerProperty(type=BD_SymmetrizeSettings)
    bpy.types.Scene.bd_fit_eyes = PointerProperty(type=BD_FitEyesSettings)
    bpy.types.Scene.bd_mask = PointerProperty(type=BD_MaskSettings)
    bpy.types.Scene.bd_texture_project = PointerProperty(type=BD_TextureProjectSettings)

    _register_sidecar_panels()

    # AutoRig panel (BD_PT_AutoRig + dispatch operator). Lives in its own
    # module so it can be developed/edited without churning the main file.
    try:
        _bd_autorig_mod.register()
        print("[BDB] registered autorig module")
    except Exception as e:
        print(f"[BDB] autorig register failed: {e}")


def unregister():
    _bd_rig_contract_mod.unregister()
    try:
        _bd_autorig_mod.unregister()
    except Exception as e:
        print(f"[BDB] autorig unregister failed: {e}")
    _unregister_sidecar_panels()
    # Unregister property groups
    del bpy.types.Scene.bd_decimate
    del bpy.types.Scene.bd_remesh
    del bpy.types.Scene.bd_cleanup
    del bpy.types.Scene.bd_normals
    del bpy.types.Scene.bd_colors
    del bpy.types.Scene.bd_uefn
    del bpy.types.Scene.bd_facebase
    del bpy.types.Scene.bd_edge_mask
    del bpy.types.Scene.bd_symmetrize
    del bpy.types.Scene.bd_fit_eyes
    del bpy.types.Scene.bd_mask
    del bpy.types.Scene.bd_texture_project

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
