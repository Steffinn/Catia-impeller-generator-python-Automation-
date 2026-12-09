"""
Requirements: CATIA V5 running, `pip install -U pycatia` (0.6.2 or newer).
Run:          python impeller.py
Units:        mm and degrees.
"""

from pycatia import catia
from pycatia.enumeration.enumeration_types import cat_limit_mode, cat_prism_orientation
from pycatia.scripts.vba import vba_nothing

# =========================================================================== #
# Design parameters
# =========================================================================== #
# Hub profile in the YZ plane (x = 0), revolved around Z.
HUB_PROFILE = [(0, 0, 40), (0, 2, 39.6), (0, 14, 24), (0, 30, 4), (0, 52, 0)]
# Shroud profile (limits the blade height), revolved around Z.
SHROUD_PROFILE = [(0, 26, 40), (0, 36, 10), (0, 50, 4)]
# Blade shape seen from the top (z = 30); projected down onto the hub.
BLADE_PLANFORM = [(-4, 11.8, 30), (5, 20, 30), (14, 36, 30), (25, 43.3, 30)]

N_BLADES = 18                          # main blades, plus the same number of splitters
SPLITTER_ANGLE = 360.0 / N_BLADES / 2  # splitter sits halfway between main blades (10 deg)
SPLITTER_LENGTH_HUB = 20.0             # splitter length along the hub curve, from the outlet
SPLITTER_LENGTH_SHROUD = 26.0          # splitter length along the shroud curve, from the outlet
BLADE_THICKNESS = 1.0
HUB_THICKNESS = 1.0
APEX_TRIM = 3.0  # hub profile is trimmed this far from the axis (see step 2)

SLEEVE_PLANE_Z = 2.0                     # sketch plane for sleeve, ribs and bore
SLEEVE_R_OUT, BORE_R = 12.0, 10.0        # sleeve under the hub; bore = shaft hole
RIB_LENGTH, RIB_THICKNESS, N_RIBS = 7.1, 5.0, 4
COLLAR_PLANE_Z, COLLAR_R_OUT, COLLAR_HALF_HEIGHT = 33.0, 14.0, 2.0  # pad is mirrored

# =========================================================================== #
# CATIA handles
# =========================================================================== #
application = catia()
application.documents.add("Part")              # new part; your open documents are left alone
document = application.active_document
part = document.part
body = part.main_body                          # PartBody
hsf = part.hybrid_shape_factory                # wireframe & surfaces
shpfac = part.shape_factory                    # solids
selection = document.selection
spa = document.spa_workbench()                 # used to measure split results

construction = part.hybrid_bodies.add()
construction.name = "construction_elements"


# =========================================================================== #
# Helpers
# =========================================================================== #
def ref(obj):
    """Reference to a feature. CATIA expects a Reference wherever its docs say so."""
    return part.create_reference_from_object(obj)


def add(shape, name):
    """Name a wireframe/surface feature and put it in the construction set."""
    shape.name = name
    construction.append_hybrid_shape(shape)
    return shape


def update(label):
    """Update the part and say which step broke if CATIA refuses."""
    try:
        part.update()
    except Exception as exc:
        raise RuntimeError(
            f"CATIA could not update '{label}'. Look for the feature in red in "
            f"the specification tree to see why."
        ) from exc
    print(f"  ok  {label}")


def update_or_reverse(label, reverse):
    """Update; if CATIA finds nothing to reach, flip the direction and try once more."""
    try:
        update(label)
    except RuntimeError:
        reverse()
        update(f"{label} (direction reversed)")


def hide(*objects):
    selection.clear()
    for obj in objects:
        selection.add(obj)
    selection.vis_properties.set_show(1)  # 0 = show, 1 = hide
    selection.clear()


def spline_through(points, name):
    spline = hsf.add_new_spline()
    for x, y, z in points:
        spline.add_point(hsf.add_new_point_coord(x, y, z))
    return add(spline, name)


def add_loft_section(loft, curve):
    """Open curve, same orientation (1), no closing point (VBA 'Nothing')."""
    loft.add_section_to_loft(ref(curve), 1, vba_nothing)


def keep_outer_piece(piece, whole, label):
    """
    A split keeps one side of the cut. Here we always want the piece that is
    farther from the Z axis. CATIA's docs say orientation -1 keeps
    "from the cut point to the end of the curve", which is that piece; this
    measures the result anyway and flips the split if CATIA kept the other side.
    """
    try:
        r_whole = spa.get_measurable(ref(whole)).get_minimum_distance(ref(z_axis))
        r_piece = spa.get_measurable(ref(piece)).get_minimum_distance(ref(z_axis))
    except Exception as exc:
        print(f"      (could not measure {label}: {exc}; keeping CATIA's result)")
        return
    if r_piece < r_whole + 1.0:  # the kept piece still reaches the inner end: wrong side
        piece.invert_orientation()
        update(f"{label} (flipped to the outer piece)")


def thicken(surface, thickness, name):
    """Thick Surface, split evenly on both sides of the surface."""
    solid = shpfac.add_new_thick_surface(ref(surface), 0, thickness / 2, thickness / 2)
    solid.name = name
    update(name)
    return solid


def circular_pattern(feature, count, name):
    pattern = shpfac.add_new_circ_pattern(
        feature,          # shape to copy
        1,                # copies in radial direction
        count,            # copies in angular direction
        1.0,              # radial step (unused with 1 radial copy)
        360.0 / count,    # angular step
        1, 1,             # position of the original in the pattern
        ref(origin),      # rotation centre (point)
        ref(z_axis),      # rotation axis (line)
        True,             # reversed axis
        0.0,              # rotation angle of the instances
        True,             # radius aligned
    )
    pattern.set_rotation_axis(ref(z_axis))
    pattern.name = name
    update(name)
    return pattern


def sketch_on(plane, name):
    sketch = body.sketches.add(ref(plane))
    sketch.name = name
    return sketch, sketch.open_edition()


# =========================================================================== #
# Build
# =========================================================================== #
print("\n# ----- Generating impeller -----\n")

plane_xy = part.origin_elements.plane_xy
hide(plane_xy, part.origin_elements.plane_yz, part.origin_elements.plane_zx)
part.in_work_object = body

# 1. Z axis --------------------------------------------------------------------
z_dir = hsf.add_new_direction_by_coord(0, 0, 1)
origin = add(hsf.add_new_point_coord(0, 0, 0), "origin_point")
z_axis = add(hsf.add_new_line_pt_dir(ref(origin), z_dir, -10, 60, False), "z_axis")
update("Z axis")

# 2. Hub surface -----------------------------------------------------------------
# The profile meets the axis at an angle, which would leave a small cone point at
# the top of the dome, and CATIA cannot thicken (offset) a surface there. The
# first APEX_TRIM mm are cut off before revolving. The shape everywhere else is
# unchanged, and the bore in step 9 removes that area anyway.
hub_profile = spline_through(HUB_PROFILE, "hub_profile")
update("hub profile")
apex_cut = add(hsf.add_new_point_on_curve_from_distance(ref(hub_profile), APEX_TRIM, False),
               "hub_apex_cut")
hub_profile_trim = add(hsf.add_new_hybrid_split(ref(hub_profile), ref(apex_cut), -1),
                       "hub_profile_trimmed")
update("hub profile trimmed at the apex")
keep_outer_piece(hub_profile_trim, hub_profile, "hub profile trim")

hub_surface = add(hsf.add_new_revol(ref(hub_profile_trim), 0, 360, ref(z_axis)), "hub_surface")
update("hub surface")

# 3. Main blade curves -----------------------------------------------------------
planform = spline_through(BLADE_PLANFORM, "blade_planform")
update("blade planform")

hub_curve = hsf.add_new_project(ref(planform), ref(hub_surface))
hub_curve.normal = False       # project straight down along Z ...
hub_curve.direction = z_dir    # ... instead of normal to the hub
add(hub_curve, "projection_spline1")
update("blade curve on hub")

shroud_profile = spline_through(SHROUD_PROFILE, "shroud_profile")
shroud_surface = add(hsf.add_new_revol(ref(shroud_profile), 0, 360, ref(z_axis)), "shroud_surface")
update("shroud surface")

shroud_curve = add(hsf.add_new_project(ref(hub_curve), ref(shroud_surface)), "projection_spline2")
update("blade curve on shroud")

# Leading edge: line between the start points of the two curves (ratio 0 = start).
le_hub = add(hsf.add_new_point_on_curve_from_percent(ref(hub_curve), 0.0, False), "le_point_hub")
le_shroud = add(hsf.add_new_point_on_curve_from_percent(ref(shroud_curve), 0.0, False), "le_point_shroud")
le_line = add(hsf.add_new_line_pt_pt(ref(le_hub), ref(le_shroud)), "big_blade_leading_edge")
update("main blade leading edge")

# 4. Main blade surface (loft = multi-sections surface) --------------------------
big_blade = hsf.add_new_loft()
add_loft_section(big_blade, hub_curve)
add_loft_section(big_blade, shroud_curve)
big_blade.add_guide(ref(le_line))
add(big_blade, "big_blade")
update("main blade surface")

# 5. Splitter blade: blade curves rotated half a pitch, outer part only ----------
splitter_curves = []
splitter_starts = []
for curve, length, where in ((hub_curve, SPLITTER_LENGTH_HUB, "hub"),
                             (shroud_curve, SPLITTER_LENGTH_SHROUD, "shroud")):
    rotated = add(hsf.add_new_rotate(ref(curve), ref(z_axis), SPLITTER_ANGLE), f"rot_curve_{where}")
    # distance measured from the far (outlet) end of the curve -> True
    start = add(hsf.add_new_point_on_curve_from_distance(ref(rotated), length, True),
                f"splitter_start_{where}")
    # orientation -1 = keep from the cut point to the end of the curve (outlet side)
    piece = add(hsf.add_new_hybrid_split(ref(rotated), ref(start), -1), f"splitter_curve_{where}")
    update(f"splitter curve on {where}")
    keep_outer_piece(piece, rotated, f"splitter curve on {where}")
    splitter_curves.append(piece)
    splitter_starts.append(start)

splitter_le = add(hsf.add_new_line_pt_pt(ref(splitter_starts[0]), ref(splitter_starts[1])),
                  "small_blade_leading_edge")
update("splitter leading edge")

small_blade = hsf.add_new_loft()
add_loft_section(small_blade, splitter_curves[0])
add_loft_section(small_blade, splitter_curves[1])
small_blade.add_guide(ref(splitter_le))
add(small_blade, "small_blade")
update("splitter blade surface")

# 6. Solids: hub shell and blades, then pattern the blades ------------------------
part.in_work_object = body
hub_shell = thicken(hub_surface, HUB_THICKNESS, "hub_shell")
big_blade_solid = thicken(big_blade, BLADE_THICKNESS, "big_blade_solid")
small_blade_solid = thicken(small_blade, BLADE_THICKNESS, "small_blade_solid")
circular_pattern(big_blade_solid, N_BLADES, "big_blade_pattern")
circular_pattern(small_blade_solid, N_BLADES, "small_blade_pattern")

# 7. Sleeve under the hub: ring from z = 2 up to the underside of the hub --------
plane_2mm = add(hsf.add_new_plane_offset(ref(plane_xy), SLEEVE_PLANE_Z, False), "plane_2mm")
update("plane z = 2")

sleeve_sketch, f2d = sketch_on(plane_2mm, "sleeve_sketch")
f2d.create_closed_circle(0, 0, SLEEVE_R_OUT)
f2d.create_closed_circle(0, 0, BORE_R)
sleeve_sketch.close_edition()
update("sleeve sketch")

sleeve = shpfac.add_new_pad(sleeve_sketch, 10)
sleeve.direction_orientation = cat_prism_orientation.index("catRegularOrientation")
sleeve.first_limit.limit_mode = cat_limit_mode.index("catUpToNextLimit")
sleeve.name = "sleeve"


def reverse_sleeve():
    sleeve.direction_orientation = cat_prism_orientation.index("catInverseOrientation")


update_or_reverse("sleeve (pad up to next)", reverse_sleeve)

# 8. Ribs between sleeve and hub -------------------------------------------------
rib_sketch, f2d = sketch_on(plane_2mm, "rib_sketch")
f2d.create_line(SLEEVE_R_OUT, 0, SLEEVE_R_OUT + RIB_LENGTH, 0)
rib_sketch.close_edition()
update("rib sketch")

rib = shpfac.add_new_stiffener(rib_sketch)
rib.is_from_top = True
rib.thickness.value = RIB_THICKNESS
rib.name = "rib"
update_or_reverse("rib (stiffener)", rib.reverse_depth)
circular_pattern(rib, N_RIBS, "rib_pattern")

# 9. Bore through everything -----------------------------------------------------
# Mirrored 60 mm depth: cuts through the whole part whichever way the pocket
# points, so it does not depend on the sketch direction.
bore_sketch, f2d = sketch_on(plane_2mm, "bore_sketch")
f2d.create_closed_circle(0, 0, BORE_R)
bore_sketch.close_edition()
update("bore sketch")

bore = shpfac.add_new_pocket(bore_sketch, 60)
bore.is_symmetric = True
bore.name = "bore"
update("bore (pocket)")

# 10. Collar around the bore on top of the hub --------------------------------
plane_33mm = add(hsf.add_new_plane_offset(ref(plane_xy), COLLAR_PLANE_Z, False), "plane_33mm")
update("plane z = 33")

collar_sketch, f2d = sketch_on(plane_33mm, "collar_sketch")
f2d.create_closed_circle(0, 0, COLLAR_R_OUT)
f2d.create_closed_circle(0, 0, BORE_R)
collar_sketch.close_edition()
update("collar sketch")

collar = shpfac.add_new_pad(collar_sketch, COLLAR_HALF_HEIGHT)
collar.is_symmetric = True
collar.name = "top_collar"
update("top collar")

# Finish -------------------------------------------------------------------------
hide(construction)
try:
    application.active_window.active_viewer.reframe()
except Exception:
    pass  # only cosmetic

print(f"\nDone: impeller built in {document.name}\n")
