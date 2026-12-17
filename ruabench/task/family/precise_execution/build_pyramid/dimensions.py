"""The pyramid uses the nominal LDraw brick dimensions in meters."""

LDRAW_UNIT_M = 0.0004
STUD_PITCH_M = 20 * LDRAW_UNIT_M
BODY_HEIGHT_M = 24 * LDRAW_UNIT_M
STUD_HEIGHT_M = 4 * LDRAW_UNIT_M
# Convert the earlier baked assets and their nondimensional fit parameters.
IMPORT_SCALE = 1.0 / 3.5
MASS_SCALE = IMPORT_SCALE**3
