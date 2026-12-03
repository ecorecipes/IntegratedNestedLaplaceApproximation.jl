# R's contourLines (grDevices), for fmesher's non-convex hulls.

INLA.contour_lines(::GPLBackend, x, y, z, levels) =
    INLA.ContourLine[(level = l.level, x = l.x, y = l.y) for l in INLACompatGPL.contour_lines(x, y, z, levels)]
