"""TTF->LFF engine package.

Layering:
  ``engine.common``      — shared kernel: render, skeleton, writers, config, results, optimize, simplify
  ``engine.pipeline``    — ★ product path (contour → centerline → LFF/GFont)
  ``fontconv_contour``   — thin compatibility facade → pipeline
  ``fontconv_gfont``     — thin compatibility facade → pipeline + gfont writer
  ``fontconv_hybrid``    — libraries used by pipeline (routing, arcs, centerline)
"""
