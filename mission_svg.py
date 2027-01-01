"""
Diagrams for the mission dialog, drawn in code so they stay sharp at any size
and follow the app's colors.
"""

import numpy as np

INK = "#ededed"
MUTED = "#919197"
LINE = "rgba(237,237,237,0.28)"
ACCENT = "#8aaef5"
ACCENT_2 = "#f0b264"

W, H = 360, 220


def _path(pts) -> str:
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _earth(cx: float, cy: float, r: float) -> str:
    """Earth with its night side away from the Sun (the Sun is to the left)."""
    return (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#3b5b8f"/>'
            f'<path d="M{cx:.1f},{cy - r:.1f} A{r:.1f},{r:.1f} 0 0 1 {cx:.1f},{cy + r:.1f} Z" fill="#1c2433"/>')


def cusp_svg() -> str:
    """Dipole field lines with the two cusps, the magnetopause, and the low orbit that crosses them."""
    ex, ey, re = 196.0, 110.0, 13.0
    lines = ""
    for shell, side in ((3.2, 1), (5.2, 1), (7.4, 1), (3.2, -1), (5.6, -1), (8.6, -1)):       # 1: toward the Sun
        lat = np.radians(np.linspace(-90, 90, 121))
        r = shell * np.cos(lat) ** 2
        ok = r >= 1
        x, y = ex - side * r[ok] * np.cos(lat[ok]) * re, ey - r[ok] * np.sin(lat[ok]) * re
        lines += f'<path d="{_path(list(zip(x, y)))}" fill="none" stroke="{LINE}" stroke-width="1"/>'
    th = np.radians(np.linspace(-118, 118, 120))
    r_mp = 9.2 * (2 / (1 + np.cos(th))) ** 0.55
    mp = _path([(ex - r_ * np.cos(t) * re, ey - r_ * np.sin(t) * re) for r_, t in zip(r_mp, th) if abs(r_ * np.sin(t) * re) < 104])
    cusps = ""
    for sign in (-1, 1):
        foot = np.radians(77)
        fx, fy = ex - np.cos(foot) * re, ey + sign * np.sin(foot) * re
        cusps += (f'<path d="M{fx:.1f},{fy:.1f} L{ex - 52:.1f},{ey + sign * 92:.1f} L{ex - 30:.1f},{ey + sign * 97:.1f} Z" '
                  f'fill="{ACCENT_2}" opacity="0.5"/>')
    return f"""
<svg viewBox="0 0 {W} {H}" role="img" aria-label="The polar cusps and the low orbit of TRACERS" class="mission-svg">
  {lines}
  <path d="{mp}" fill="none" stroke="{MUTED}" stroke-width="1.3" stroke-dasharray="4 3"/>
  {cusps}
  {_earth(ex, ey, re)}
  <circle cx="{ex}" cy="{ey}" r="{re * 1.22:.1f}" fill="none" stroke="{ACCENT}" stroke-width="1.6"/>
  <path d="M30,16 l-18,0 m0,0 l4,-3 m-4,3 l4,3" stroke="{MUTED}" stroke-width="1" fill="none"/>
  <text x="34" y="19.5" fill="{MUTED}" font-size="10">to the Sun</text>
  <text x="{ex - 58:.0f}" y="24" fill="{ACCENT_2}" font-size="10.5" text-anchor="end">cusp</text>
  <text x="{ex - 58:.0f}" y="204" fill="{ACCENT_2}" font-size="10.5" text-anchor="end">cusp</text>
  <text x="{ex - 9.2 * re - 8:.0f}" y="{ey - 2:.0f}" fill="{MUTED}" font-size="10" text-anchor="end">magnetopause</text>
  <text x="{ex + 30:.0f}" y="{ey - 14:.0f}" fill="{ACCENT}" font-size="10.5">TRACERS orbit</text>
</svg>"""


def tandem_svg() -> str:
    """Two spacecraft on one orbit meet the same boundary one after the other."""
    th = np.radians(np.linspace(205, 335, 90))
    cx, cy, r = 180.0, -172.0, 330.0
    arc = lambda rr: _path([(cx + rr * np.cos(t), cy - rr * np.sin(t)) for t in th])
    at = lambda deg: (cx + r * np.cos(np.radians(deg)), cy - r * np.sin(np.radians(deg)))
    (x1, y1), (x2, y2) = at(261), at(279)
    lines = "".join(f'<line x1="{x}" y1="18" x2="{x + (x - 180) * 0.16:.1f}" y2="196" stroke="{ACCENT_2}" '
                    f'stroke-width="1" opacity="{o}"/>' for x, o in ((126, 0.35), (144, 0.6), (162, 0.9), (180, 1), (198, 0.9),
                                                                    (216, 0.6), (234, 0.35)))
    body = lambda x, y: (f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" rx="2" fill="{INK}"/>'
                         f'<line x1="{x - 17:.1f}" y1="{y:.1f}" x2="{x + 17:.1f}" y2="{y:.1f}" stroke="{INK}" stroke-width="1"/>')
    return f"""
<svg viewBox="0 0 {W} {H}" role="img" aria-label="Two spacecraft cross the cusp one after the other" class="mission-svg">
  {lines}
  <path d="{arc(r)}" fill="none" stroke="{ACCENT}" stroke-width="1.5"/>
  {body(x1, y1)}{body(x2, y2)}
  <line x1="{x1:.1f}" y1="{y1 + 16:.1f}" x2="{x2:.1f}" y2="{y2 + 16:.1f}" stroke="{MUTED}" stroke-width="1"/>
  <text x="180" y="{y1 + 32:.1f}" fill="{INK}" font-size="10.5" text-anchor="middle">10 to 120 s</text>
  <text x="180" y="12" fill="{ACCENT_2}" font-size="10.5" text-anchor="middle">cusp field lines</text>
  <text x="10" y="{at(226)[1] - 12:.1f}" fill="{ACCENT}" font-size="10.5">orbit, 590 km</text>
</svg>"""
