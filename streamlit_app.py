"""
TRACERS Turbulence Lab

Turbulence diagnostics for data of NASA's TRACERS mission in the browser. This file starts the app.
mission.py describes the mission and lists the pages; the pages themselves are in the package sunearthlab.
"""

from sunearthlab import app

import mission          # noqa: F401, tells the package which mission this is

app.run()
