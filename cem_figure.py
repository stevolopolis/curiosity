"""Six-row suite figure of the CEM-search arms with analysis/readout.py (standard sweep snapshot, unchanged).

readout colours a curve by its policy's ORDER slot and draws a refinement (<parent>_<variant>) dashed in
its parent's colour, so three prederror refinements would share one colour. This wrapper appends the three
planner arms to ORDER with their own palette colours (#1baf7a, #6250d6, #e87ba4: readout's palette slots
2, 6, 4, unused by contact and prederror; #e34948 was too close to prederror's orange) and then runs readout's figure command as is.
Usage: python cem_figure.py <out> <label:env=run_dir> ...  (cwd = a sweep snapshot holding analysis/readout.py)
"""
import sys
sys.path.insert(0, ".")
from analysis import readout as r

for name, colour in (("fixed4x", "#1baf7a"), ("shrinking", "#6250d6"), ("dns", "#e87ba4")):
    r.ORDER.append(name)
    r.CATEGORICAL.append(colour)
r.main(["figure"] + sys.argv[1:])
