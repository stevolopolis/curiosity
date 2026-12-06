"""Six-row suite figure of the tuning runs with analysis/readout.py (tuning sweep snapshot, unchanged).

readout colours a curve by its policy's ORDER slot. The two alternating arms are new policies, so this
wrapper appends them to ORDER with the next unused palette colours (ORDER slots 3, 4: #eda100, #e87ba4)
and then runs readout's figure command as is. prederror_newcode is a refinement of prederror (dashed).
Usage: python tuning_figure.py <out> <label:env=run_dir> ...  (cwd = the tuning sweep snapshot)
"""
import sys
sys.path.insert(0, ".")
from analysis import readout as r

for name, colour in (("headboth", "#eda100"), ("headcontact", "#e87ba4")):
    r.ORDER.append(name)
    r.CATEGORICAL.append(colour)
r.main(["figure"] + sys.argv[1:])
