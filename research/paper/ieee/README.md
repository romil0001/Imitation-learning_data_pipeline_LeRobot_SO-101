# IEEE journal manuscript

This directory contains the journal-style manuscript for the SO-101 visuomotor platform.

Regenerate figures and numeric tables from the stored logs, then compile:

```bash
python research/scripts/make_ieee_figures.py
cd research/paper/ieee
make
```

The figure script needs NumPy, Matplotlib, and the local `so101` package for forward kinematics. Protocol rates are recomputed from `outputs/eval/**/result.json`. Training curves are diagnostics. Fixture summaries are not used.

`IEEEtran.cls` is vendored in this directory so the manuscript can be compiled without a system install of the class.
