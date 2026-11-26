"""How a submission is measured and judged — everything except what the task IS.

`task.py` holds the task: the prompt, the row data, the taskset. This package holds the
machinery `correct()` calls to turn a submission into a number:

    stats        measure logical reads of one statement, via the shell's `.stats on`
    golden       validate the reference solution and measure it — the scale's denominator
    constraints  apply the submitted DDL and enforce the prompt's index rules
    integrity    did the submitted DDL change anything it was not allowed to change
    submission   run the submitted statement: compare its rows, then measure it
    auxiliary    the small shared pieces: the fresh grading box, the hardened `sqlite3`
                 command, reading files out of a box, comparing result sets, reading
                 index shapes, and TaskAuthoringError itself

Nothing here imports `task.py`. The dependency runs one way — the task knows how it is
graded, the grader does not know what task it is grading — which is what keeps these usable
for a second taskset row without touching them."""
