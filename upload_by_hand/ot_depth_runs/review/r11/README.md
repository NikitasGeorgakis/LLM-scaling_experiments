# R11: the matched constructions on the screens besides the selection pools

`hard_ot` for GPT-2 Large on pools D, E and H and for Llama-3.2-1B on H, and
`barycenter` at position 34 of GPT-2 Large on D and E: 6 jobs, 507 grid
points. `r11_results.tgz` holds the outputs and logs as the jobs wrote them;
the numbers are in `../../results/R11/`. `check_two_stage.py` applies the two
stages of these jobs to the screens that had the full grid at every position;
its output is in `outputs/`. R10-R14 are described together in
`../r10/README.md`.
