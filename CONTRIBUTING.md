# Contributing

## Contribute a case

1. Run the [Quick start](README.md#quick-start) on your own training code.
2. If you get a solid speedup or a non-trivial optimization trajectory, open a [case submission](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/new?template=case-submission.yml).
3. An [automatic check](#the-automatic-check) comments on the issue with what it could verify from your repository. We review it. Once it is labelled `accepted`, open a pull request that adds it to [Results](README.md#results).
4. When the pull request is merged, you appear among this repository's contributors.

### What we look for

- **A frozen judge PASS.** `bench.py check` passes (bitwise or statistical) on the original workload, and the judge's hash is the one recorded before optimization started.
- **A real gain or a trajectory worth reading.** A speedup that clears the judge's benefit gate, or rounds that teach something: what was tried, what the judge rejected and why.
- **Reproducibility.** A public repository and commands that reproduce the numbers. Extrapolated numbers are marked as estimates.

Labels: `needs-review` → `accepted` or `changes-requested`. Cases we consider for the benchmark also get `bench-candidate`. We may ask for logs or rerun the judge.

### The automatic check

When a case issue is opened or edited, a workflow reads the optimized repository and posts one comment, updated on every edit, with a row per check. It reads the records the repository commits; it does not rerun the judge, and it never runs code from the repository. Each row is PASS, MISMATCH, NOT FOUND (the repository has nothing to check), NOT APPLICABLE (for example gate 3 on a bitwise N0 case) or NOT AVAILABLE (the check cannot compute it, for example a judge hash defined in a form it does not know). Reviewers start from that comment and check by hand what it could not.

| Check | What it compares | What the repository needs |
|---|---|---|
| Judge manifest | every line of `judge.sha256` with the committed file | `judge.sha256`, taken before the agent started, and the judge files it lists |
| `evaluator_sha256` | the hash recomputed from the committed judge, with the final `check.json`, `task/formulation.json` and the issue | `bench/`, `task/` and `numerics/` as frozen (a `numerics/` taken unchanged from this repository at some commit can be left out) |
| `source_digest` | the candidate tree digest recomputed from the judged commit, with the final `check.json` | the judged tree as a commit, named in the issue's "Judged commit" |
| Final check | `status` PASS, `final` true, not `quick`, `n1` or `skip_timing`, tier N2 or below; its speedup with the issue's | the final check's `check.json` |
| Gate 3 | `numerics.trajectory.bound` recomputed with this repository's `numerics`, with the committed trajectory report | the final check's trajectory recordings in its directory, and the frozen trajectory file |
| Trajectory σ | σ recomputed from the reference recordings, with the frozen trajectory file | the reference trajectory recordings |
| Calibration | the leave-one-out of gate 3 (`numerics.trajectory.leave_one_out`, once this repository's `numerics` has it) on the legitimate variant and the control arm | their trajectory recordings, and the leave-one-out report (`numerics-trajectory-loo@1`) that names them |

Records can be anywhere in the repository; the check finds them by file name and schema (`check.json`-style results with `status` and `evaluator_sha256`, `numerics-trajectory@1` recordings, `numerics-trajectory-frozen@2`). If the default branch holds none, it reads the branch that holds the most. To see the comment before you submit, run the same check:

```bash
python3 scripts/verify_case.py --repo https://github.com/you/Faster-Project --commit <judged commit> --issue-body issue.md
```

### The pull request

Change only the docs; your code stays in your repository.

- `README.md` and `README.zh-CN.md`: one row in the domain's table, the count and project list in the domain's summary line, and the project count in the image alt texts and in the repository layout.

  ```markdown
  | [Faster-Project](https://github.com/you/Faster-Project) by [@you](https://github.com/you) | One-line workload | **2.10×** |
  ```

- `docs/results/<domain>.md`: a section in the same layout as the others (speedup, hardware, measurement scope, validation, links), and the project in the list under the title.
- `docs/results/README.md`: the project in its domain row, and the counts.
- `docs/figures/make_results_overview.py`: a row in `PROJECTS`, kept sorted by speedup, and the project's name in `COMMUNITY`; run `python3 docs/figures/make_results_overview.py` to redraw the result figures in both READMEs.
- `docs/assets/readme/render.py`: the project count in the results card text, and the top speedup or the domain count if they change. With Google Chrome installed, run `python3 docs/assets/readme/render.py card-results` to redraw the cards; otherwise take them from the check below.

For a domain not listed yet, add a new block in the same form, and an entry in `DOMAINS` in both Python files: its name and color in `make_results_overview.py`, its tile on the results card in `render.py`. Commit with an email linked to your GitHub account; otherwise GitHub cannot credit you as a contributor.

Before you push, run `python3 docs/figures/check_results.py`. It compares all of the above with `PROJECTS` (counts, each domain's projects, speedups, estimate and contributor marks) and lists every disagreement with its file and line. The same check runs on the pull request, which also redraws the SVG figures and, if the card text changed, the PNG cards. If the committed figures differ, the check fails, and the run's `results-figures` artifact holds the redrawn files: copy them into your branch at the same paths. The `results-cards-preview` artifact holds the PNG cards as the runner draws them, to look at before a merge. Writing the listings is up to you; the figures can come from the check. After a merge, the figures are redrawn on `main` and any change is proposed in a pull request.

## Other contributions

Bug reports, fixes and documentation are welcome as issues or pull requests. Questions: [Discord](https://discord.gg/qE7u3j9xzg) or the [WeChat group](docs/assets/wechat-group.png).
