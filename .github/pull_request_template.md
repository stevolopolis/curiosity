## What

<!-- The change in a few sentences, then why, with the alternatives turned down. -->

## Results

<!-- Experiment PRs only; delete otherwise. "Pending" with the sweep tag and job IDs while the
runs go. Then: one line naming the main metric and its reduction (split, step, n, seeds, the
selection rule); a few bullets of findings; the key figures (from a fig/ tag); the wandb group
link. -->

## Changes

<!-- One bullet per file or area. -->

## Notes for review

<!-- Each review finding and what was done about it. Surprises, renames, anything that changes
behaviour quietly. If stacked: the branch this merges into. -->

## Environment checklist

<!-- PRs that add or change an environment (conf/online/environment/) only; delete otherwise. -->

- [ ] one yaml, `conf/online/environment/<name>.yaml`, with all five parts: setup, curriculum,
      collector, goals, heldout
- [ ] its goal and held-out files beside it, in JSON; no episode gives both train and eval pairs
- [ ] no goal pair whose start already meets its goal (`validate` checks it)
- [ ] per stage: train pairs >= 1 (past them the stream repeats them), eval pairs >= 150,
      held-out segments >= 100
- [ ] the held-out file from `python -m online.collect <name> <out>`, or its source in the
      yaml's comment
- [ ] its oracle goals files, named under `oracle_long_goals` and `oracle_short_goals`, from
      `python -m online.collect_oracle_goals <name> --set <set> --ckpt-base-path <release model
      dir>`: per stage 150 eval pairs with their tags
- [ ] `python -m pytest tests` passes; its counts are in `## Checks`

## Checks

<!-- Each check, the commit it ran at and its outcome. -->
