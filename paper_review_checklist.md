# Teammate review checklist

Per the assignment rubric, the short story must be reviewed by a teammate to confirm that **they fully understand the paper from your write-up alone** — i.e. you have not skipped over details that are clear to you only because you read the original paper.

The teammate should walk through the Medium article + slide deck + video and check that they can answer every question below *without consulting the original paper*.

## A. Motivation
- [ ] Why is "GPT for graphs" hard? Name the three heterogeneity gaps.
- [ ] Give one industrial domain that is graph-shaped and explain why.

## B. The unified framework
- [ ] Name the three axes of the framework.
- [ ] For each axis, give two distinct choices.
- [ ] Place a named method (e.g. GraphGPT) into the cube.

## C. Three-tier taxonomy
- [ ] Define *universal*, *task-specific*, *domain-specific* GFMs.
- [ ] For each tier, name two representative methods.
- [ ] Which tier is currently most empirically successful, per the survey, and why?

## D. Empirical patterns
- [ ] Where do LLM-only backbones win? Where do they fail? Why?
- [ ] What is *negative transfer* and when does it appear in the survey?
- [ ] How does graph prompt-tuning compare to full fine-tuning in low-data settings?

## E. Theory
- [ ] State the survey's transferability bound in one sentence.
- [ ] What is the empirical evidence for emergent behavior in GFMs, and why is it tentative?

## F. Datasets & benchmarks
- [ ] Name three node-level, three link-level, and three graph-level datasets used.
- [ ] What are the three new cross-domain "ImageNet-of-graphs" candidate benchmarks?
- [ ] Why does the survey flag pretrain/eval leakage as an open problem?

## G. Open problems
- [ ] List all five open problems in the survey.
- [ ] Defend your own opinion on which is the *real* bottleneck.

## H. Reproduction
- [ ] Run `reproducibility/run_experiment.py` end-to-end on a laptop.
- [ ] Confirm the BoW vs. LLM-encoded GCN gap is in the expected ~2 pp range.
- [ ] Read `reproducibility/README.md` and explain *which slot of the cube* the experiment occupies.

## I. Communication
- [ ] Are all figures captioned and sourced (Wang et al. 2025 vs. redrawn vs. mine)?
- [ ] Is the Medium article paraphrased throughout — no copy-paste from the paper?
- [ ] Is the video script readable end-to-end without ad-libbing?
- [ ] Does the slide deck stand alone if a viewer mutes the video?

---

**Reviewer name**: _______________________
**Date reviewed**: _______________________
**All boxes ticked?** ☐ yes ☐ no — if no, list gaps below:

> *(reviewer's notes here)*
