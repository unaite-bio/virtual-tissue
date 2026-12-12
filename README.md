<!-- README open items (clear each line when done, delete the block when empty):
- Where things stand: update when #11, #14 to #25 and #29 merge
- The data: update the Causer H&E paragraph if the authors send the full-resolution scan
- Figure: assets/readme/project-overview.png is the figure from the 30 Nov 2026 project description; replace it if the team changes that figure
- Licence: no LICENSE file yet; replace the line when the team adds one
-->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/unaite-logo-reversed.png">
    <img src="assets/readme/unaite-logo.png" width="420" alt="Unaite Fellowship for AI in Biology">
  </picture>
</p>

<h1 align="center">Virtual Tissue</h1>

<p align="center"><i>when does combining tissue AI models help?</i></p>

<p align="center">
  An open benchmark of published, pretrained encoders for <b>H&amp;E</b>, <b>spatial RNA</b> and <b>spatial protein</b>,<br>
  and of the methods that fuse them, on public <b>head and neck cancer</b> data.<br>
  One code base runs every method the same way and records every run.<br>
  The question is when fusion captures more tissue biology than the best single modality.
</p>

<p align="center">
  <b>Unaite Fellowship for AI in Biology</b> &nbsp;·&nbsp; Inaugural cohort, Paris &nbsp;·&nbsp; 2026-27
</p>

<p align="center">
  <a href="#how-we-test-it"><b>◆ How we test it&nbsp;→</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="#where-things-stand">Where things stand</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Unaite_Fellowship-2026--27-171A41" alt="Unaite Fellowship 2026-27">
  <img src="https://img.shields.io/badge/modalities-H%26E_%C2%B7_spatial_RNA_%C2%B7_spatial_protein-6E62D9" alt="modalities: H&amp;E, spatial RNA, spatial protein">
  <img src="https://img.shields.io/badge/cancer-head_and_neck-6E62D9" alt="cancer: head and neck">
  <img src="https://img.shields.io/badge/data-public-5D6B7A" alt="data: public">
</p>

<p align="center">
  <img src="assets/readme/project-overview.png" width="100%" alt="The project in four steps. Measure: an H&amp;E image, spatial RNA and spatial protein from the same tumour. Align: line the images up with published registration tools, then score each alignment on biology. Encode and fuse: published, pretrained H&amp;E, RNA and protein encoders, combined by fusion methods, in one open code base that runs every method the same way and records every run. Test: one modality at a time, the value of fusion, where RNA and protein disagree, and whether the answers hold on tissue the models were not trained on.">
</p>

---

## The question

A tumour can now be measured in several ways on the same piece of tissue. An H&E stain shows its
structure, spatial transcriptomics shows which genes are active in each small region, and
multiplexed protein imaging shows which proteins each cell carries. Large AI models pretrained on
huge datasets, called foundation models or encoders, now exist for each of these measurements, and
they are increasingly combined in the hope that together they describe the tissue better than any
one alone.

Each model has mostly been tested on its own, on data similar to what it was trained on, and rarely
on more than two kinds of measurement at once. So it is still unclear when combining them adds
biology, whether a combined model uses every measurement or leans on one, and whether it keeps the
places where RNA and protein genuinely disagree. Those disagreements can matter: a gene can be
active while its protein stays low, and treatment decisions often rest on the protein.

**Our research question:** when does combining pretrained encoders for H&E, spatial RNA and spatial
protein capture more tissue biology than the best single modality?

We hope to learn which questions about tumour tissue need more than one modality, which fusion
methods use every modality they are given, and where combined representations keep, or average
away, real differences between RNA and protein. Alongside that comes an open benchmark that others
can add their own methods to.

## How we test it

The figure above shows the project in four steps.

1. **Measure.** We use public head and neck cancer datasets in which H&E, spatial RNA and spatial
   protein were measured on the same or neighbouring tissue sections (see [the data](#the-data)).
2. **Align.** We line the images up with published registration tools and score each alignment on
   biology: do the cells that carry a tumour protein fall where a pathologist marked tumour?
3. **Encode and fuse.** We run published pretrained encoders for each modality, and methods that
   fuse them, through one open code base that runs every method the same way and records every run.
4. **Test.** We measure what tissue biology each representation captures, leaving each modality
   out in turn. The four tests are the four parts of the question: how much known tissue biology
   each encoder captures on its own; whether combining beats the best single modality, and whether
   every modality is used; whether the places where RNA and protein disagree are kept or averaged
   away; and whether the answers hold on tissue the models were not trained on.

Candidate metrics and controls are set out in [`project_proposal.md`](project_proposal.md) §4. The
final set is still open.

## The code base: USBB

USBB, the Unaite Spatial Biology Benchmark, is the code that runs every method of the benchmark
(encoders, baselines, fusion and integration methods) the same way, on the same data, and keeps a
record of each run. A run passes through four stages.

| Stage | What happens | In review |
|---|---|---|
| **Store** | Each dataset is kept in SpatialData stores, one per registered coordinate frame, in µm. A store records the registration error that remains, and every spot and cell records its section, sample and patient, so data can be split by patient whatever the store. | [#19](https://github.com/unaite-bio/virtual-tissue/pull/19) |
| **Prepare** | Validates a store and writes a method's inputs: a train and a test folder with one h5ad file per modality, raw values and unit IDs. H&E arrives as patches cut at the method's resolution. | [#20](https://github.com/unaite-bio/virtual-tissue/pull/20) |
| **Run** | `usbb run` runs one method in its own environment and writes one output file and `RUN.json`, the record of how the result was made. A result is reused while its run key (a hash of the method's code and card, settings, seed, input data, weights and environment) is unchanged. | [#17](https://github.com/unaite-bio/virtual-tissue/pull/17), [#22](https://github.com/unaite-bio/virtual-tissue/pull/22) |
| **Evaluate** | A separate layer reads the outputs and method cards and writes scores. Splits, metrics and controls are still to be designed; #24 adds the entry point that lists finished runs. | [#24](https://github.com/unaite-bio/virtual-tissue/pull/24) |

Each method has a card, `card.yaml`, that says what it takes and gives, its fit mode (frozen,
fitted on training data only, or transductive: fitted on the test data without labels and flagged
in every result), its environment group, its held-out status for each dataset and, for pretrained
models, the pinned weights and their hashes. Listing methods reads only the cards. Every row of every file carries its unit ID, so
results from different methods join safely. The stages follow the structure of
[Open Problems](https://openproblems.bio), so each can become an Open Problems component later.

**Evaluation never imports a method: it reads only output files and cards, so every method is
scored in the same way.**

The code arrives in twelve stacked pull requests,
[#14](https://github.com/unaite-bio/virtual-tissue/pull/14) to
[#25](https://github.com/unaite-bio/virtual-tissue/pull/25), with a one-page tour of the design in
[#11](https://github.com/unaite-bio/virtual-tissue/pull/11). None of them is merged yet.

## The data

All the data in use is public.

| Dataset | What it holds | Status |
|---|---|---|
| [Causer et al. 2023](https://doi.org/10.1038/s41698-023-00444-2), *npj Precision Oncology* | One HPV-positive oropharyngeal tumour (sample MAR21) with all three modalities: Visium and H&E on one section, with pathologist annotations, and PhenoCycler (CODEX) imaging of 11 protein markers on a neighbouring section. | Explored in a [notebook on main](notebooks/Christian_EDA/Christian_Causer_et_al_2023.ipynb). Registration of the protein image onto the H&E and Visium, comparing VALIS, SimpleITK, STalign and ANTs, is in review in [#29](https://github.com/unaite-bio/virtual-tissue/pull/29). |
| [Haist et al. 2026](https://doi.org/10.1016/j.ccell.2026.01.003), *Cancer Cell* | 78 patients on three tissue microarrays: 53-marker CODEX protein imaging and H&E, and a 98-gene RNA imaging panel on neighbouring sections of one microarray. | Alignment in progress. |
| 10x Genomics tonsil, Visium CytAssist Gene and Protein Expression | RNA and 35 antibodies at the same Visium spots, with H&E on the same section. Tonsil tissue, used to develop and test the code base. | Reader in review in [#20](https://github.com/unaite-bio/virtual-tissue/pull/20). |

**Causer's H&E is too coarse for the pathology encoders.** The public download holds only the
downsampled image that 10x Genomics' Space Ranger software produces, at 3.28 µm per pixel, and
pathology encoders expect about 0.5 µm per pixel. The code base does not upsample: it refuses an H&E
image coarser than a method expects ([#20](https://github.com/unaite-bio/virtual-tissue/pull/20)).
We have asked the authors for the full-resolution scan. Until it arrives, Causer's H&E cannot go
through the H&E encoders.

Further candidate datasets, and which encoders could have seen each one during training, are in
[`project_proposal.md`](project_proposal.md) §3.

## Where things stand

As of 7 December 2026.

- **The plan.** The question and the four tests above come from the team's project description of
  30 November 2026. [`project_proposal.md`](project_proposal.md) (27 October 2026) is the first
  full plan, with candidate methods, metrics, controls and dataset checks in detail. Where the two
  differ, this README describes the current plan.
- **Methods.** The [methods index](src/usbb/methods/README.md) lists 56 candidate methods: H&E, RNA
  and protein encoders, a joint H&E and protein encoder, H&E-to-protein translators, fusion and
  integration methods, a cell-to-spot matcher and a negative control, each with a verdict on how it
  can be used and a priority tier. Guides are written for UNI2-h, Eva, scGPT and SpatialGlue.
- **Code base.** In review in [#14](https://github.com/unaite-bio/virtual-tissue/pull/14) to
  [#25](https://github.com/unaite-bio/virtual-tissue/pull/25). The first six methods come with it:
  random features, highly variable genes with PCA, mean marker intensity and concatenation in
  [#21](https://github.com/unaite-bio/virtual-tissue/pull/21), and Phikon-v2 with an ImageNet
  ResNet50 baseline in [#23](https://github.com/unaite-bio/virtual-tissue/pull/23).
- **Data.** Causer's registration is in review in
  [#29](https://github.com/unaite-bio/virtual-tissue/pull/29); Haist's alignment is in progress;
  Causer's full-resolution H&E has been requested from the authors.
- **Evaluation.** Splits, metrics and controls are still open.
- **Results.** None yet. No encoder or fusion method has been run on the head and neck data.

## Add a method

A method lives in one folder, `src/usbb/methods/<method_id>/`, with four files: `card.yaml`,
`method.py`, `README.md` (its guide) and a test.

1. **Find it** in the [methods index](src/usbb/methods/README.md) and open a
   [Method issue](.github/ISSUE_TEMPLATE/method.md).
2. **Write its guide** if it has none: copy the
   [guide template](src/usbb/methods/_template/README.md) to
   `src/usbb/methods/<method_id>/README.md` and fill it in.
3. **Write the card and the method,** starting from the closest example: Phikon-v2, the worked
   example for a pretrained H&E encoder, in [#23](https://github.com/unaite-bio/virtual-tissue/pull/23);
   `hvg_pca` or `mean_intensity` for a baseline fitted on our data, `concat` for fusion and
   `random_features` for a control, in [#21](https://github.com/unaite-bio/virtual-tissue/pull/21).
4. **Test it and open the pull request,** ticking the "Adding a method" boxes in the
   [pull request template](.github/PULL_REQUEST_TEMPLATE.md), and update the method's row in the
   index.

The full steps, with environment groups and the contract test, are in the codebase tour in
[#11](https://github.com/unaite-bio/virtual-tissue/pull/11). Steps 3 and 4 need the code base in
review.

## Get started

Setup and the team's workflow (issue, branch, pull request, one approval and green CI, then
squash-merge) are in [`CONTRIBUTING.md`](CONTRIBUTING.md). Once the code base is merged, an
experiment file says what to run, and `usbb launch experiments/<name>.yaml` runs every method in it
that has no complete run yet ([#22](https://github.com/unaite-bio/virtual-tissue/pull/22)):

```yaml
# from experiments/dev_tonsil.yaml, in review in #22
dataset: data/processed/tenx_tonsil/
unit: spot
seed: 0
methods:
  - random_features
  - mean_intensity
  - concat: {inputs: [random_features, mean_intensity]}
```

## Repository layout

On `main`, 7 December 2026:

```
project_proposal.md        the first full plan (27 Oct 2026): methods, metrics, controls, dataset checks
CONTRIBUTING.md            setup, the pull request workflow and house rules
src/usbb/methods/          methods index, guide template and four method guides
src/model/                 placeholder package, replaced by usbb in #14
notebooks/Christian_EDA/   exploration of the Causer data
tests/                     smoke test
.github/                   issue and pull request templates; CI runs ruff and pytest on every pull request
assets/                    README images and the image in the proposal
environment.yml            conda environment, locked in conda-lock.yml (pixi proposed in #25)
```

In review: the `usbb` package in `src/usbb/`, environment groups in `envs/`, experiment files in
`experiments/` and their tests ([#14](https://github.com/unaite-bio/virtual-tissue/pull/14) to
[#25](https://github.com/unaite-bio/virtual-tissue/pull/25)); the design documents in `docs/`
([#11](https://github.com/unaite-bio/virtual-tissue/pull/11)); registration notebooks and scripts
([#29](https://github.com/unaite-bio/virtual-tissue/pull/29)).

## Team

**Fellows:** Christian Langridge · Gary Klajer · Raphaël Rubrice · Amine Ould · Faith Ogundimu

**Mentors:** Jérémie Kalfon (main mentor) · Cécile Badoual · Quentin Garrido

Part of the [Unaite Fellowship for AI in Biology](https://fellowship.unaite.fr), inaugural cohort,
Paris, 2026-27.

## License

The repository has no licence file yet.

---

<p align="center">
  <sub>An open benchmark that others can add their own methods to.<br>
  Virtual Tissue&nbsp;·&nbsp;<a href="https://fellowship.unaite.fr">Unaite Fellowship for AI in Biology</a>&nbsp;·&nbsp;Paris, 2026-27</sub>
</p>
