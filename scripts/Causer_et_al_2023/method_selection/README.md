# Method selection (archived)

How the CODEX → H&E registration was chosen, and side analyses. Nothing that builds or validates the
store depends on these scripts; the comparison notebook
`notebooks/Christian_EDA/Christian_Causer_registration_comparison.ipynb` calls them.

- `valis_codex_to_he.py`, `stalign_codex_to_he.py`, `ants_codex_to_he.py`: rejected registration methods
- `pick_landmarks.py`, `landmark_tre.py`: hand-placed landmarks and target registration error
- `paper_method_registration.py`: the paper's method; re-runs cells of the main EDA notebook, so it runs
  whatever those cells hold now
- `rna_protein_concordance.py`: RNA vs protein side analysis

Run them from the repo root, e.g. `python scripts/Causer_et_al_2023/method_selection/landmark_tre.py --work outputs/valis_mar21`.
