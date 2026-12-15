# 104th place: retrieval, candidate generation and a fine-tuned forward model

Thanks to Enveda and Kaggle for a hard problem, and to everyone who shared ideas on the forum.

Team Ali & Elias finished 104th of 7,424 teams, with 0.400 on the private leaderboard and 0.475 on the public one. The code,
and a driver that rebuilds every model from public inputs, are in this repository.

We trained every model in our final submissions on `train.parquet`, apart from two approved public releases: the GLACIER
MassSpecGym checkpoint from ms-pred, which we fine-tuned, and the DreaMS embedding model, which we ran as released. The
final kernels mount no third-party dataset except Kaggle's RDKit wheel, and they use no public-notebook code and no NIST
data. Candidate structures come from PubChem and COCONUT.

## Pipeline

```mermaid
flowchart TD
    Q["Test molecule: all of its spectra pooled into one query"] --> R["Retrieve candidates within ±10 ppm of its neutral mass"]
    DB[("Structure database: 90.4 M structures from PubChem, COCONUT and the training set")] --> R
    R --> F["Stage-1 features: our spectrum encoder, library matching, spectral analogs, DreaMS, popularity"]
    F --> S1["Stage-1 LambdaRank keeps the best 300"]
    S1 --> A["Stage A: LambdaRank with in-silico fragmentation features"]
    A --> G["Generate novel candidates: isomers, analog edits, edits of database parents"]
    A --> B["Stage B: LambdaRank with GLACIER forward-model features, mean of four models"]
    G --> B
    B --> P["Post-processing: per-source priors, library-familiarity prior"]
    P --> O["25 SMILES per molecule"]
```

We pool all spectra of a test molecule into one query, then rank candidates in these steps.

1. Retrieval uses a mass-sorted database of 90.4 M neutral structures between 140 and 1,300 Da. It combines PubChem
   Compound Extras (our snapshot of 2026-10-22, one row per InChIKey first block, with deposition, PMID, patent and
   synonym counts), COCONUT (October 2026) with its annotations, and every training structure. We take the structures
   within ±10 ppm of the query's median neutral mass, computed from each spectrum's adduct.
2. Every candidate in that window gets stage-1 features:
   - scores from our spectrum encoder, a transformer (d 512, 8 layers) trained on `train.parquet` against fingerprint
     targets, with a contrastive loss and 48 hard negatives per spectrum, masked by InChIKey;
   - entropy similarity against the training library;
   - analog propagation (Tanimoto similarity times spectral similarity) from binned analogs, from "hybrid" analogs, whose
     0.01 Da entropy similarity lets peaks match after a shift by the precursor difference, and from DreaMS embeddings;
   - popularity (PubChem depositions, PMIDs, patents), COCONUT annotations and NP-likeness.

   A cross-fitted LightGBM LambdaRank model keeps the best 300.
3. Stage A is a LightGBM LambdaRank model that adds in-silico fragmentation and within-query features. We average its
   five fold models.
4. Our leaderboard probes put the hidden test at roughly 17% molecules with library spectra (class 1), 32% in a database
   but without spectra (class 2) and 50% in no database at all (class 3). Retrieval cannot find class 3, so we generate
   candidates: isomers of the top stage-A candidates, one- or two-step substituent edits of the closest spectral analogs,
   and edits of database parents. For the last kind we take each signed edit in a vocabulary, search the database at the
   query mass minus the edit's mass, and apply the edit to the best parents found. In our analysis a novel natural
   product had a one-edit relative in the structure database in 52% of cases, and in the spectral library in 4%. A learned
   LambdaRank model ranks the parents and GLACIER features re-rank them; our last kernel also adds a stratum of COCONUT
   parents on top of the best 300.
5. Stage B is a LambdaRank model over the top 40 database candidates plus the generated ones. Its main new features come
   from GLACIER: we fine-tuned the MassSpecGym checkpoint on `train.parquet` for all ten test adducts in three rounds, and
   compare its predicted spectrum with the observed one. The final score is the mean of the within-list z-scores of four
   stage-B models that differ in tree size, learning rate and LambdaRank sigmoid.
6. Post-processing works in within-list standard deviations. Each source of generated candidates has its own penalty,
   COCONUT candidates get a small boost, PubChem-only candidates a small demotion, and a library-familiarity prior adjusts
   the top 20 database rows. We output 25 SMILES, deduplicated by the metric's identity (stereo removed, canonical
   tautomer, InChIKey first block).

## Validation

A plain split of `train.parquet` looks little like the hidden test. Real class-2 molecules are obscure, with a median of 8
PubChem depositions against 51 for CV truths. Real class-3 molecules are novel: 3.6% have a one-edit relative in the
library, against 48.6% of CV truths. The hidden test is also all timsTOF natural products.

We therefore built structure-level splits and simulated queries under several conditions: the truth's own spectra
removed; all of the truth's spectra removed (class 2); the truth also removed from the database (class 3); and variants
that remove similar structures as well. We weight the conditions to the class mix our probes measured and restrict class 2
to obscure truths. On early versions this test-mimic score predicted the public score within 0.001 to 0.005. Every
decision used paired comparisons with a structure bootstrap, a 20% lockbox, and a bar we wrote down before the run.

## Running on Kaggle (T4, 9 h)

A commit on the visible test took about 2.5 h. The hidden test is about 1.25 times larger, and a rerun that fails or times
out scores zero. The kernel guards against that:
- the structure database is memory-mapped, and a prefetch loads the windows each molecule needs;
- generation and GLACIER have elapsed-time deadlines and restart a stalled worker pool, so a slow molecule keeps its
  database candidates instead of sinking the run;
- the kernel checks the submission file before it finishes and has a last-resort writer;
- the Docker image is pinned. In early November Kaggle's default image moved to a torch build where our torch_scatter
  wheel does not load. A test commit on the new image lost GLACIER and fell back to stage A; our submission guard stopped
  it, and every kernel after that pins the image.

## Reproducibility

The hosts asked for code and permitted data that reproduce every intermediate artifact. Our driver runs 97 steps from the
raw inputs (competition data, PubChem, COCONUT and the two public checkpoints) to the Kaggle datasets, in about 60 h on
16 CPUs, 60 GB of RAM and one GPU. md5 manifests cover our final kernels and every dataset they mount, and we checked the
Kaggle copies against them. NCBI replaces PubChem's Extras files in place, so a download today gives a different table;
we kept our 2026-10-22 snapshot.

To test the recipe, we rebuilt the whole chain in a fresh root with new seeds for every model: the encoder, the GLACIER
fine-tunes and all rankers. On our CV board the rebuild matched production within noise, at −0.0007 with a 95% CI of
−0.0039 to +0.0027. One leaderboard submission of each moved much further, and in opposite directions:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/rebuild-dark.svg">
  <img alt="Rebuild minus production on four measures. CV board view F: -0.0007, 95% CI -0.0039 to +0.0027. CV board view O: +0.0003, 95% CI -0.0027 to +0.0036. Public leaderboard: -0.014. Private leaderboard: +0.030." src="img/rebuild-light.svg">
</picture>

## Scores of our real attempts

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/scores-dark.svg">
  <img alt="Dot plot of public and private leaderboard scores for ten kernels. Public scores sit between 0.455 and 0.475. Private scores sit between 0.387 and 0.405, except the rebuild of v13tabrfg with new seeds, which scored 0.428 private and 0.455 public. The two finals, v13tap and v13tabrfg, scored 0.400 and 0.398 private." src="img/scores-light.svg">
</picture>

| Kernel | Change from its parent | Public | Private |
|---|---|---:|---:|
| v13t | hardened runtime code; multi-component guesses output as their largest fragment | .461 | .387 |
| v13tan | analog-edit penalty 3.0 to 1.25 | .470 | .390 |
| v13tap | GLACIER re-rank of database parents (final) | .475 | .400 |
| v13tab | stage-B blend of four models | .474 | .405 |
| v13tabr | longer deadlines, pinned image | .474 | .405 |
| v13tabra | analog-edit penalty 1.25 to .75 | .473 | .402 |
| v13tabrf | library-familiarity prior | .473 | .404 |
| v13tabrfs | database prefetch (same output) | .473 | .404 |
| v13tabrfg | COCONUT parent stratum (final) | .469 | .398 |
| rebuild of v13tabrfg | same code, every model retrained with new seeds | .455 | .428 |

## Lessons

1. The public leaderboard was a poor guide. The public top score was 0.595 and the private top 0.509, and our best public
   kernel fell from 0.475 to 0.400. We chose by CV, but CV-backed steps of +0.001 to +0.005 disappear in noise of this
   size.
2. On a test this small, the seed matters as much as the recipe. The rebuild has the same code and data as v13tabrfg, and
   our CV board scored them equal. On the public board it was 0.014 lower; on the private board it was 0.030 higher,
   enough for 32nd place instead of 104th. With about 400 hidden molecules, averaging over seeds is the safer choice.
3. Half the test is novel molecules that retrieval cannot reach. Candidate generation, scored with a fine-tuned forward
   model, was our only route to them.
4. Runtime safeguards are part of the score. Deadlines, watchdogs and a pinned image cost little, and a failed rerun
   scores zero.
