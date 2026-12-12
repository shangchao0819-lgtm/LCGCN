# Reproducing the December 2026 main comparison

This version provides the training code for Table 4. It uses the same 450 configurations as the [December implementation](https://github.com/shangchao0819-lgtm/LCGCN/tree/05dc71b9e62d76673ae429d2b8e70d5731e81ea6) linked from [Supplementary Data 1, version 2.0.0](https://doi.org/10.5281/zenodo.25108709). The training entry point accepts only the December initialization protocol. To verify an older checkpoint, use the source snapshot saved with that run.

The repository runs LCGCN, NativeLCGCN and FastLCGCN. Their 450 configurations cover five datasets, ten supplied splits per dataset and three initializations. Supplementary Data 1 contains all nine models' numerical records. The training code for the six external baselines and the full supplementary workflows is outside this package.

## Settings

Table 4 uses the final checkpoint after 200 epochs. For every model and split, repeat indices 0, 1 and 2 specify initialization seeds 48, 167 and 255. The command-line option --seed takes the initialization value. In the configuration file, seed is the repeat index and initialization_seed is the actual value. In main.json, the top-level seed of a run is also the actual value.

For split j (1 through 10) and initialization r, encode 20261112:graph:j:r as ASCII, substituting decimal integers without leading zeros. Interpret the first four SHA-256 digest bytes as an unsigned little-endian integer. This is the first-layer projection seed. Add 104729 for the second layer. Replace graph with eval to obtain the evaluation seed. The prefix is part of the computation.

The training entry point enables deterministic PyTorch algorithms, sets CUBLAS_WORKSPACE_CONFIG to :4096:8, disables TF32 and uses two CPU threads. Graph aggregation coalesces the sparse operator and sums weighted features by row with index_add. Summation order matters because later graph construction depends on the hidden features.

## Checks

The 450 configurations match the corresponding configuration objects in main.json. Average the three initializations within each split, then compute the mean and sample standard deviation of the ten split means. This gives the 15 reported cells for the three models. The splits share the same five graphs used in earlier work. They do not constitute independent external validation.

On the manuscript machine, we verified 65 input checksums and 50 splits and ran three fresh 200-epoch CUDA fits on Cora-CA, split 1. The saved logits and predicted labels matched the corresponding experimental records exactly for LCGCN (48), NativeLCGCN (167) and FastLCGCN (255). All three checkpoint reloads passed. These checks cover three of the 450 configurations. Exact numerical identity across machines and library versions is not guaranteed.

The November experiment used a different initialization protocol. Its records, including the selection procedure and earlier reproducibility checks, remain available with the [archived code](https://github.com/shangchao0819-lgtm/LCGCN/blob/c0d52b53ed40ef60cac44049bdb0b7177eb21e75/docs/REPRODUCIBILITY.md) and [version 1.0.0 of the dataset](https://doi.org/10.5281/zenodo.24286272). The December comparison uses all 1,350 runs of its own fixed plan.
