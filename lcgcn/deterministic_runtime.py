"""Numerical settings and fixed-order graph aggregation for the paper runs."""
import os


def configure():
    """Configure the backend before creating any CUDA context."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def sparse_mm(operator,features):
    """Fixed COO ordering + native deterministic reduction, for fixed sparse values.

    cuSPARSE COO/CSR SpMM exhibited run-to-run variation on the local runtime
    despite the deterministic flag. Native index_add obeys the strict flag.
    The exact real-arithmetic operator is unchanged; FP reduction order changes.
    """
    op=operator.coalesce()
    rows,cols=op.indices()
    values=op.values()
    return features.new_zeros((op.shape[0],features.shape[1])).index_add(
        0,rows,features[cols]*values[:,None])
