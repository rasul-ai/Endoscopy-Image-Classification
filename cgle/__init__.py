from .model import LAG, CGLE, CrossAttention
from .ablations import GlobalOnly, LocalOnly, LAGNoCA
from .fusion_variants import CGLETokens, CGLEResidual

MODELS = {
    "cgle": LAG,
    "global_only": GlobalOnly,
    "local_only": LocalOnly,
    "fusion_no_ca": LAGNoCA,
    "cgle_tokens": CGLETokens,
    "cgle_residual": CGLEResidual,
}
