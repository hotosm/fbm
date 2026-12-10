from torch import nn

def create_model(
    model_name: str,
    pretrained: bool = False,
    *,
    features_only: bool = False,
    feature_location: str = "",
    out_indices: tuple[int, ...] | None = None,
) -> nn.Module: ...
