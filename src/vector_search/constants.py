"""The shape of the patch vectors, apart from the encoder so that a server that only reads the index does not import the model stack."""

MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"
GRID = 32  # patches per side
PATCH_PX = 8  # tile pixels per patch side
DIM = 384
INPUT = 512
