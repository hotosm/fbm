"""`postprocess_vector` as the training's package imports it: a pod has the file next to the worker, a checkout has it as `inference.postprocess_vector`. This makes the name the worker uses the same module."""

import sys

from inference import postprocess_vector

sys.modules[__name__] = postprocess_vector
