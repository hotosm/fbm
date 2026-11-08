"""The models `generate-predictions` knows. Importing this registers them; each module imports its heavy libraries (torch and friends) only when its model loads."""

from predictions.models import asymmetric, by_dataset, hotv5, unet

__all__ = ["asymmetric", "by_dataset", "hotv5", "unet"]
