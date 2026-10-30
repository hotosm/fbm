"""The models `generate-predictions` knows. Importing this registers them; each module imports its heavy libraries (torch and friends) only when its model loads."""

from predictions.models import by_dataset, unet

__all__ = ["by_dataset", "unet"]
