"""The fine-tuning benchmark: how well a published model adapts to a project it has never seen, from a given number of labelled buildings.

Every project of a split that is not trained on (`recipe.SPLIT`) is cut once into a pool and an eval part (`split`): the pool grows from a seed tile, the nearest
tiles first, until it holds `recipe.POOL_POLYGONS` labels, and the rest of the project is the eval part. A fine-tune with N polygons takes the shortest start of the
pool's order that holds N labels, trains the decoder on it alone and chooses the step by the loss on the rest of the pool (`train`), predicts the whole project strided and scores the eval tiles, which are the same
for every N. N = 0 is the model as it is published, which the others are compared with (`cli`).
"""
