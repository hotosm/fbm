"""Predictions of a model on every tile of a dataset version, in the formats of LundAISociety/hot-building-predictions.

A prediction set is two files per model, `predictions/<id>/channels.parquet` (the model's maps, 256 px, 32 levels) and `predictions/<id>/polygons.parquet`
(the buildings it finds, as polygons), plus an entry in `manifest.json`. The pieces:

    format      the two file formats: quantising, bit packing, schemas, resumable part files
    geo         label map -> polygons in lon/lat
    tiles       the tiles of a dataset version in the order of the files, decoded ahead of the model
    model       `PredictionModel`, the class an architecture or model type implements, and its registry
    models/     the models we have: by-dataset (our DINOv3 decoders; watersheds.py has the kinds), asymmetric, unet, hotv5
    run         one pass over the tiles: batches to the model, polygons in worker processes, parts, final files
    verify      reads the finished files back and checks them against the dataset
    manifest    adds the entries to a hub-format `manifest.json`
    score       per-tile scores of a set against the labels of a dataset version: metrics/<id>/<version>.parquet, one file per pair
    cli         `make-predictions` (scores the set at the end) and `score-predictions` (scores finished sets, e.g. against a new dataset version)

    uv run --with torch --with transformers make-predictions by-dataset --weights hub:LundAISociety/dinov3-building-segmenter-by-dataset/v2/dinov3_decoder.pt --id dataset-v2 --label "Dataset v2"
"""
