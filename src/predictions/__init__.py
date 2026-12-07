"""Predictions of a model on every tile of a dataset version, in the formats of LundAISociety/hot-building-predictions.

A prediction set is two files per model, `predictions/<id>/channels.parquet` (the model's maps, 256 px, 16 levels) and `predictions/<id>/polygons.parquet`
(the buildings it finds, as polygons), plus an entry in `manifest.json`. The pieces:

    format      the two file formats: quantising, bit packing, schemas, resumable part files
    geo         label map -> polygons in lon/lat
    tiles       the tiles of a dataset version in the order of the files, decoded ahead of the model
    strided     the stream of tiles that comes with its predictions: windows 224 px apart (170 before v1.1-d+), blended into the tiles with their neighbours around them
    watersheds  how the maps of a decoder are stored as channels and turned into buildings, one class per kind of decoder
    model       `PredictionModel`, the class an architecture or model type implements, and its registry
    models/     the models we have: by-dataset (our DINOv3 decoders) and unet
    run         one pass over the tiles: batches to the model, polygons in worker processes, parts, final files
    verify      reads the finished files back and checks them against the dataset
    repolygon   the polygons made again from a channels file, without the model
    manifest    adds the entries to a hub-format `manifest.json`
    score       the counts of a set on the tiles of a benchmark, per tile: models/<id>/tile_scores/<benchmark>.parquet of the metrics repo
    cli         `generate-predictions` (scores the set at the end) and `score-predictions` (scores finished sets, e.g. on a new benchmark)

    uv run --with torch --with transformers generate-predictions --weights hub:LundAISociety/hot-models/v2/decoder.pt --id v2 --benchmark <clone of hot-metrics>/benchmarks/v2
"""
