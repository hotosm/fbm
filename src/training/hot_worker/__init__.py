"""The training run that train.py starts on a GPU machine (or here, with --local).

It trains the decoder of the building segmenter on top of a frozen DINOv3 ViT-S, on any dataset in the `pipeline.layout`
format. The modules, from the data to the loop:

    config      the settings of a run (the command line of train_worker.py)
    runlog      log lines, and the measurements of a run (out/perf.jsonl)
    hardware    what the machine is doing: GPU, load, memory
    windows     the shifted, zoomed and turned views of the map that the training samples are
    preprocess  what makes a sample in a loader process: the image, the 4 target maps (interior, border, vector x, vector y)
                from the labels, and the mask of what counts in the loss
    data        the tiles of a split, with their images and targets made in loader processes
    augment     crop, flips, rotations and colour changes on the GPU
    model       the frozen encoder, the decoder, and the compiled forward pass
    loss        BCE + dice for interior and border, squared error for the vector
    metrics     pixel metrics and the panoptic quality of the predicted buildings
    validate    the validation pass, and the sweep over the watershed settings
    schedule    the learning rate at each optimizer step
    tune        the sweep on a weighted sample of the training tiles, checked on another
    checkpoint  the files a run writes, resuming, and the push to the hub
    trainer     the epochs
    cli         everything above, in order

The pod has no other code of this repository: apart from the standard library and the packages of train_worker.py, this
package imports only `postprocess_vector`, which train.py copies next to it.
"""
