# Use your own network

On the Models page choose **Import network** and pick a Python file or a folder. `examples/custom_network/small_unet.py` is a working example.

Your network needs

1. a class based on `torch.nn.Module`,
2. constructor arguments for input and output channels. Names such as `in_channels`, `in_ch`, `num_classes`, `out_ch` are recognised. Everything else needs a default value,
3. raw scores as output, in the size of the input. No sigmoid and no softmax, because nnU-Net's loss applies it. With several outputs, the first one is used.

nnDeck runs the network once in 2D and once in 3D and tells you where it works, how many parameters it has, and whether the output already looks activated. Training then works exactly as with nnU-Net: same images, same split, same loss, same scoring. The batch size is reduced automatically when the network does not fit on the graphics card.

Two things differ from nnU-Net's own network, and matter when you compare results: deep supervision is off, and the initial learning rate can be set per network (0.01 by default, as in nnU-Net).

nnDeck writes a normal nnU-Net trainer for the network into `workspace/ext_trainers`. An exported model contains it, so it also works with plain nnU-Net through the `nnUNet_extTrainer` variable.
