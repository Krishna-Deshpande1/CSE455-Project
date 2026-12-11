# FamNet weights

`FamNet_Save1.pth` is the released FamNet checkpoint (density regressor only) from
Ranjan et al., *Learning To Count Everything*, CVPR 2021. The ResNet50-FPN backbone
is initialized from TorchVision's ImageNet weights, so only the regressor is stored
here (10 tensors, 761,053 parameters).

`evaluate_embedded.py` restores it into `CountRegressor(6, pool="mean")`; both that
script and `embed_rendered_exemplars.py` default `--checkpoint` to this file.
