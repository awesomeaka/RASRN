# Packaged data

`clip_features/` contains the fixed 512-dimensional CLIP image and text
features used by RASRN. Each dataset directory provides `train.mat`,
`query.mat`, and `retrieval.mat` splits with their multi-label annotations.

`noise_fp_redundant/` contains the false-positive candidate-label matrices for
redundancy ratios 1, 1.5, 2, and 2.5. These files can be reproduced with
`preprocess/generate_redundant_fp_noise.py` using seed 123.
