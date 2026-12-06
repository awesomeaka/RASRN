# Preprocessing

`generate_redundant_fp_noise.py` creates the redundant false-positive label files used by RASRN. It reads `train.mat` from `data/clip_features/<dataset>/` and writes noisy labels to `data/noise_fp_redundant/`.

Run from the project root:

```bash
python preprocess/generate_redundant_fp_noise.py \
  --datasets flickr ms-coco nuswide21 \
  --rates 1 1.5 2 2.5 \
  --seed 123
```

The packaged training code expects CLIP features in the following format:

```text
data/clip_features/{mirflickr,coco,nuswide}/{train,query,retrieval}.mat
```

Each `.mat` file should contain:

- `image`: `N x 512` CLIP image feature matrix.
- `text`: `N x 512` CLIP text feature matrix.
- `label`: `N x C` binary multi-label annotation matrix.

The defaults are relative to this package, independently of the current
working directory. `--feature_root` and `--output_dir` can select other data
locations without changing the source code. Existing files are skipped unless
`--overwrite` is specified.
