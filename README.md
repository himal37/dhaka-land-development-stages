# Stages of land development west of Dhaka

A small test of whether a model can classify the stage of land development in an estate that was not in its training data.

**Status:** draft. The stage labels are a first draft and have not been checked by hand, so the scores below are not final.

## Method

1. Seven drone images were resampled to 15 cm pixels and cut into 40 x 40 m squares. 48 squares were picked at random from each. (24 more come from a small Bosila clip and are not used in the model test.)
2. Each square got one stage: `F` farm, green or water; `S` sand fill or bare; `P` plots or roads laid out; `D` partly built; `B` built-up; `X` cannot tell.
3. Models were tested on squares from estates included in training, and on one whole estate left out of training.

## Result (332 squares, 4 stages, `B` joined to `D`)

| Model | Estates in training | Estate left out of training |
|---|---|---|
| Always the commonest stage | | 35% |
| Colour and texture only | 69% | 66% |
| ResNet34, not retrained | 82% | 80% |
| ResNet34, second half retrained (one run) | 86% | 83% |

![Stage shares and model scores](results/fig_stages.png)

## Limits

- The labels are unchecked. When 72 squares were labelled a second time in the same way, 69 matched, but this is not an independent check.
- Each share rests on 48 squares and can be wrong by up to about 14 points either way.
- The sites are close together. A farther place may be harder.
- The images have one date each, so they compare places, not change over time.

## Files

- `labels/stage_squares.gpkg`: the squares for QGIS. Fill `stage_checked` to check a label.
- `labels/*.json`: squares, page order, labels, and the squares labelled twice.
- `results/`: scores, predictions, figure.
- `code/`: scripts, run in order.

## Run it

The drone images are not included. To run the code, two inputs are needed:

- `data/`: the drone images
- `weights/r34z.pth`: the ResNet34 ImageNet weights. Download `resnet34-43635321.pth` from the timm GitHub releases, then load it and save it again with `torch.save`.

```
pip install -r requirements.txt
mkdir -p work && cd work
python ../code/tiles.py          # cut and pick squares
python ../code/lab.py            # write the labels
python ../code/a1_feat.py        # image features
python ../code/a2_lin.py         # first two models
python ../code/a3_ft.py 0 cache
python ../code/a3_ft.py 0 loo    # estate left out, about 7 minutes on 4 CPUs
python ../code/a3_ft.py 0 rnd    # estates in training
python ../code/a4_sum.py
python ../code/a5_fig.py
python ../code/a6_gpkg.py
```

The drone images were taken by the author.
