# Pre-registered plan: street-level entrance photos (written before any street image was downloaded)

Date: 2026-12-13, 18:30 New York time. Committed to the repository before data collection.

## Hypothesis

Street-level photos of a building's entrance (canopy, doorman, lobby, facade, condition) carry price information
that the public records do not contain, so adding them improves condo sale-price estimates for buildings the model
has never seen. The aerial-photo experiment found no gain because roof and neighborhood views mostly duplicate the address.

## Images

* Source: Mapillary API v4 (public, openly licensed street-level images), read-only client token.
* Entrance location: the building's street address geocoded with NYC GeoSearch (address point on the street frontage).
* Candidates: non-panoramic images within 45 m of the address point.
* Selection rule (fixed): keep images whose camera faces the address point (|compass angle − bearing to address| ≤ 35°)
  and that were taken 6–40 m away. Score = angle difference / 35 + |distance − 15 m| / 25 − 0.3 × (captured 2019 or later).
  Keep the best 2 images per building. Buildings with no qualifying image get missing values plus a missing flag.
* Each image: centre crop to a square, resize to 224 px, CLIP ViT-B/32 (LAION-2B) embedding averaged with its
  horizontal mirror image.

## Features (fixed before looking at results)

1. 50 zero-shot CLIP scores, one per description in `propertylens/entrance_prompts.py`
   (cosine similarity between the image embedding and "a street-level photo of …").
2. A luxury-entrance score: cosine similarity to the mean entrance embedding of the top 10% of *training* buildings
   by median price per square foot, minus similarity to the bottom 10%. Recomputed inside every training fold,
   so test buildings never contribute. Famous buildings (520 Park Avenue, 15 Central Park West, 220 Central Park South,
   111 West 57th Street) enter the reference set only when they are in the training data of that fold.
3. A coverage flag (building has a qualifying street image).

## Models

* Baseline: the same GBT on layout + location as the aerial experiment (same hyperparameters).
* Primary model: GBT + entrance residual head. A ridge regression on the 52 entrance features predicts the GBT's
  out-of-fold log-price residual per building (weighted by sales), ridge alpha chosen on validation.
* Secondary: GBT with the 52 entrance features as extra tree inputs (hyperparameters re-selected on validation).

## Evaluation (fixed)

* Primary result: change in MAE of the primary model vs the baseline in 5-fold cross-validation by tax block over all
  17,014 sales (same folds, seed 2027), with a 95% interval from 2,000 bootstrap resamples of tax blocks.
* Also reported: the original test blocks, the later-sale holdout (sales from 2025-07-01), the subset of sales whose
  building has a street image, and results by price band.
* Detector accuracy: about 150 entrance images hand-labelled (canopy, doorman visible, scaffolding/sidewalk shed)
  before looking at their scores; report the ROC AUC of the matching CLIP description.
* Whatever the outcome, it is reported. No further features are added after seeing these results.

## Amendment 1 (2026-12-13, before any scores or results were computed)

A quality check of a random sample of downloaded images (images only, no scores, prices or model outputs) showed
that many qualifying photos are forward-facing street captures in which the building lies off-centre, so a centre
crop shows mostly road. The crop is therefore taken toward the address: the horizontal position of the address in
the frame is estimated from the signed angle between the camera heading and the bearing to the address, assuming a
70-degree horizontal field of view, and a square crop of full image height is centred there (clipped to the frame).
Everything else in this plan is unchanged.
