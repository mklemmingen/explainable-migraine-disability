# explainable-migraine-disability

A machine learning benchmark on one migraine survey. It predicts the Pain Disability Index total, a disability score from 0
to 70, of 543 migraine patients out of fold, each patient by a model fitted without them. Five model families compete, the
elastic net, a random forest, CatBoost, TabM and TabPFN, beside a baseline that predicts the training mean. The benchmark
answers three research questions.

1. How well do model families predict migraine disability for patients they were not fitted to and how do they compare at this sample size?
2. Does adding catastrophizing and fear of attacks and depressiveness, the predictors of the Fear-Avoidance Model, to demographics and migraine characteristics improve the prediction for new patients in each model family, and by how much?
3. Which predictors does each model family rely on most and how far do these rankings agree across families?

Author: Martin Lauterbach (School of Informatics at Reutlingen University).

## Licence

Code under MIT (`LICENSE`). Documentation and diagrams under CC BY 4.0 (`LICENSE-docs`).
