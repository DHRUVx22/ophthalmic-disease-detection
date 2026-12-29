# Project notes

Everything about the project in one place: what it does, how the data was handled, how the models were trained, what the results mean and where it falls short.

- [Background](#background)
- [Dataset](#dataset)
- [Preprocessing](#preprocessing)
- [Models and training](#models-and-training)
- [Results](#results)
- [Photographs from elsewhere](#photographs-from-elsewhere)
- [Heatmaps](#heatmaps)
- [Using a prediction](#using-a-prediction)
- [Web app and API](#web-app-and-api)
- [Live demo](#live-demo)
- [ONNX export](#onnx-export)
- [Code layout](#code-layout)
- [Tests](#tests)
- [Limitations](#limitations)
- [What I would do next](#what-i-would-do-next)
- [References](#references)

## Background

Cataract, glaucoma and diabetic retinopathy cause a large share of avoidable blindness. All three can be spotted in a fundus photograph, which is quick to take, but someone trained has to read it. The idea of the project is a first pass: sort photographs into likely normal and likely diseased, and send the doubtful ones to a person.

It started as my final year B.Tech (IT) project at Manipal University Jaipur, submitted in July 2025. The code from that time is gone. This version was rebuilt from the report and the dataset folder. The overall plan is the same: CLAHE preprocessing, a pretrained ResNet, Grad-CAM and a Flask app.

The report's results section describes a different task, five-stage grading of diabetic retinopathy on APTOS 2019. The dataset used here has four disease classes, so the numbers below are not comparable with the ones in the report. Everything below was measured with the code in this repository.

## Dataset

[eye_diseases_classification](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification) on Kaggle, 4,217 images. The page says they were collected from IDRiD, "Ocular recognition", HRF and others. It does not say which file came from where, but the file names give most of it away:

| File name | Likely source | Cataract | DR | Glaucoma | Normal |
|---|---|---|---|---|---|
| `123_left.jpg` | ODIR | 296 | 0 | 304 | 1,074 |
| `123_left.jpeg` | EyePACS | 0 | 1,098 | 0 | 0 |
| `_12_345678.jpg` | saved augmentations | 640 | 0 | 600 | 0 |
| `cataract_001.png` | unnamed hospital set | 100 | 0 | 101 | 0 |

The source names in the second column are my reading of the naming patterns and image sizes. Counts are after the clean-up described next.

### Problem 1: copies

Files named `_<index>_<number>.jpg` follow the pattern Keras' `ImageDataGenerator` uses when it saves augmented images. Looking at files with the same index confirms it: they are the same photo, flipped or shifted. There are 1,240 of these files. Some photos also repeat under unrelated names, and many patients have both eyes in the set.

With a random split, copies of a training photo land in the test set. To prevent that, `retina/data.py` puts images in the same group when they

1. have the same class and augmentation index,
2. have the same patient number within a source, or
3. look almost identical: cosine similarity of at least 0.98 between ImageNet ResNet18 features, taking the best of four flips.

The 0.98 comes from the data. All 455 pairs known to be copies score above it. Some pairs of different, very blurry cataract photos do too, but wrongly grouping two images only keeps them on the same side of the split, which does no harm.

That gives 2,306 groups from 4,213 images. The split is 70/15/15 by group and balanced by class:

| | Train | Validation | Test |
|---|---|---|---|
| Cataract | 702 | 150 | 184 |
| Diabetic retinopathy | 768 | 166 | 164 |
| Glaucoma | 703 | 151 | 151 |
| Normal | 752 | 161 | 161 |
| Total | 2,925 | 628 | 660 |

The exact split is in `results/split.csv`.

### Problem 2: contradictory labels

Two ODIR photos are filed under both cataract and glaucoma. The patient may well have both, but a single-label classifier can't use them, so all four files were dropped.

### Problem 3: the source gives away the class

Every diabetic retinopathy image has the EyePACS naming pattern, and no other class does. Every normal image is from ODIR. A model can score well by recognising the camera. A rule that sees only the source and guesses its most common class gets 68.8% on the test set.

Preprocessing removes the easy hints (file size, resolution, border width) but can't remove differences in colour and framing. So results are also reported on ODIR images alone, where normal, cataract and glaucoma share a source.

## Preprocessing

`retina/preprocess.py`, used unchanged for training and in the app:

1. Crop the black border around the retina and pad to a square.
2. Resize to 256 x 256. Files range from 256 to 2,592 pixels wide, so this also evens out sharpness.
3. Light 3 x 3 Gaussian blur against noise.
4. CLAHE on the lightness channel, which brings out vessels and lesions without shifting colours.
5. Resize to 224 x 224 and normalise with ImageNet statistics.

During training, each batch also gets random flips, rotation up to 20 degrees, zoom, small shifts and brightness/contrast changes.

## Models and training

| Model | Parameters | Start |
|---|---|---|
| Small CNN, five conv blocks | 1.0M | random |
| ResNet18 | 11.2M | ImageNet |
| ResNet50 | 23.5M | ImageNet |
| EfficientNet-B0 | 4.0M | ImageNet |

All share the same recipe: Adam, learning rate 1e-4 for the backbone and 1e-3 for the new last layer (1e-3 throughout for the small CNN), cosine decay, batch size 32, up to 30 epochs, class-weighted cross-entropy with 0.05 label smoothing, 0.3 dropout. The epoch with the best validation macro F1 is kept, and training stops after 7 epochs without improvement.

Two classical baselines, an RBF SVM and a random forest, use colour histograms, gradient directions and a few sharpness and vessel statistics.

![Training curves](results/training.png)

## Results

Test set, 660 images. Network predictions are averaged over the four flips of each image.

| Model | Accuracy | 95% interval | Macro F1 | AUC | ODIR only (268) |
|---|---|---|---|---|---|
| ResNet18 | 92.1% | 89.0 to 94.5 | 0.917 | 0.989 | 82.8% |
| ResNet50 | 91.8% | 88.7 to 94.4 | 0.914 | 0.987 | 83.2% |
| EfficientNet-B0 | 91.4% | 88.0 to 94.0 | 0.909 | 0.986 | 82.5% |
| Random forest | 88.2% | | 0.875 | 0.966 | 78.0% |
| Small CNN | 83.0% | 77.2 to 87.8 | 0.823 | 0.963 | 76.1% |
| SVM | 82.7% | | 0.817 | 0.946 | 71.6% |

The intervals come from resampling whole groups, because images within a group are not independent. ResNet18 had the best validation F1 (0.937, against 0.931 for ResNet50), so it is the default. On the test set the three pretrained networks can't be told apart. A random forest gets within four points of them, another sign that much of this dataset is easy for the wrong reasons.

### ResNet18 by class

| Class | Precision | Sensitivity | Specificity | F1 | AUC |
|---|---|---|---|---|---|
| Cataract | 93.8% | 99.5% | 97.5% | 0.966 | 0.997 |
| Diabetic retinopathy | 98.2% | 100% | 99.4% | 0.991 | 1.000 |
| Glaucoma | 86.8% | 86.8% | 96.1% | 0.868 | 0.983 |
| Normal | 88.4% | 80.7% | 96.6% | 0.844 | 0.976 |

Most mistakes are between glaucoma and normal: 16 glaucoma eyes called normal and 20 normal eyes called glaucoma. That is the hard pair, since early glaucoma shows only as a change in the shape of the optic disc. The perfect score on diabetic retinopathy should not be taken at face value, for the reason given under problem 3.

![ROC curves](results/roc.png)

### By source

| Source | Test images | ResNet18 accuracy |
|---|---|---|
| EyePACS | 164 | 100% |
| Saved augmentations | 204 | 98.0% |
| Hospital set | 24 | 91.7% |
| ODIR | 268 | 82.8% |

### What a random split would have shown

Training the same ResNet50 on an ordinary random split gives 93.7%, against 91.8% with the grouped split. In that random split, 64% of the test images are related to a training image. Accuracy on those is 94.6%, and 92.1% on the rest. The gap is about two points and within the noise of a test set this size, so treat it as an indication. The source problem matters more.

To reproduce it: `python -m retina.train --arch resnet50 --leaky-split`.

## Photographs from elsewhere

Five fundus photographs from Wikimedia Commons, none of them in the dataset ([credits](app/static/samples/CREDITS.md)). Probabilities are from ResNet18 in Python; the browser version can differ by a few points.

| Photograph | Real diagnosis | Prediction | Confidence |
|---|---|---|---|
| healthy-left | Healthy | Diabetic retinopathy | over 99% |
| healthy-right | Healthy | Diabetic retinopathy | over 99% |
| background-retinopathy | Diabetic retinopathy | Glaucoma, flagged for review | 50% |
| diabetic-retinopathy | Diabetic retinopathy | Glaucoma, flagged for review | 54% |
| proliferative-retinopathy | Diabetic retinopathy | Diabetic retinopathy | 88% |

One out of five. Five photographs are far too few for an accuracy figure, but two healthy eyes called diseased with near certainty is not bad luck. The likely reason is problem 3 above: in training, every diabetic retinopathy image came from one source and no healthy image did, so the model learned what those photographs look like as well as what the disease looks like. The confidence score gives no warning, because it was calibrated on images from the same dataset.

I tried to train this out by randomising colour balance, saturation, gamma, sharpness and framing (`python -m retina.train --vary-camera`). ResNet18 trained that way still got one of the five right, still called both healthy eyes diabetic retinopathy (96% and 91%), and dropped from 92.1% to 88.8% on the test set. So the app uses the original model. Augmentation can't supply what is missing from the data: healthy and diabetic eyes taken with the same cameras.

## Heatmaps

Grad-CAM on the last convolutional stage. These are averages over 60 correctly classified test images per class:

![Average heatmap per class](results/mean_heatmaps.png)

Individual glaucoma heatmaps usually sit on the optic disc, which is where glaucoma shows. In the average they spread out, because the disc is on the left or the right depending on the eye. For diabetic retinopathy, part of the attention goes to the top right corner of the image, where there is no reason for lesions to gather. That fits the suspicion that the model partly recognises how those photos are framed.

A Grad-CAM map is only 7 x 7 before it is scaled up. It shows a region, not a lesion.

`python -m retina.evaluate` also writes `results/gradcam.png` with individual examples. It is left out of the repository because it contains photographs from the dataset.

## Using a prediction

Each prediction goes through a few extra steps:

- **Image checks.** Too small, almost black, or not coloured like a fundus photo: the result is marked unreliable. Dark, overexposed or blurry: a note is added. Blur never blocks an image, because cataract causes it. These are simple rules and will not catch every unsuitable picture.
- **Calibration.** One temperature, fitted on validation data, rescales the confidence. The outputs were already close to calibrated: the expected calibration error on the test set went from 2.1% to 1.8%.
- **Needs review.** A result is flagged when its confidence is below the level that 90% of validation images reached (82%), when it says normal but the total probability of disease is 43% or more, or when the image failed a check. In the test set, the 89% of images above the confidence level were classified with 96.3% accuracy.

As a plain diseased-or-normal screen at the 43% cut-off, chosen for 98% sensitivity on validation data, ResNet18 reaches 97.8% sensitivity and 78.3% specificity on the test set. About one healthy eye in five would be sent for a check it does not need.

## Web app and API

`python -m app.server` starts the app on port 8000. You can add several photographs at once, fade between photo and heatmap, print a result, and download the session as CSV. Images are processed in memory and never written to disk.

| Endpoint | Purpose |
|---|---|
| `GET /` | the app |
| `GET /api/health` | status, model name, classes |
| `POST /api/predict` | form field `image`, JPG or PNG up to 20 MB. Add `?heatmap=0` to leave out the images. |

Example response, with `heatmap=0`:

```json
{
  "prediction": "glaucoma",
  "label": "Glaucoma",
  "confidence": 0.91,
  "probabilities": {"cataract": 0.02, "diabetic_retinopathy": 0.01, "glaucoma": 0.91, "normal": 0.06},
  "disease_probability": 0.94,
  "refer": true,
  "needs_review": false,
  "usable": true,
  "quality_notes": [],
  "model": "resnet18"
}
```

Errors return a matching status code and `{"error": "..."}`.

There is no login and no rate limit. Put it behind something that has both before exposing it to the internet.

## Live demo

https://dhruvx22.github.io/ophthalmic-disease-detection/

The same page as the Flask app, hosted on GitHub Pages with no server behind it. The browser downloads the model (11 MB) and a runtime (15 MB before compression) and does the rest itself, so photographs stay on the device.

- `retina/export_web.py` builds the model. Resizing to 224, normalisation, averaging over flips, calibration and the heatmap are all inside the ONNX graph. For a network that ends in global average pooling and one linear layer, Grad-CAM equals a weighted sum of the last feature maps, so no gradients are needed.
- `web/pipeline.js` repeats the preprocessing and image checks in JavaScript, following OpenCV's arithmetic.
- `web/build.py` puts the site together. The page, styles and script come from `app/`. Only `backend.js` differs.
- `.github/workflows/pages.yml` publishes it on every push to `main`.

I ran all 660 test images through the page in Chrome and compared it with Python:

| | Browser | Python |
|---|---|---|
| Accuracy | 92.3% | 92.1% |
| Same prediction | 98.5% of images | |
| Average difference in probability | 0.9 points | |
| Time per photo (M3 Max) | about 0.4 s | |

The differences come from JPEG decoding, rounding and the 8-bit model. They only change the answer on borderline images.

To run it locally:

```bash
python -m retina.weights web.onnx
python -m web.build
python -m http.server -d _site
```

## ONNX export

`python -m retina.export --arch resnet18` writes a normal and an 8-bit version for devices without PyTorch.

| Version | Size | Accuracy, no flip averaging | CPU time per image (M3 Max) |
|---|---|---|---|
| float32 | 44.8 MB | 91.8% | 10.1 ms |
| int8 | 11.3 MB | 91.8% | 2.3 ms |

Both files are attached to the [release](https://github.com/DHRUVx22/ophthalmic-disease-detection/releases). They expect input prepared as described under preprocessing.

## Code layout

```
retina/
  config.py       paths, classes, constants
  preprocess.py   raw photo to 256 x 256 image
  data.py         grouping, splitting, cache
  models.py       networks, checkpoints
  train.py        augmentation and training loop
  baseline.py     SVM and random forest
  metrics.py      scores, calibration, intervals, thresholds
  evaluate.py     test set results and figures
  gradcam.py      heatmaps
  quality.py      image checks
  predict.py      predictor and command line tool
  export.py       ONNX and int8
  weights.py      downloads trained weights
  export_web.py   model for the live demo
app/              Flask server, page, styles, script, sample photographs
web/              the browser version: pipeline, backend, build script
tests/            pytest suite
results/          split, metrics and figures
```

`RETINA_DATA` and `RETINA_MODELS` change where the dataset and the weights are looked for.

## Tests

`python -m pytest` runs 35 tests on drawn images and the sample photographs, so neither the dataset nor the weights are needed. One checks that no group crosses the committed split. Ten check that the JavaScript preprocessing matches the Python version (these need Node). GitHub Actions runs them on every push, then builds the Docker image and makes a prediction with it.

## Limitations

- It does not work reliably on photographs from other cameras. See [Photographs from elsewhere](#photographs-from-elsewhere).
- The diabetic retinopathy result may largely reflect the source of the images.
- One label per image. Real patients can have more than one condition.
- Only three diseases. A normal result does not mean a healthy eye, and age-related macular degeneration, for example, is not covered.
- No grading of severity.
- One training run per model, so differences of a point or two mean nothing.
- The dataset has no information on age, sex or ethnicity, so fairness could not be checked.
- Labels are taken from the dataset as they are. Nobody with clinical training reviewed them for this project.

## What I would do next

1. Add healthy EyePACS images, and diabetic retinopathy images from other sources, to break the link between camera and class. This matters more than anything else here.
2. Test on a full set from elsewhere, such as Messidor-2 for diabetic retinopathy or REFUGE for glaucoma.
3. Move to multi-label training on the full ODIR-5K set.
4. For glaucoma, crop around the optic disc and use a higher resolution there.
5. Grade the severity of diabetic retinopathy with APTOS 2019.

## References

1. He et al. Deep residual learning for image recognition. CVPR 2016.
2. Tan and Le. EfficientNet: rethinking model scaling for convolutional neural networks. ICML 2019.
3. Selvaraju et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. ICCV 2017.
4. Guo et al. On calibration of modern neural networks. ICML 2017.
5. Gulshan et al. Development and validation of a deep learning algorithm for detection of diabetic retinopathy in retinal fundus photographs. JAMA 2016.
6. Doddi. eye_diseases_classification. Kaggle, 2022.
