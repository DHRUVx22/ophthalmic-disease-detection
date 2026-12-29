# Ophthalmic disease detection

**Try it: https://dhruvx22.github.io/ophthalmic-disease-detection/** (the model runs in your browser, and photographs never leave your device)

Classifies a retinal fundus photograph as cataract, diabetic retinopathy, glaucoma or normal, and shows which part of the image led to the answer. There is a live demo, a Flask app with a JSON API and a command line tool.

This was my final year B.Tech project at Manipal University Jaipur (2025). The original code was lost, so this repository is a rebuild from the project report and the dataset, with a stricter evaluation.

![A correct result for diabetic retinopathy, with the heatmap half faded in](docs/app.png)

## Results

660 test images, none sharing a patient or a source photo with the training set.

| Model | Accuracy | Macro F1 | AUC | ODIR images only |
|---|---|---|---|---|
| **ResNet18** (used by the app) | **92.1%** | **0.917** | **0.989** | **82.8%** |
| ResNet50 | 91.8% | 0.914 | 0.987 | 83.2% |
| EfficientNet-B0 | 91.4% | 0.909 | 0.986 | 82.5% |
| Random forest on hand-made features | 88.2% | 0.875 | 0.966 | 78.0% |
| Small CNN trained from scratch | 83.0% | 0.823 | 0.963 | 76.1% |
| SVM on hand-made features | 82.7% | 0.817 | 0.946 | 71.6% |

ResNet18 was picked on validation F1. Its 95% interval for accuracy is 89.0 to 94.5, so the three pretrained networks are effectively tied.

**Read the last column before quoting the first.** Each class in this dataset comes from a different mix of sources, and all the diabetic retinopathy images come from one source that no other class uses. Guessing from the source alone, without looking at the image, already gets 68.8%. The ODIR images are the only ones where healthy and diseased eyes come from the same place, and accuracy there is about 83%. That is the fairer number for cataract and glaucoma. This dataset cannot give a fair number for diabetic retinopathy.

**It does not carry over to other cameras.** On five freely licensed photographs from elsewhere, the model gets one right, and it calls two healthy eyes diabetic retinopathy with over 99% confidence. Those five are the samples in the demo, so you can see it happen. [PROJECT.md](PROJECT.md#photographs-from-elsewhere) explains why.

![Confusion matrix](results/confusion_matrix.png)

## Run it

Needs Python 3.10 or newer.

```bash
git clone https://github.com/DHRUVx22/ophthalmic-disease-detection.git
cd ophthalmic-disease-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m retina.weights      # 45 MB, trained ResNet18
python -m app.server          # http://127.0.0.1:8000
```

Or with Docker:

```bash
docker build -t retina .
docker run -p 8000:8000 retina
```

From the command line, saving heatmaps to `out/`:

```bash
python -m retina.predict eye1.jpg eye2.jpg --heatmap out/
```

Over HTTP:

```bash
curl -F image=@eye1.jpg "http://127.0.0.1:8000/api/predict?heatmap=0"
```

## Train it yourself

1. Download [eye_diseases_classification](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification) from Kaggle and put the four class folders in `data/dataset/`, or point `RETINA_DATA` at them.
2. Run:

```bash
python -m retina.data                     # image cache; the split is already in results/split.csv
python -m retina.train --arch resnet18    # about 5 minutes on an M3 Max
python -m retina.baseline
python -m retina.evaluate                 # metrics and figures in results/
```

`pip install -r requirements-dev.txt` adds what the tests (`python -m pytest`) and the ONNX export (`python -m retina.export`) need.

## More

[PROJECT.md](PROJECT.md) covers the data problems, the method, every result, the API and the limitations.

This is a student project and not a medical device. Don't use it to make decisions about anyone's eyes.

Code is under the MIT licence. The dataset photographs belong to their original authors and are not included here. The five sample photographs are credited in [CREDITS.md](app/static/samples/CREDITS.md).
