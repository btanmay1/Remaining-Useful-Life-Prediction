# Battery Life Prediction

**Estimates how long a battery has left from its recent temperature, voltage and current.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square)

## How it works

<p align="center"><img src="docs/diagrams/how-it-works.png" alt="How it works: Temperature, voltage, current per cycle, Last 5 cycles, LSTM 64, LSTM 32, Cycles left" width="784"></p>

An LSTM is a neural network that reads values in order, so it can learn how a battery fades over time.

## Status

> 🧪 A learning project. The included dataset has only about 15 rows, enough to run the code but not to judge accuracy.

## Run it

The code expects folders, so create them once:

```bash
mkdir -p data models preprocessing
mv battery_dataset.csv data/ && mv lstm_model.py models/ && mv data_loader.py preprocessing/

pip install -r requirements.txt
python train.py      # prints the error and shows the training curve
```
