# FederaMed MVP: federated vs centralized pneumonia classification on RSNA chest X-rays

This repository compares federated training (FedAvg) with centralized training of a ResNet18 pneumonia classifier on the RSNA Pneumonia Detection Challenge chest X-rays. Three simulated clinics each train on their own share of the data, and a server averages their weights. The work was done as a research assistant in Prof. Adnan Yazici's group at Nazarbayev University.

## Result

Both runs use the same 25,014 patients (one image each), the same stratified 80/20 split (`random_state=42`) and the same test set of 5,003 patients.

| Run | Accuracy | ROC-AUC |
|---|---:|---:|
| Federated, FedAvg, 3 clients, final round (round 5) | 0.841 | 0.874 |
| Centralized, best epoch | 0.834 | 0.867 |
| Centralized, final epoch (epoch 5) | 0.825 | 0.846 |

Federated training matched centralized training on this data. The federated figure is the final round. The centralized figures show both the best epoch and the final epoch, so the comparison does not favor the federated run.

Per-round and per-epoch numbers are listed under [Full training logs](#full-training-logs).

## Setup

Python 3.10 or later.

```bash
git clone https://github.com/Ser1q/FederaMedMVP.git
cd FederaMedMVP
pip install -r requirements.txt torchvision
```

The scripts use Apple MPS when it is available and the CPU otherwise.

## Data

The data is the [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge) on Kaggle. It needs a Kaggle account and acceptance of the competition rules, so it is not included here.

Download `stage_2_train_images/` and `stage_2_train_labels.csv` and place them in:

```
V0_rsna/rsna-pneumonia-dataset/
  stage_2_train_images/
  stage_2_train_labels.csv
```

Labels are grouped by `patientId` with `Target = max`, so a patient with any pneumonia box is class 1. Patients without a local `.dcm` file are dropped. The reported run kept 25,014 patients.

## How to run

Centralized baseline (run it from inside `V0_rsna/`, because it reads the data with relative paths):

```bash
cd V0_rsna
python train_rsna_centralized.py
```

Federated run with FedAvg:

```bash
python V0_rsna/train_rsna_decentralized.py --num_clients 3 --rounds 5 --local_epochs 1
```

Both scripts print accuracy and ROC-AUC on the test set after every epoch or round and save the weights to `V0_rsna/*.pth`.

## Setup details

| Setting | Value |
|---|---|
| Model | ResNet18, ImageNet weights, 2-class head |
| Input | DICOM to RGB, resized to 224x224, ImageNet normalization |
| Optimizer | Adam, learning rate 1e-4, batch size 16 |
| Centralized | 5 epochs |
| Federated | 3 clients, 5 rounds, 1 local epoch per round, aggregation weighted by client sample count |
| Client split | stratified by label, about 6,670 patients and 1,536 positives per client |

## Limitations

- One run with one seed. No confidence intervals yet.
- The client split is stratified and close to IID. Real clinics differ in scanners and patients, so this setup is the easy case for federated learning.
- Clients are simulated in one process. No network or privacy mechanism is modelled.

## Repository layout

```
V0_rsna/train_rsna_centralized.py    centralized ResNet18 baseline
V0_rsna/train_rsna_decentralized.py  FedAvg across simulated clinics
V0_MNIST/                            first FedAvg prototype on ChestMNIST (medmnist)
```

## Full training logs

Centralized:

| Epoch | Loss | Accuracy | ROC-AUC |
|---|---:|---:|---:|
| 1 | 0.4001 | 0.8337 | 0.8655 |
| 2 | 0.3567 | 0.8223 | 0.8673 |
| 3 | 0.3208 | 0.8319 | 0.8648 |
| 4 | 0.2688 | 0.8181 | 0.8458 |
| 5 | 0.1794 | 0.8245 | 0.8463 |

Federated (client sample counts 6,671, 6,670 and 6,670):

| Round | Local loss | Accuracy | ROC-AUC |
|---|---:|---:|---:|
| 1 | 0.4282 | 0.8227 | 0.8563 |
| 2 | 0.3912 | 0.8175 | 0.8641 |
| 3 | 0.3730 | 0.8357 | 0.8683 |
| 4 | 0.3485 | 0.8415 | 0.8758 |
| 5 | 0.3173 | 0.8409 | 0.8737 |
