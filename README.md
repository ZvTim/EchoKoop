# EchoKoop

**Learn the lift, freeze the flow.** Time-series and CFD forecasting with the supplied clean temporal core. English comments; no datasets or pretrained weights.

## Install

Use Python 3.11 and the PyTorch build appropriate for your device:

```bash
pip install -r requirements.txt
```

## Train

All model and training parameters are written directly in two shell scripts. Edit DATA_ROOT, DEVICE, SEEDS and the parameters there, then run in Bash (Linux, WSL or Git Bash):

```bash
bash scripts/run_timeseries.sh ETTh1
bash scripts/run_timeseries.sh Weather
bash scripts/run_timeseries.sh PEMS04
bash scripts/run_cfd.sh cylinder
bash scripts/run_cfd.sh dam
```

The time-series script supports ETTh1/2, ETTm1/2, Weather, Exchange and PEMS03/04/07/08. It runs the listed horizons and seeds sequentially. CFD uses the three-stage settings listed in its script. Use a new output folder when changing parameters.

Outputs go to outputs/: weights, metrics, sample predictions and resolved training settings. Data stays outside the project.

Under DATA_ROOT, use ETT-small/ETTh1.csv (and the other ETT files), weather/weather.csv, exchange_rate/exchange_rate.csv, or PEMS04/PEMS04.npz (similarly for other PEMS datasets). CSV input uses numeric columns and ignores the date column; PEMS uses the first feature of the data array [time,nodes,features].

For CFD, DATA_ROOT contains cylinder/cylinder_train_data.npy and cylinder/cylinder_val_data.npy, or the corresponding dam files. Arrays have shape [trajectories,frames,2,64,64]. The train file is split by complete trajectories; the val file is held out for testing.

Parameters follow the archived analytic submission and Cylinder/Dam profiles. Time series uses Adam, SmoothL1(beta=0.15), validation-MSE checkpoint selection and seeds 0/1/2. Scaling uses training data only. ETT uses its fixed 12/4/4-month split, Weather/Exchange use 7:1:2, and PEMS uses 6:2:2. The scripts list all remaining settings.

## Interactive notebooks

```bash
pip install -r requirements-demo.txt
jupyter lab
```

- [Time series](notebooks/01_TimeSeries_Interactive.ipynb): short training, forecasts and fixed-operator exploration.
- [CFD](notebooks/02_CFD_Interactive.ipynb): field predictions, error maps and time sliders.

Both generate small arrays in memory as tutorials. CFD starts untrained and offers a brief fit button.

## Code

- models/EchoKoop.py: supplied clean temporal core, English comments, original reservoir path retained.
- models/EchoKoop_cfd.py and models/flow_autoencoder.py: spatial adapter for 64x64 fields.
- run_timeseries.py and run_cfd.py: training/evaluation; use --help for arguments.
- scripts/run_timeseries.sh and scripts/run_cfd.sh: editable parameters and direct commands.

Later ablation configuration switches are excluded. Synthetic CPU checks passed; real-data scores and GPU execution have not been rerun. Historical CFD weights may not match this clean temporal core. See [attribution](THIRD_PARTY.md). Nothing has been uploaded to GitHub.
