# Contact force estimation with embedded yarn sensors

Research code for contact localisation and force estimation in a pneumatic soft manipulator. The free-space LSTM predicts tip angle and two yarn voltages from pressure history. A second LSTM uses deviations from those predictions to detect and localise contact.

## Quick start

Use Python 3.10 or later. From the repository root, run the small-angle force tests without experimental data or third-party dependencies.

```sh
python -m unittest test_force
```

For training and plotting, install the dependencies in a virtual environment.

```sh
python -m pip install -r requirements.txt
```

## LSTM experiments

The offline comparison in `source/` covers the 31 mm obstacle setting. It uses a fixed 2 s free-space model for residual generation and compares recurrent windows of 1 to 4 s. The midpoint is a negative example for the in-region detection task. The channel names Vout2 and Vout3 in the acquisition logs correspond to the first and second active yarn sensors.

Training requires the matching experiment files. This source release excludes recordings, prepared arrays, checkpoints and result tables. It does not include the separate two-height model training pipeline.

1. Place the prepared `free.npz`, `contact.npz`, `free_index.csv` and `contact_index.csv` files under `data/`. Alternatively, with the original checkpoint directories under `original/` and the matching recordings under `logs/`, create the data directory and run `python source/prepare.py logs`.
2. Run the full search, summarise the trials and plot the results in order.

```sh
python source/search.py 1
python source/summarize.py
python replot.py
```

The search writes checkpoints to `results/trials/`. The plotting script can also use existing summary tables in `results/`. The optional verification script targets the original experiment archive.

## Force estimation

- `force/moment_arm.py` is a separate reference implementation of the manuscript's small-angle calculation. It assumes quasi-static tracking at a fixed reference angle, a transverse point load and negligible force at detection. Each new contact resets the disturbance reference. The input position is in millimetres and the observer disturbance is in N m.
- `force/replay.py` reconstructs historical trials offline using a measured onset force and a position-weighted change in the controller integral. This calculation differs from the zero-onset moment-arm estimator. The reference implementation was not used to generate the archived replay results.
- To replay recorded events, place a working copy of each run's `metadata.json` and `events.jsonl.gz` in `force/data/20.../` using its original timestamped directory name. Run `python force/replay.py` followed by `python force/plot_force.py`. Replay writes derived CSV files into the run folders.
