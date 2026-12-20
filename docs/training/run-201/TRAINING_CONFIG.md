# Einstellungen aus dem Trainingsmanifest

Fabrikmodell [example-5.py](../../../sources/examples/normal/example-5.py). Die Testseeds 91–100 sind für die spätere Auswertung reserviert. Die Zeitgrenze wurde automatisch ermittelt.

```json
{
  "algorithm": "TianshouREINFORCE",
  "policy_class": "MonteCarloPolicy",
  "training_settings": {
    "algorithm": "monte-carlo",
    "episodes": 1000,
    "workers": 2,
    "train_seeds": [
      1,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16,
      17,
      18,
      19,
      20,
      21,
      22,
      23,
      24,
      25,
      26,
      27,
      28,
      29,
      30
    ],
    "baseline_seeds": [
      31,
      32,
      33,
      34,
      35,
      36,
      37,
      38,
      39,
      40
    ],
    "evaluation_seeds": [
      91,
      92,
      93,
      94,
      95,
      96,
      97,
      98,
      99,
      100
    ],
    "seed": 201,
    "max_simulation_time": 1622.0,
    "device": "cuda",
    "batch_size": 64,
    "learning_rate": 0.0001,
    "episodes_per_update": 2,
    "checkpoint_every": 1
  },
  "hyperparameters": {
    "learning_rate": 0.0001,
    "batch_size": 64,
    "gamma": 1.0,
    "episodes_per_update": 2,
    "buffer_type": "growing",
    "seed": 201
  },
  "policy_kwargs": {
    "embedding_dim": 32,
    "hidden_dim": 64
  },
  "model_sha256": "ad6c06087b0b6e05acd06922c235f14a27222385a049e4874c8232c535548bdb",
  "global_weights": {
    "makespan": 5.0,
    "total_tardiness": 4.0,
    "total_transport_time": 1.0,
    "tool_change_time": 1.0,
    "rework_job_penalty": 3.0,
    "scrap_job_penalty": 4.0,
    "downgrade_job_penalty": 3.0
  },
  "baseline_reference_values": {
    "makespan": 746.8183793251992,
    "total_tardiness": 7181.938123324726,
    "total_transport_time": 888.5705195961564,
    "tool_change_time": 121.46774584225844
  }
}
```

## Aufrufe ab Projektstamm und Kalibrierung laut Originalmanifest

```powershell
.\.venv\Scripts\python.exe -u sources/tools/train_rl_policy.py --algorithm monte-carlo --device cuda --model sources/examples/normal/example-5.py --output rl_runs/monte_carlo_1000_20261220 --episodes 1000 --workers 2 --episodes-per-update 2 --train-seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 --baseline-seeds 31 32 33 34 35 36 37 38 39 40 --evaluation-seeds 91 92 93 94 95 96 97 98 99 100 --seed 201 --batch-size 64 --learning-rate 0.0001 --checkpoint-every 1
.\.venv\Scripts\python.exe -u sources/tools/train_rl_policy.py --resume rl_runs/monte_carlo_1000_20261220
```

```json
{
  "limit_calibration": {
    "method": "ceil(max(simulation_end_time) * safety_factor)",
    "time_unit": "hours",
    "seeds": [
      31,
      32,
      33,
      34,
      35,
      36,
      37,
      38,
      39,
      40
    ],
    "sample_count": 10,
    "safety_factor": 2.0,
    "observed_min_simulation_end_time": 715.0,
    "observed_max_simulation_end_time": 811.0,
    "max_simulation_time": 1622.0,
    "run_statistics": [
      {
        "seed": 31,
        "simulation_end_time": 737.0,
        "elapsed_seconds": 15.128133300000172,
        "completed": true,
        "unfinished_jobs": 0
      },
      {
        "seed": 32,
        "simulation_end_time": 785.0,
        "elapsed_seconds": 18.100995900000044,
        "completed": true,
        "unfinished_jobs": 0
      },
      {
        "seed": 33,
        "simulation_end_time": 754.0,
        "elapsed_seconds": 16.39077980000002,
        "completed": true,
        "unfinished_jobs": 0
      },
      {
        "seed": 34,
        "simulation_end_time": 722.0,
        "elapsed_seconds": 14.897472499999822,
        "completed": true,
        "unfinished_jobs": 0
      },
      {
        "seed": 35,
        "simulation_end_time": 729.0,
        "elapsed_seconds": 18.46902010000008,
        "completed": true,
        "unfinished_jobs": 0
      },
      {
        "seed": 36,
        "simulation_end_time": 738.0,
        "elapsed_seconds": 14.862562000000025,
        "completed": true,
        "unfinished_jobs": 0
      },
      {
        "seed": 37,
        "simulation_end_time": 715.0,
        "elapsed_seconds": 13.978171700000075,
        "completed": true,
        "unfinished_jobs": 0
      },
      {
        "seed": 38,
        "simulation_end_time": 754.0,
        "elapsed_seconds": 14.105220200000076,
        "completed": true,
        "unfinished_jobs": 0
      },
      {
        "seed": 39,
        "simulation_end_time": 739.0,
        "elapsed_seconds": 15.717455999999856,
        "completed": true,
        "unfinished_jobs": 0
      },
      {
        "seed": 40,
        "simulation_end_time": 811.0,
        "elapsed_seconds": 17.610803499999975,
        "completed": true,
        "unfinished_jobs": 0
      }
    ],
    "interpretation": "Empirische Sicherheitsgrenze mit Reserve, keine garantierte Laufzeitobergrenze."
  },
  "simulation_time_limit": {
    "mode": "automatic",
    "max_simulation_time": 1622.0,
    "requested_max_simulation_time": null
  }
}
```
