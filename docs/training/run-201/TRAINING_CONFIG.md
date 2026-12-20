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
