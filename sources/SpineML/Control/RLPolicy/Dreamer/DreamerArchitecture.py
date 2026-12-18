"""Dreamer-only format boundary; the shared observation schema stays unchanged."""


# Version 3 replaces learned reward/continuation heads with the fixed RLReward
# evaluation of decoded state and predicted cumulative transport/setup times.
# Versions 1 and 2 have different outputs, loss terms and episode metadata.
DREAMER_ARCHITECTURE_VERSION = 3
DREAMER_TRAINING_CHECKPOINT_VERSION = 3
WORLD_MODEL_INPUT_GROUPS = ("context", "entities")
IMAGINATION_CANDIDATE_SOURCE = "SpineActionGenerator"
IMAGINATION_REWARD_SOURCE = "RLReward"
