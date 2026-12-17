"""Dreamer-only format boundary; the shared observation schema stays unchanged."""


# Version 2 removes candidates and their mask from the learned state model.
# It cannot use the old encoder/decoder shapes or an old mask-head checkpoint.
DREAMER_ARCHITECTURE_VERSION = 2
DREAMER_TRAINING_CHECKPOINT_VERSION = 2
WORLD_MODEL_INPUT_GROUPS = ("context", "entities")
IMAGINATION_CANDIDATE_SOURCE = "SpineActionGenerator"
