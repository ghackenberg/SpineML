"""Weltmodell-Loss für Zustand und aufgelaufene Zeiten, ohne Belohnungsnetz."""

import torch
from tensordict import TensorDict
from torch import nn
from torchrl.modules.functional import symlog
from torchrl.objectives import categorical_kl_terms


class DreamerStateLoss(nn.Module):
    """Behält Dreamers KL-Abgleich; lernt keine bekannte Bewertungsformel."""

    def __init__(self, world_model):
        super().__init__()
        self.world_model = world_model

    def forward(self, sample):
        # Neue Container, aber keine Kopie der großen Beobachtungstensoren.
        predicted = self.world_model(sample.select(*sample.keys(True, True)))
        dynamic, representation = categorical_kl_terms(
            predicted["next", "posterior_logits"],
            predicted["next", "prior_logits"],
            free_nats=1.0, unimix=0.01,
        )
        reconstruction = (
            symlog(sample["next", "observation"])
            - symlog(predicted["next", "reco_pixels"])
        ).square().mean()
        time_error = (
            symlog(sample["next", "time_totals"])
            - symlog(predicted["next", "predicted_time_totals"])
        ).square().mean()
        losses = TensorDict({
            "loss_model_reco": reconstruction,
            "loss_model_dynamic": dynamic,
            "loss_model_representation": 0.1 * representation,
            "loss_model_time_totals": time_error,
        }, batch_size=[], device=sample.device)
        return losses, predicted
