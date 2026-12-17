"""Gemeinsame Aktionsvorhersage und schlankes Dreamer-Netz für Simulations-Worker."""

from copy import deepcopy
import math

import torch
from gymnasium import spaces
from stable_baselines3.common.policies import BasePolicy
from torch import nn
from torch.nn import functional as F
from torchrl.modules import DreamerV3MLP, MaskedOneHotCategorical, RSSMPosteriorV3, RSSMPriorV3

from .EpisodeReplayBuffer import positive_integer


def _observation_fields(space, path=()):
    """Liest alle Zahlenfelder des Gymnasium-Formats in fester Reihenfolge."""
    fields = []
    if isinstance(space, spaces.Dict):
        for name, child in space.spaces.items():
            fields.extend(_observation_fields(child, path + (name,)))
    else:
        fields.append((path, space))
    return fields


def _field(observation, path):
    for name in path:
        observation = observation[name]
    return observation


def score_candidates(scorer, state, belief, candidates):
    """Bewertet jeden echten Kandidaten mit demselben Actor-Netz."""
    latent = torch.cat((state, belief), dim=-1).unsqueeze(-2)
    latent = latent.expand(*candidates.shape[:-1], latent.shape[-1])
    return scorer(torch.cat((latent, candidates), dim=-1)).squeeze(-1)


class DreamerPolicyBase(BasePolicy):
    """Gemeinsame Eingabeaufbereitung, Zustandsnetze und rekurrente Aktionsauswahl."""

    def __init__(
        self, observation_space, action_space, *, hidden_dim=128,
        stochastic_variables=8, stochastic_classes=8,
        normalize_images=False, network_schema=None,
    ):
        if not isinstance(observation_space, spaces.Dict):
            raise ValueError("Dreamer benötigt die Dict-Beobachtungen der Fabrik.")
        if not isinstance(action_space, spaces.Discrete) or action_space.start != 0:
            raise ValueError("Dreamer benötigt diskrete Kandidatenindizes ab 0.")
        super().__init__(observation_space, action_space, normalize_images=normalize_images)
        if set(observation_space.spaces) != {"context", "entities", "candidates"}:
            raise ValueError("Dreamer benötigt das aktuelle Beobachtungsformat mit context, entities und candidates.")
        self.network_schema = deepcopy(network_schema)
        self.hidden_dim = positive_integer("hidden_dim", hidden_dim)
        self.stochastic_variables = positive_integer("stochastic_variables", stochastic_variables)
        self.stochastic_classes = positive_integer("stochastic_classes", stochastic_classes)
        self.state_size = self.stochastic_variables * self.stochastic_classes
        self.action_count = action_space.n
        self.candidate_size = observation_space["candidates"]["features"].shape[-1]
        # Kandidaten sind ein externes Aktionsangebot, kein Teil des gelernten Zustands.
        # Der Actor liest sie weiterhin separat aus der unveränderten RL-Beobachtung.
        self.observation_fields = [
            (path, field_space) for path, field_space in _observation_fields(observation_space)
            if path[0] in ("context", "entities")
        ]
        self.observation_slices = {}
        self.observation_size = 0
        for path, field_space in self.observation_fields:
            name = ".".join(path)
            size = math.prod(field_space.shape)
            self.observation_slices[name] = slice(self.observation_size, self.observation_size + size)
            self.observation_size += size
        if observation_space["candidates"]["features"].shape[0] != self.action_count:
            raise ValueError("Kandidatenzahl und Aktionsraum müssen übereinstimmen.")
        if observation_space["candidates"]["mask"].shape != (self.action_count,):
            raise ValueError("Die Kandidatenmaske passt nicht zum Aktionsraum.")

        self.encoder = DreamerV3MLP(
            self.observation_size, hidden_dim, depth=2, num_cells=hidden_dim,
        )
        self.prior = RSSMPriorV3(
            action_shape=(self.candidate_size,), action_dim=self.candidate_size,
            hidden_dim=hidden_dim, rnn_hidden_dim=hidden_dim,
            num_categoricals=stochastic_variables, num_classes=stochastic_classes,
            unimix=0.01,
        )
        self.posterior = RSSMPosteriorV3(
            hidden_dim=hidden_dim, rnn_hidden_dim=hidden_dim, obs_embed_dim=hidden_dim,
            num_categoricals=stochastic_variables, num_classes=stochastic_classes,
            unimix=0.01,
        )

    def _flat_observation(self, observation, batch_size=None):
        # Nur Zustandsfelder; weder Kandidatenmerkmale noch Kandidatenmaske kodieren.
        values = []
        for path, field_space in self.observation_fields:
            value = torch.as_tensor(_field(observation, path), dtype=torch.float32, device=self.device)
            expected_shape = field_space.shape
            if batch_size is not None:
                expected_shape = (batch_size,) + expected_shape
            if tuple(value.shape) != expected_shape:
                raise ValueError(f"Falsche Form im Dreamer-Beobachtungsfeld {'.'.join(path)}.")
            if batch_size is None:
                values.append(value.reshape(-1))
            else:
                values.append(value.reshape(batch_size, -1))
        flat = torch.cat(values, dim=-1)
        if not bool(torch.isfinite(flat).all()):
            raise ValueError("Dreamer-Beobachtungsfelder müssen endlich sein.")
        return flat

    def _state_observation(self, flat):
        """Ordnet einen einzelnen dekodierten Zustandsvektor seinen Schemafeldern zu."""
        import numpy as np

        values = np.asarray(flat, dtype=np.float32)
        if values.shape != (self.observation_size,) or not np.isfinite(values).all():
            raise ValueError("Die Weltmodellvorhersage hat keine gültige Zustandsform.")
        result = {"entities": {}}
        for path, field_space in self.observation_fields:
            value = values[self.observation_slices[".".join(path)]].reshape(field_space.shape)
            if path[0] == "context":
                result["context"] = value
            else:
                result["entities"][path[1]] = value
        return result

    def _observe(self, flat_observation, previous_state, previous_belief, previous_action, deterministic=False):
        _, _, belief = self.prior(previous_state, previous_belief, previous_action)
        logits, state = self.posterior(belief, self.encoder(flat_observation))
        if deterministic:
            state = F.one_hot(logits.argmax(-1), self.stochastic_classes).float().flatten(-2)
        return state, belief

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        self.set_training_mode(False)
        batched = len(observation["context"].shape) == 2
        if batched:
            batch_size = len(observation["context"])
        else:
            batch_size = 1
        if state is None:
            belief = torch.zeros(batch_size, self.hidden_dim, device=self.device)
            latent = torch.zeros(batch_size, self.state_size, device=self.device)
            previous_action = torch.zeros(batch_size, self.candidate_size, device=self.device)
        else:
            belief = torch.as_tensor(state[0], dtype=torch.float32, device=self.device)
            latent = torch.as_tensor(state[1], dtype=torch.float32, device=self.device)
            previous_action = torch.as_tensor(state[2], dtype=torch.float32, device=self.device)
        if episode_start is not None:
            reset = torch.as_tensor(episode_start, dtype=torch.bool, device=self.device).reshape(-1, 1)
            belief = belief.masked_fill(reset, 0)
            latent = latent.masked_fill(reset, 0)
            previous_action = previous_action.masked_fill(reset, 0)
        if batched:
            flat = self._flat_observation(observation, batch_size)
        else:
            flat = self._flat_observation(observation).unsqueeze(0)
        candidates = torch.as_tensor(observation["candidates"]["features"], dtype=torch.float32, device=self.device)
        candidates = candidates.reshape(batch_size, self.action_count, self.candidate_size)
        mask = torch.as_tensor(observation["candidates"]["mask"], dtype=torch.bool, device=self.device).reshape(batch_size, self.action_count)
        if not bool(mask.any(-1).all()):
            raise ValueError("Eine reale Entscheidung benötigt wenigstens einen gültigen Kandidaten.")
        with torch.no_grad():
            latent, belief = self._observe(flat, latent, belief, previous_action, deterministic)
            logits = self.actor_network.score(latent, belief, candidates)
            distribution = MaskedOneHotCategorical(logits=logits, mask=mask)
            if deterministic:
                actions = logits.masked_fill(~mask, -torch.inf).argmax(-1)
            else:
                actions = distribution.sample().argmax(-1)
            selected = candidates[torch.arange(batch_size, device=self.device), actions]
        carry = (belief.cpu().numpy(), latent.cpu().numpy(), selected.cpu().numpy())
        actions = actions.cpu().numpy()
        if not batched:
            actions = actions[0]
        return actions, carry

    def _predict(self, observation, deterministic=False):
        action, _ = self.predict(observation, deterministic=deterministic)
        return torch.as_tensor(action, dtype=torch.long, device=self.device)

    def forward(self, observation, deterministic=False):
        return self._predict(observation, deterministic)

    def inference_kwargs(self):
        return {
            "hidden_dim": self.hidden_dim,
            "stochastic_variables": self.stochastic_variables,
            "stochastic_classes": self.stochastic_classes,
            "normalize_images": self.normalize_images,
            "network_schema": deepcopy(self.network_schema),
        }

    def inference_state_dict(self):
        # Nur diese vier Netzteile werden für reale Aktionsentscheidungen benötigt.
        parameters = {}
        for name in ("encoder", "prior", "posterior", "actor_network.scorer"):
            module = self.get_submodule(name)
            for key, value in module.state_dict().items():
                parameters[name + "." + key] = value
        return parameters


class _CandidateScorer(nn.Module):
    def __init__(self, feature_size, candidate_size, hidden_dim):
        super().__init__()
        self.scorer = DreamerV3MLP(
            feature_size + candidate_size, 1, depth=2, num_cells=hidden_dim,
        )

    def score(self, state, belief, candidates):
        return score_candidates(self.scorer, state, belief, candidates)


class DreamerInferencePolicy(DreamerPolicyBase):
    """Wählt reale Aktionen, ohne Decoder, Critic oder Trainingsoptimierer zu erstellen."""

    def __init__(self, observation_space, action_space, **kwargs):
        super().__init__(observation_space, action_space, **kwargs)
        self.actor_network = _CandidateScorer(
            self.state_size + self.hidden_dim, self.candidate_size, self.hidden_dim,
        )
