"""Actor-Netz für die schemaorientiert kodierte PolicyObservation."""

from __future__ import annotations

from copy import deepcopy
from numbers import Integral
from typing import Any

from gymnasium import spaces
import numpy as np
import torch
from torch import nn


def positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} muss eine positive ganze Zahl sein.")
    return int(value)


def _create_encoder(input_size: int, embedding_size: int) -> nn.Sequential:
    """Berechnet einen gelernten Merkmalsvektor aus einer vollständigen Zahlenzeile."""
    return nn.Sequential(
        nn.Linear(input_size, embedding_size),
        nn.Tanh(),
        nn.Linear(embedding_size, embedding_size),
        nn.Tanh(),
    )


class MonteCarloPolicy(nn.Module):
    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space: spaces.Discrete,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        *,
        network_schema: dict,
        wait_columns=(),
        mask_wait_columns=(),
    ):
        super().__init__()
        self.embedding_dim = positive_integer("embedding_dim", embedding_dim)
        self.hidden_dim = positive_integer("hidden_dim", hidden_dim)
        self.observation_space = observation_space
        self.network_schema = deepcopy(network_schema)

        if not isinstance(action_space, spaces.Discrete) or action_space.start != 0:
            raise ValueError("REINFORCE benötigt Discrete-Aktionen ab Index 0.")
        if set(observation_space.spaces) != {"context", "entities", "candidates"}:
            raise ValueError("Das Netz benötigt context, entities und candidates.")
        self.max_actions, candidate_size = observation_space["candidates"]["features"].shape
        if action_space.n != self.max_actions:
            raise ValueError("Der Aktionsraum muss eine Stelle pro Kandidatenplatz haben.")
        if observation_space["candidates"]["mask"].shape != (self.max_actions,):
            raise ValueError("Die Kandidatenmaske passt nicht zur Kandidatentabelle.")

        # Alle Tabellen und alle Spalten kommen aus dem gemeinsamen Feldschema.
        self.table_names = sorted(self.network_schema["tables"])
        self.table_masks = {}
        self.entity_encoders = nn.ModuleDict()
        expected_fields = set()
        entity_spaces = observation_space["entities"].spaces
        for name in self.table_names:
            mask_name = self.network_schema["tables"][name]["mask"]
            self.table_masks[name] = mask_name
            expected_fields.add(name)
            expected_fields.add(mask_name)
            row_count, width = entity_spaces[name].shape
            if entity_spaces[mask_name].shape != (row_count,):
                raise ValueError(f"Die Zeilenmaske von entities.{name} hat die falsche Form.")
            self.entity_encoders[name] = _create_encoder(width, self.embedding_dim)
        if set(entity_spaces) != expected_fields:
            raise ValueError("Entitätstabellen und Netzschema stimmen nicht überein.")

        context_size = observation_space["context"].shape[0]
        self.context_encoder = _create_encoder(context_size, self.embedding_dim)
        self.candidate_encoder = _create_encoder(candidate_size, self.embedding_dim)
        self.context_references = self.network_schema["context_references"]
        self.candidate_references = self.network_schema["candidate_references"]
        self._validate_references(self.context_references, context_size)
        self._validate_references(self.candidate_references, candidate_size)

        # Allgemeine Zusammenfassung, aktuelles Objekt und Kandidatenbezüge.
        summary_count = 1 + 2 * len(self.table_names) + 2 + len(self.context_references)
        input_count = summary_count + 1 + len(self.candidate_references)
        self.mask_wait_columns = tuple(mask_wait_columns)
        if self.mask_wait_columns and (wait_columns or min(self.mask_wait_columns) < 0
                                       or max(self.mask_wait_columns) >= candidate_size):
            raise ValueError("Invalid wait mask columns or incompatible two-head actor.")
        self.wait_columns = tuple(wait_columns)
        if self.wait_columns:
            if min(self.wait_columns) < 0 or max(self.wait_columns) >= candidate_size:
                raise ValueError("Ungültige Spalten für Warteaktionen.")
            self.wait_head = nn.Sequential(
                nn.Linear(summary_count * self.embedding_dim, self.hidden_dim),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, 2),
            )
        self.scorer = nn.Sequential(
            nn.Linear(input_count * self.embedding_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 1),
        )

    def _validate_references(self, references, source_width):
        for reference in references:
            table = reference["table"]
            if table not in self.table_masks:
                raise ValueError(f"Unbekannte Zieltabelle im Netzschema: {table!r}.")
            target_width = self.observation_space["entities"][table].shape[1]
            if not 0 <= reference["column"] < source_width:
                raise ValueError("Ungültige Quellspalte im Netzschema.")
            if not 0 <= reference["target_column"] < target_width:
                raise ValueError("Ungültige Zielspalte im Netzschema.")

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def set_training_mode(self, mode: bool) -> None:
        self.train(mode)

    @staticmethod
    def _pool(rows: torch.Tensor, mask: torch.Tensor):
        # Nur belegte Zeilen beeinflussen Mittelwert und Maximum.
        empty_rows = ~mask.unsqueeze(-1)
        count = mask.sum(dim=1, keepdim=True)
        masked_rows = rows.masked_fill(empty_rows, 0)
        row_sum = masked_rows.sum(dim=1)
        safe_count = count.clamp_min(1)
        mean = row_sum / safe_count
        if rows.shape[1] == 0:
            return mean, mean
        maximum = rows.masked_fill(empty_rows, -torch.inf).amax(dim=1)
        maximum = maximum.masked_fill(count == 0, 0)
        return mean, maximum

    def _convert_observation(self, observation, field_space, unbatched, batch_size, path):
        if isinstance(field_space, spaces.Dict):
            if set(observation.keys()) != set(field_space.spaces):
                raise ValueError(f"Die Felder in {path} passen nicht zum gespeicherten Schema.")
            result = {}
            for name, child_space in field_space.spaces.items():
                result[name] = self._convert_observation(
                    observation[name], child_space, unbatched, batch_size, f"{path}.{name}",
                )
            return result

        value = torch.as_tensor(observation, device=self.device)
        if unbatched:
            value = value.unsqueeze(0)
        if tuple(value.shape[1:]) != field_space.shape or value.shape[0] != batch_size:
            raise ValueError(f"Falsche Form im Beobachtungsfeld {path}.")
        is_mask = isinstance(field_space, spaces.MultiBinary)
        if path == "observation.candidates.mask":
            is_mask = True
        for mask_name in self.table_masks.values():
            if path == f"observation.entities.{mask_name}":
                is_mask = True
                break
        if is_mask:
            if not bool(((value == 0) | (value == 1)).all()):
                raise ValueError(f"{path} darf nur 0 und 1 enthalten.")
            return value.bool()
        return value.float()

    def _observations(self, observation: Any) -> dict:
        unbatched = np.ndim(observation["context"]) == 1
        if unbatched:
            batch_size = 1
        else:
            batch_size = observation["context"].shape[0]
        return self._convert_observation(
            observation, self.observation_space, unbatched, batch_size, "observation",
        )

    def _reference_features(self, source, tables, encoded_tables, masks, reference):
        # Die Zuordnung folgt einer ID-Spalte des Feldschemas, keiner Bewertungsregel.
        source_ids = source[..., reference["column"]]
        if source_ids.ndim == 1:
            source_ids = source_ids.unsqueeze(1)
        table = reference["table"]
        target_ids = tables[table][:, :, reference["target_column"]]
        matches = (
            (source_ids.unsqueeze(-1) == target_ids.unsqueeze(1))
            & (source_ids.unsqueeze(-1) > 0)
            & masks[table].unsqueeze(1)
        )
        return torch.matmul(matches.to(encoded_tables[table].dtype), encoded_tables[table])

    def logits(self, observation: Any) -> torch.Tensor:
        values = self._observations(observation)
        action_mask = values["candidates"]["mask"]
        if not bool(action_mask.any(dim=1).all()):
            raise ValueError("Eine Aktionswahl benötigt mindestens einen gültigen Kandidaten.")
        candidates = values["candidates"]["features"].masked_fill(~action_mask.unsqueeze(-1), 0)
        if not bool(torch.isfinite(values["context"]).all()) or not bool(torch.isfinite(candidates).all()):
            raise ValueError("Aktive Beobachtungsmerkmale müssen endlich sein.")

        tables = {}
        encoded_tables = {}
        masks = {}
        parts = [self.context_encoder(values["context"])]
        for name in self.table_names:
            mask = values["entities"][self.table_masks[name]]
            rows = values["entities"][name].masked_fill(~mask.unsqueeze(-1), 0)
            if not bool(torch.isfinite(rows).all()):
                raise ValueError(f"Aktive Merkmale in entities.{name} müssen endlich sein.")
            tables[name], masks[name] = rows, mask
            features = self.entity_encoders[name](rows)
            encoded_tables[name] = features
            mean, maximum = self._pool(features, mask)
            parts.extend((mean, maximum))

        candidate_features = self.candidate_encoder(candidates)
        mean, maximum = self._pool(candidate_features, action_mask)
        parts.extend((mean, maximum))
        for reference in self.context_references:
            related = self._reference_features(
                values["context"], tables, encoded_tables, masks, reference,
            )
            parts.append(related.squeeze(1))
        summary = torch.cat(parts, dim=1)
        summary_per_candidate = summary.unsqueeze(1).expand(-1, self.max_actions, -1)
        candidate_parts = [summary_per_candidate, candidate_features]
        for reference in self.candidate_references:
            related_features = self._reference_features(
                candidates, tables, encoded_tables, masks, reference,
            )
            candidate_parts.append(related_features)
        scorer_input = torch.cat(candidate_parts, dim=2)
        scores = self.scorer(scorer_input)
        logits = scores.squeeze(-1)
        if self.mask_wait_columns:
            wait = candidates[:, :, list(self.mask_wait_columns)].bool().any(dim=-1)
            productive = action_mask & ~wait
            action_mask = torch.where(productive.any(dim=1, keepdim=True), productive, action_mask)
        if self.wait_columns:
            wait = candidates[:, :, list(self.wait_columns)].bool().any(dim=-1)
            return self.joint_logits(self.wait_head(summary), logits, wait, action_mask)
        return logits.masked_fill(~action_mask, -torch.inf)

    @staticmethod
    def joint_logits(group_scores, scores, wait, valid):
        """log P(Aktion) = log P(Gruppe) + log P(Aktion | Gruppe)."""
        members = torch.stack((valid & ~wait, valid & wait), dim=1)
        available = members.any(dim=2)
        groups = group_scores.masked_fill(~available, -torch.inf).log_softmax(dim=1)
        within = scores.unsqueeze(1).masked_fill(~members, -torch.inf)
        # Leere Gruppen vor log_softmax neutralisieren, damit Gradienten endlich bleiben.
        within = within.masked_fill(~available.unsqueeze(2), 0).log_softmax(dim=2)
        joint = groups.unsqueeze(2) + within
        return torch.where(wait, joint[:, 1], joint[:, 0]).masked_fill(~valid, -torch.inf)

    # Tianshou ruft forward() auf; ein rekurrenter Zustand wird hier nicht verwendet.
    def forward(self, obs: Any, state: Any = None, info: Any = None):
        return self.logits(obs), state
