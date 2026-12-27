"""Interval wrenches through UniLab's public body-wrench contract."""

from __future__ import annotations

import numpy as np


class BodyWrench:
    """Submit one control step's world-frame wrench to named bodies.

    HOST_BRIDGE backends take the formal interval plan. A device-resident
    backend rejects device wrench writes while the asynchronous step receipt is
    pending, so its wrench takes the public host staging path instead.
    """

    def __init__(self, backend, entities, body_names, *, device, torque: bool, term_name: str):
        import torch
        from unisim.backend.base import TensorExecution

        self._backend = backend
        self._term_name = term_name
        self._torque = torque
        self.body_names = tuple(body_names)
        self._host_staging = (
            backend.get_tensor_capabilities().execution is TensorExecution.DEVICE_RESIDENT
        )
        owner = {name: entity for entity in entities for name in entity.body_names}
        missing = [name for name in self.body_names if name not in owner]
        if missing:
            raise ValueError(f"wrench bodies are not declared by a scene entity: {missing}")
        self._bindings = []
        for entity in entities:
            columns = np.asarray(
                [column for column, name in enumerate(self.body_names) if owner[name] is entity],
                dtype=np.intp,
            )
            if not len(columns):
                continue
            ids, _ = entity.find_bodies([self.body_names[column] for column in columns])
            _, backend_ids = entity.bind_body_wrench(
                np.asarray(ids, dtype=np.intp), torque=torque, term_name=term_name
            )
            self._bindings.append(
                (entity, backend_ids, torch.as_tensor(columns, dtype=torch.long, device=device))
            )

    def apply(self, wrench):
        """Stage ``wrench`` (num_envs, len(body_names), 6) for the upcoming control step."""
        for entity, backend_ids, columns in self._bindings:
            values = wrench.index_select(1, columns)
            forces, torques = values[..., :3], values[..., 3:]
            if self._host_staging:
                host = values.detach().cpu().numpy()
                self._backend.apply_body_force(
                    backend_ids,
                    np.ascontiguousarray(host[..., :3]),
                    np.ascontiguousarray(host[..., 3:]),
                )
                continue
            entity.apply_body_wrench_to_sim(
                forces, torques if self._torque else None, backend_ids,
                term_name=self._term_name,
            )
