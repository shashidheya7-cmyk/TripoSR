from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from skimage.measure import marching_cubes


class IsosurfaceHelper(nn.Module):
    points_range: Tuple[float, float] = (0, 1)

    @property
    def grid_vertices(self) -> torch.FloatTensor:
        raise NotImplementedError


class MarchingCubeHelper(IsosurfaceHelper):
    def __init__(self, resolution: int) -> None:
        super().__init__()

        self.resolution = resolution
        self.mc_func: Callable = marching_cubes
        self._grid_vertices: Optional[torch.FloatTensor] = None

    @property
    def grid_vertices(self) -> torch.FloatTensor:
        if self._grid_vertices is None:
            # Keep grid vertices on CPU.
            x = torch.linspace(
                *self.points_range,
                self.resolution,
            )
            y = torch.linspace(
                *self.points_range,
                self.resolution,
            )
            z = torch.linspace(
                *self.points_range,
                self.resolution,
            )

            x, y, z = torch.meshgrid(
                x,
                y,
                z,
                indexing="ij",
            )

            verts = torch.cat(
                [
                    x.reshape(-1, 1),
                    y.reshape(-1, 1),
                    z.reshape(-1, 1),
                ],
                dim=-1,
            ).reshape(-1, 3)

            self._grid_vertices = verts

        return self._grid_vertices

    def forward(
        self,
        level: torch.FloatTensor,
    ) -> Tuple[torch.FloatTensor, torch.LongTensor]:

        # Preserve upstream TripoSR convention.
        volume = (
            -level
            .view(
                self.resolution,
                self.resolution,
                self.resolution,
            )
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )

        # CPU marching cubes.
        vertices, faces, _, _ = marching_cubes(
            volume,
            level=0.0,
            spacing=(1.0, 1.0, 1.0),
            allow_degenerate=False,
        )

        v_pos = torch.from_numpy(
            np.asarray(
                vertices,
                dtype=np.float32,
            )
        )

        t_pos_idx = torch.from_numpy(
            np.asarray(
                faces,
                dtype=np.int64,
            )
        )

        # Preserve the coordinate convention expected by
        # the original TripoSR implementation.
        v_pos = v_pos[..., [2, 1, 0]]

        v_pos = (
            v_pos
            / (self.resolution - 1.0)
        )

        return (
            v_pos.to(
                device=level.device,
                dtype=torch.float32,
            ),
            t_pos_idx.to(
                device=level.device,
                dtype=torch.long,
            ),
        )
