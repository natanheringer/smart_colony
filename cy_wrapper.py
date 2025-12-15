import math
from typing import List

import numpy as np

from config import ANT_RADIUS, ANT_SPEED, HEIGHT, NEST_POSITION, USE_CYTHON_KERNEL, WIDTH
from entities import Ant, AntState, Obstacle
from utils import Vec2

try:
    from cy_ant_kernel import step_ants_with_physics

    HAVE_CYTHON = True
except ImportError:
    HAVE_CYTHON = False


def cython_step_from_ants(ants: List[Ant], obstacles: List[Obstacle], nest_pos: Vec2 | None = None):
    """
    Usa o kernel Cython completo para dar um passo físico (posição + ângulo + borda + obstáculos)
    em todas as formigas de uma vez.

    Requer que Ant.update já tenha atualizado estados/ângulos (fase de decisão).
    """
    if not HAVE_CYTHON or not USE_CYTHON_KERNEL or not ants:
        return

    if nest_pos is None:
        nest_pos = Vec2(*NEST_POSITION)

    n = len(ants)
    xs = np.empty(n, dtype=np.float32)
    ys = np.empty(n, dtype=np.float32)
    angles = np.empty(n, dtype=np.float32)
    states = np.empty(n, dtype=np.int32)
    carrying = np.empty(n, dtype=np.bool_)
    border_cooldowns = np.empty(n, dtype=np.int32)

    for i, a in enumerate(ants):
        if not a.alive:
            # formigas mortas não movem, mas precisam estar no array
            xs[i] = a.pos.x
            ys[i] = a.pos.y
            angles[i] = a.angle
            states[i] = 0
            carrying[i] = False
            border_cooldowns[i] = 0
            continue

        xs[i] = float(a.pos.x)
        ys[i] = float(a.pos.y)
        angles[i] = float(a.angle)
        # mapear AntState para int
        if a.state == AntState.SEARCHING:
            states[i] = 0
        elif a.state == AntState.RETURNING:
            states[i] = 1
        elif a.state == AntState.FLEEING:
            states[i] = 2
        else:  # IDLE
            states[i] = 3
        carrying[i] = bool(a.carrying)
        border_cooldowns[i] = int(a.border_cooldown)

    # preparar dados de obstáculos (centros e dimensões)
    num_obs = len(obstacles)
    obs_x = np.empty(num_obs, dtype=np.float32)
    obs_y = np.empty(num_obs, dtype=np.float32)
    obs_w = np.empty(num_obs, dtype=np.float32)
    obs_h = np.empty(num_obs, dtype=np.float32)

    for j, obs in enumerate(obstacles):
        obs_x[j] = float(obs.rect.centerx)
        obs_y[j] = float(obs.rect.centery)
        obs_w[j] = float(obs.rect.width)
        obs_h[j] = float(obs.rect.height)

    # chamar kernel Cython
    step_ants_with_physics(
        xs,
        ys,
        angles,
        states,
        carrying,
        border_cooldowns,
        float(ANT_SPEED),
        float(WIDTH),
        float(HEIGHT),
        float(nest_pos.x),
        float(nest_pos.y),
        float(ANT_RADIUS),
        obs_x,
        obs_y,
        obs_w,
        obs_h,
        num_obs,
    )

    # aplicar de volta
    for i, a in enumerate(ants):
        if not a.alive:
            continue
        a.pos.x = float(xs[i])
        a.pos.y = float(ys[i])
        a.angle = float(angles[i])
        a.border_cooldown = int(border_cooldowns[i])
