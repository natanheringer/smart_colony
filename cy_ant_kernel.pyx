# cy_ant_kernel.pyx
# Kernel numérico completo para movimento de formigas com borda e obstáculos básicos.

from libc.math cimport cosf, sinf, atan2f, fabsf, sqrtf
from libc.stdlib cimport malloc, free
cimport cython

cdef float PI = 3.141592653589793
cdef float TWO_PI = 6.283185307179586


cdef inline float clampf(float v, float lo, float hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@cython.boundscheck(False)
@cython.wraparound(False)
def step_ants_with_physics(
    float[:] xs,          # posições x
    float[:] ys,          # posições y
    float[:] angles,      # ângulos atuais
    int[:] states,        # AntState (0=SEARCHING, 1=RETURNING, 2=FLEEING, 3=IDLE)
    bint[:] carrying,     # 0/1 indicando se está carregando comida
    int[:] border_cooldowns,  # contador de cooldown de borda
    float speed,          # velocidade base
    float width,          # largura do mundo
    float height,         # altura do mundo
    float nest_x,         # posição x do ninho
    float nest_y,         # posição y do ninho
    float ant_radius,     # raio da formiga (para clamp de borda)
    float[:] obs_x,       # posições x dos obstáculos (centros)
    float[:] obs_y,       # posições y dos obstáculos (centros)
    float[:] obs_w,       # larguras dos obstáculos
    float[:] obs_h,       # alturas dos obstáculos
    int num_obstacles,    # número de obstáculos
):
    """
    Atualiza posição/ângulo de N formigas com física completa:
    - Movimento baseado em estado (SEARCHING/RETURNING/FLEEING)
    - Correção de borda (com cooldown)
    - Desvio básico de obstáculos
    - Clamp final nos limites
    """
    cdef int n = xs.shape[0]
    cdef int i, j
    cdef float x, y, ang, dx, dy, vx, vy, new_x, new_y
    cdef float margin = ant_radius + 1.0
    cdef float step_len
    cdef bint hit_border, hit_obstacle
    cdef float obs_left, obs_right, obs_top, obs_bottom
    cdef float away_x, away_y, away_len

    for i in range(n):
        x = xs[i]
        y = ys[i]
        ang = angles[i]
        new_x = x
        new_y = y

        # border escape mode: se cooldown ativo, força movimento direto ao ninho
        if border_cooldowns[i] > 0:
            border_cooldowns[i] -= 1
            dx = nest_x - x
            dy = nest_y - y
            if dx != 0 or dy != 0:
                ang = atan2f(dy, dx)
                angles[i] = ang
                step_len = speed * 100.0
                dist_to_nest = sqrtf(dx*dx + dy*dy)
                if step_len > dist_to_nest:
                    step_len = dist_to_nest
                vx = cosf(ang) * step_len
                vy = sinf(ang) * step_len
                new_x = x + vx
                new_y = y + vy
            else:
                # já está no ninho, não move
                new_x = x
                new_y = y
        else:
            # movimento normal baseado em estado
            if states[i] == 1 or (states[i] == 2):  # RETURNING ou FLEEING
                # vai direto ao ninho
                dx = nest_x - x
                dy = nest_y - y
                if dx != 0 or dy != 0:
                    ang = atan2f(dy, dx)
                    angles[i] = ang
                vx = cosf(ang) * speed
                vy = sinf(ang) * speed
                if states[i] == 2:  # FLEEING é mais rápido
                    vx *= 1.6
                    vy *= 1.6
                new_x = x + vx
                new_y = y + vy
            else:  # SEARCHING ou IDLE
                # anda reto no ângulo atual
                vx = cosf(ang) * speed
                vy = sinf(ang) * speed
                new_x = x + vx
                new_y = y + vy

        # checagem de borda: se próximo passo sairia do mapa, ativa cooldown e recalcula movimento
        hit_border = False
        if new_x <= margin or new_x >= width - margin or new_y <= margin or new_y >= height - margin:
            hit_border = True
            border_cooldowns[i] = 20
            # recalcular movimento direto ao ninho imediatamente
            dx = nest_x - x
            dy = nest_y - y
            if dx != 0 or dy != 0:
                ang = atan2f(dy, dx)
                angles[i] = ang
                step_len = speed * 100.0
                dist_to_nest = sqrtf(dx*dx + dy*dy)
                if step_len > dist_to_nest:
                    step_len = dist_to_nest
                vx = cosf(ang) * step_len
                vy = sinf(ang) * step_len
                new_x = x + vx
                new_y = y + vy
            else:
                new_x = x
                new_y = y

        # desvio básico de obstáculos (só se não estiver em escape mode)
        if border_cooldowns[i] == 0 and num_obstacles > 0:
            hit_obstacle = False
            for j in range(num_obstacles):
                obs_left = obs_x[j] - obs_w[j] * 0.5
                obs_right = obs_x[j] + obs_w[j] * 0.5
                obs_top = obs_y[j] - obs_h[j] * 0.5
                obs_bottom = obs_y[j] + obs_h[j] * 0.5

                if obs_left <= new_x <= obs_right and obs_top <= new_y <= obs_bottom:
                    # colidiu com obstáculo: empurra para longe do centro
                    away_x = x - obs_x[j]
                    away_y = y - obs_y[j]
                    away_len = sqrtf(away_x*away_x + away_y*away_y)
                    if away_len > 0.001:
                        ang = atan2f(away_y, away_x)
                        angles[i] = ang
                        vx = cosf(ang) * speed * 0.8
                        vy = sinf(ang) * speed * 0.8
                        new_x = x + vx
                        new_y = y + vy
                    hit_obstacle = True
                    break

        # clamp final nos limites
        new_x = clampf(new_x, ant_radius, width - ant_radius)
        new_y = clampf(new_y, ant_radius, height - ant_radius)

        xs[i] = new_x
        ys[i] = new_y
