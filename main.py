"""
Ant colony simulation with simple ACO-inspired behavior in Pygame.

Features:
- 2D continuous world with obstacles, food piles, enemies and a nest.
- Two pheromone grids (to_food, to_nest) with evaporation and diffusion.
- Ants wander, follow pheromones, carry food home, and leave trails.
- Enemies hurt ants; colony survives as long as it has ants and food.
"""

import math
import random
from typing import List

import pygame

from config import *  # shared constants and feature toggles
from utils import Vec2, clamp, random_point, jitter_angle
from pheromones import PheromoneGrid
from entities import Ant, AntState, Enemy, FoodPile, Nest, Obstacle, init_ants, spawn_enemies, spawn_food, spawn_new_ants, spawn_obstacles

# Import Cython wrapper (will gracefully fail if kernel not compiled)
try:
    from cy_wrapper import cython_step_from_ants
    HAVE_CYTHON_WRAPPER = True
except ImportError:
    HAVE_CYTHON_WRAPPER = False





def draw_world(
    screen: pygame.Surface,
    ants: List[Ant],
    food: List[FoodPile],
    obstacles: List[Obstacle],
    enemies: List[Enemy],
    pheromone: PheromoneGrid,
    font: pygame.font.Font,
    ticks: int,
    settings: dict,
    nest: Nest,
):
    screen.fill((18, 18, 18))

    # pheromones (alpha grid) – can be toggled off for performance
    if DRAW_PHEROMONES:
        pher_surface = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        for r in range(pheromone.rows):
            for c in range(pheromone.cols):
                f = pheromone.food_at_rc(r, c)
                n = pheromone.nest_at_rc(r, c)
                d = pheromone.danger_at_rc(r, c)
                if f > 0.4:
                    alpha = clamp(f * 5, 5, 80)
                    pygame.draw.rect(
                        pher_surface,
                        (50, 140, 255, alpha),
                        pygame.Rect(c * PHEROMONE_CELL, r * PHEROMONE_CELL, PHEROMONE_CELL, PHEROMONE_CELL),
                    )
                if n > 0.4:
                    alpha = clamp(n * 5, 5, 80)
                    pygame.draw.rect(
                        pher_surface,
                        (255, 180, 60, alpha),
                        pygame.Rect(c * PHEROMONE_CELL, r * PHEROMONE_CELL, PHEROMONE_CELL, PHEROMONE_CELL),
                    )
                if d > 0.2:
                    alpha = clamp(d * 10, 10, 140)
                    pygame.draw.rect(
                        pher_surface,
                        (220, 60, 80, alpha),
                        pygame.Rect(c * PHEROMONE_CELL, r * PHEROMONE_CELL, PHEROMONE_CELL, PHEROMONE_CELL),
                    )
        screen.blit(pher_surface, (0, 0))

    for obs in obstacles:
        pygame.draw.rect(screen, (80, 80, 90), obs.rect)

    for pile in food:
        if pile.active:
            pygame.draw.circle(screen, (40, 200, 60), pile.pos, pile.radius)

    for enemy in enemies:
        if not enemy.alive:
            continue
        pygame.draw.circle(screen, (200, 60, 60), enemy.pos, 8)

    pygame.draw.circle(screen, (220, 220, 200), NEST_POSITION, NEST_RADIUS)

    for ant in ants:
        if not ant.alive:
            continue
        color = (120, 240, 120) if ant.carrying else (200, 200, 200)
        pygame.draw.circle(screen, color, ant.pos, ANT_RADIUS)

    # HUD text
    alive_ants = [a for a in ants if a.alive]
    fleeing_count = sum(1 for a in alive_ants if getattr(a, "state", None) == AntState.FLEEING)

    text = font.render(
        f"ticks {ticks}  ants {len(alive_ants)}  fleeing {fleeing_count}  food {nest.food_stock}",
        True,
        (230, 230, 230),
    )
    screen.blit(text, (10, 10))

    text2 = font.render(
        f"F{settings['food_piles']} O{settings['obstacles']} E{settings['enemy_count']}  "
        f"Bth{settings['birth_threshold']} Bb{settings['birth_batch']}  "
        f"1/2 ants  3/4 enemies  5/6 food  7/8 obstacles  R restart",
        True,
        (200, 200, 200),
    )
    screen.blit(text2, (10, 30))

    # restart button (top-right)
    label = "Restart (R)"
    label_surf = font.render(label, True, (10, 10, 10))
    padding = 6
    restart_rect = label_surf.get_rect()
    restart_rect.top = 8
    restart_rect.right = WIDTH - 10
    button_rect = restart_rect.inflate(padding * 2, padding * 2)
    pygame.draw.rect(screen, (230, 230, 230), button_rect, border_radius=6)
    screen.blit(label_surf, restart_rect.move(padding - 1, 0))

    pygame.display.flip()


def _build_enemy_grid(enemies: List[Enemy], cell_size: int) -> dict:
    grid: dict[tuple[int, int], list[Enemy]] = {}
    for e in enemies:
        if not e.alive:
            continue
        cx = int(e.pos.x // cell_size)
        cy = int(e.pos.y // cell_size)
        grid.setdefault((cx, cy), []).append(e)
    return grid


def _nearby_enemies(pos: Vec2, grid: dict, cell_size: int) -> List[Enemy]:
    cx = int(pos.x // cell_size)
    cy = int(pos.y // cell_size)
    result: List[Enemy] = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cell = (cx + dx, cy + dy)
            if cell in grid:
                result.extend(grid[cell])
    return result


def main():
    global WIDTH, HEIGHT  # allow resize handler to update module-level size

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
    pygame.display.set_caption("Smart Colony - Ant Colony Optimization")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)

    # simulation settings that can be tweaked at runtime
    settings = {
        "ant_count": ANT_COUNT,
        "enemy_count": ENEMIES,
        "food_piles": FOOD_PILES,
        "obstacles": OBSTACLES,
        # reproduce after 5 food deliveries by default, in small batches
        "birth_threshold": 5,   # food units needed to spawn new ants
        "birth_batch": 20,       # how many new ants per reproduction event
    }

    nest = Nest()

    def clear_sim_cache():
        """Reset global randomness and colony counters at startup/restart."""
        global RNG
        RNG = random.Random()  # new fresh RNG so runs do not share history
        nest.reset()

    def init_sim_world():
        global NEST_POSITION
        NEST_POSITION = (WIDTH // 2, HEIGHT // 2)

        # start from a completely fresh state each time
        clear_sim_cache()

        pher = PheromoneGrid(WIDTH, HEIGHT, PHEROMONE_CELL)
        # prime nest pheromone directly at nest position
        pher.deposit(Vec2(*NEST_POSITION), 8.0, to_food=False)

        food_list = spawn_food(settings["food_piles"])
        obstacles_list = spawn_obstacles(settings["obstacles"])
        enemies_list = spawn_enemies(settings["enemy_count"])
        ants_list = init_ants(settings["ant_count"])
        return pher, food_list, obstacles_list, enemies_list, ants_list

    pheromone, food, obstacles, enemies, ants = init_sim_world()

    running = True
    ticks = 0
    while running:
        ticks += 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                # resize window and recreate world with same settings
                WIDTH, HEIGHT = max(640, event.w), max(480, event.h)
                screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
                pheromone, food, obstacles, enemies, ants = init_sim_world()
                ticks = 0
            elif event.type == pygame.KEYDOWN:
                # tweak parameters with number keys
                if event.key == pygame.K_1:
                    settings["ant_count"] = max(10, settings["ant_count"] - 10)
                elif event.key == pygame.K_2:
                    settings["ant_count"] += 10
                elif event.key == pygame.K_3:
                    settings["enemy_count"] = max(0, settings["enemy_count"] - 1)
                elif event.key == pygame.K_4:
                    settings["enemy_count"] += 1
                elif event.key == pygame.K_5:
                    settings["food_piles"] = max(1, settings["food_piles"] - 1)
                elif event.key == pygame.K_6:
                    settings["food_piles"] += 1
                elif event.key == pygame.K_7:
                    settings["obstacles"] = max(0, settings["obstacles"] - 1)
                elif event.key == pygame.K_8:
                    settings["obstacles"] += 1
                elif event.key == pygame.K_r:
                    clear_sim_cache()
                    pheromone, food, obstacles, enemies, ants = init_sim_world()
                    ticks = 0
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                # mouse click on restart button
                mx, my = event.pos
                # match button_rect from draw_world
                label = "Restart (R)"
                label_surf = font.render(label, True, (10, 10, 10))
                padding = 6
                restart_rect = label_surf.get_rect()
                restart_rect.top = 8
                restart_rect.right = WIDTH - 10
                button_rect = restart_rect.inflate(padding * 2, padding * 2)
                if button_rect.collidepoint(mx, my):
                    clear_sim_cache()
                    pheromone, food, obstacles, enemies, ants = init_sim_world()
                    ticks = 0

        # precompute nest vector once per frame for all ants
        nest_vec = Vec2(*NEST_POSITION)

        # build a coarse spatial grid for enemies so each ant only checks nearby ones
        enemy_grid = {}
        enemy_cell_size = max(COMBAT_RADIUS * 2, 16)
        if ENABLE_ENEMIES and enemies:
            enemy_grid = _build_enemy_grid(enemies, enemy_cell_size)

        # FASE 1: Decisão das formigas (estados, ângulos, interações)
        for ant in ants:
            if enemy_grid:
                local_enemies = _nearby_enemies(ant.pos, enemy_grid, enemy_cell_size)
            else:
                local_enemies = enemies
            delivered = ant.update(pheromone, food, nest_vec, obstacles, local_enemies)
            if delivered:
                nest.register_delivery(1, current_tick=ticks)

        # FASE 2: Movimento físico (kernel Cython se disponível)
        if USE_CYTHON_KERNEL and HAVE_CYTHON_WRAPPER:
            cython_step_from_ants(ants, obstacles, nest_vec)
            # checar colisões com inimigos após movimento do kernel
            for ant in ants:
                if not ant.alive:
                    continue
                if enemy_grid:
                    local_enemies = _nearby_enemies(ant.pos, enemy_grid, enemy_cell_size)
                else:
                    local_enemies = enemies
                for enemy in local_enemies:
                    if not enemy.alive:
                        continue
                    if ant.pos.distance_to(enemy.pos) < ANT_RADIUS + 6:
                        ant.alive = False
                        break

        # simple regeneration for large food piles
        for pile in food:
            pile.regen_step()

        # colony reproduction: convert stored food into new ants
        while nest.food_stock >= settings["birth_threshold"]:
            nest.food_stock -= settings["birth_threshold"]
            spawn_new_ants(ants, settings["birth_batch"])

        # hunger dynamics: if food stayed at zero for a long time, kill a few ants
        nest.apply_hunger(ants, current_tick=ticks)

        # enemies move
        if ENABLE_ENEMIES:
            for enemy in enemies:
                enemy.update(obstacles)

            # cluster defense: ants can kill enemies when in large groups
            if ENABLE_CLUSTER_DEFENSE:
                cluster_radius = 40.0
                cluster_threshold = 10
                alive_ants = [a for a in ants if a.alive]
                for enemy in enemies:
                    if not enemy.alive:
                        continue
                    count = 0
                    for a in alive_ants:
                        if a.pos.distance_to(enemy.pos) <= cluster_radius:
                            count += 1
                            if count >= cluster_threshold:
                                enemy.alive = False
                                # sacrifice up to 3 nearby ants
                                sacrificed = 0
                                for victim in alive_ants:
                                    if victim.alive and victim.pos.distance_to(enemy.pos) <= cluster_radius:
                                        victim.alive = False
                                        sacrificed += 1
                                        if sacrificed >= 3:
                                            break
                                break

        # pheromone field update can be decimated for performance
        if ticks % PHEROMONE_UPDATE_INTERVAL == 0:
            pheromone.evaporate_and_diffuse()

        draw_world(screen, ants, food, obstacles, enemies, pheromone, font, ticks, settings, nest)
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()

