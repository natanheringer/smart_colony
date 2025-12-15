import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List

import pygame

from config import (
    ACO_ALPHA,
    ACO_BETA,
    ACO_Q,
    ANT_MAX_ENERGY,
    ANT_RADIUS,
    ANT_SPEED,
    COMBAT_RADIUS,
    ENEMIES,
    ENEMY_SPEED,
    FOOD_AMOUNT_RANGE,
    FOOD_PILES,
    HUNGER_GRACE_TICKS,
    HUNGER_KILL_FRACTION,
    HUNGER_KILL_INTERVAL,
    NEST_POSITION,
    NEST_RADIUS,
    OBSTACLES,
    PHEROMONE_CELL,
    PHEROMONE_DROP,
    RNG,
    USE_CYTHON_KERNEL,
    WIDTH,
)
from pheromones import PheromoneGrid
from utils import Vec2, clamp, jitter_angle, random_point

# Global counter for unique food pile IDs
_food_id_counter = 0


def _get_next_food_id() -> int:
    global _food_id_counter
    _food_id_counter += 1
    return _food_id_counter


@dataclass
class FoodPile:
    pos: Vec2
    amount: int
    radius: int = 8
    # kind: "small" food is quick to deplete; "large" can regenerate slowly
    kind: str = "small"
    max_amount: int | None = None
    food_id: int = field(default_factory=_get_next_food_id)  # unique ID for ACO tracking

    def take(self) -> bool:
        if self.amount > 0:
            self.amount -= 1
            return True
        return False

    @property
    def active(self) -> bool:
        return self.amount > 0

    def regen_step(self):
        """Very cheap regeneration for large food piles."""
        if self.kind != "large":
            return
        if self.max_amount is None or self.amount >= self.max_amount:
            return
        # small random chance each frame to grow by 1 unit
        if RNG.random() < 0.002:
            self.amount += 1


@dataclass
class Obstacle:
    rect: pygame.Rect


@dataclass
class Nest:
    """Simple nest state: currently tracks only accumulated food stock.

    Position and radius are still defined in config so drawing and geometry
    remain cheap; this object focuses on colony-level resources.
    """

    food_stock: int = 0
    # tick at which hunger started (when food hit zero), None if not hungry
    hunger_start_tick: int | None = None

    def register_delivery(self, amount: int = 1, current_tick: int | None = None) -> None:
        self.food_stock += amount
        # any delivery resets hunger countdown
        if current_tick is not None:
            self.hunger_start_tick = None

    def reset(self) -> None:
        self.food_stock = 0
        self.hunger_start_tick = None

    def apply_hunger(self, ants: List["Ant"], current_tick: int) -> int:
        """Kill a small fraction of ants when food has been zero for long enough.

        Returns how many ants were killed this call (for metrics, if desired).
        """
        if self.food_stock > 0:
            # not hungry; ensure timer cleared
            self.hunger_start_tick = None
            return 0

        if self.hunger_start_tick is None:
            # food just hit zero
            self.hunger_start_tick = current_tick
            return 0

        hungry_for = current_tick - self.hunger_start_tick
        if hungry_for < HUNGER_GRACE_TICKS:
            return 0

        # only act on discrete intervals to avoid killing too aggressively
        if hungry_for % HUNGER_KILL_INTERVAL != 0:
            return 0

        # kill up to a fraction of currently alive ants (prioritise non‑carrying workers)
        alive_ants = [a for a in ants if a.alive]
        if not alive_ants:
            return 0

        target_kills = max(1, int(len(alive_ants) * HUNGER_KILL_FRACTION))
        killed = 0

        # first pass: non‑carrying ants
        for ant in alive_ants:
            if killed >= target_kills:
                break
            if not ant.carrying:
                ant.alive = False
                killed += 1

        # second pass: if still below target, allow killing any remaining alive ant
        if killed < target_kills:
            for ant in alive_ants:
                if killed >= target_kills:
                    break
                if ant.alive:
                    ant.alive = False
                    killed += 1

        return killed


class AntState(Enum):
    SEARCHING = auto()
    RETURNING = auto()
    FLEEING = auto()
    IDLE = auto()


@dataclass
class Enemy:
    pos: Vec2
    direction: float
    alive: bool = True

    def update(self, obstacles: List["Obstacle"]):
        if not self.alive:
            return

        heading = Vec2(math.cos(self.direction), math.sin(self.direction))
        new_pos = self.pos + heading * ENEMY_SPEED

        # bounce on window bounds
        if new_pos.x < 10 or new_pos.x > WIDTH - 10:
            self.direction = math.pi - self.direction
            new_pos.x = clamp(new_pos.x, 10, WIDTH - 10)
        if new_pos.y < 10 or new_pos.y > WIDTH - 10:
            self.direction = -self.direction
            new_pos.y = clamp(new_pos.y, 10, WIDTH - 10)

        # avoid obstacles (simple bounce)
        blocked = False
        for obs in obstacles:
            if obs.rect.collidepoint(new_pos.x, new_pos.y):
                self.direction = jitter_angle(self.direction + math.pi, math.radians(20))
                blocked = True
                break

        if not blocked:
            self.pos = new_pos

        self.direction = jitter_angle(self.direction, math.radians(8))


@dataclass
class Ant:
    pos: Vec2
    angle: float
    carrying: bool = False
    energy: int = ANT_MAX_ENERGY
    alive: bool = True
    path_trace: List[Vec2] = field(default_factory=list)  # full path from nest to food and back
    visited_food_ids: set = field(default_factory=set)  # IDs of food piles already visited (ACO: visit each city once)
    border_cooldown: int = 0
    age: int = 0
    panic: float = 0.0
    state: AntState = AntState.SEARCHING

    def update(
        self,
        pheromone: PheromoneGrid,
        food_piles: List[FoodPile],
        nest_pos: Vec2,
        obstacles: List[Obstacle],
        enemies: List[Enemy],
    ) -> bool:
        """Update ant; return True if it has just delivered food to the nest."""
        if not self.alive:
            return False

        self.age += 1
        self.energy -= 1
        if self.energy <= 0:
            # when totally exhausted, the ant dies naturally
            self.alive = False
            return False

        # strong escape-from-border mode: for a short period after touching the wall,
        # ignore pheromones and walk straight toward the nest so we don't oscillate there.
        # Quando USE_CYTHON_KERNEL=True, só atualizamos o ângulo; movimento é feito pelo kernel.
        if self.border_cooldown > 0:
            self.border_cooldown -= 1
            vec_to_nest = nest_pos - self.pos
            if vec_to_nest.length_squared() > 0:
                direction = vec_to_nest.normalize()
                self.angle = math.atan2(direction.y, direction.x)

            if not USE_CYTHON_KERNEL:
                # movimento físico em Python (fallback)
                if vec_to_nest.length_squared() > 0:
                    max_step = ANT_SPEED * 100.0
                    step_len = min(max_step, vec_to_nest.length())
                    new_pos = self.pos + direction * step_len
                else:
                    new_pos = Vec2(self.pos)

                # reuse obstacle avoidance and clamping
                for obs in obstacles:
                    if obs.rect.collidepoint(new_pos.x, new_pos.y):
                        center = Vec2(obs.rect.centerx, obs.rect.centery)
                        away = self.pos - center
                        if away.length_squared() > 0:
                            base_angle = math.atan2(away.y, away.x)
                            self.angle = base_angle
                            heading = Vec2(math.cos(self.angle), math.sin(self.angle))
                            new_pos = self.pos + heading * ANT_SPEED
                        break

                new_pos.x = clamp(new_pos.x, ANT_RADIUS, WIDTH - ANT_RADIUS)
                new_pos.y = clamp(new_pos.y, ANT_RADIUS, WIDTH - ANT_RADIUS)
                self.pos = new_pos

                # still vulnerable to enemies while escaping
                for enemy in enemies:
                    if not enemy.alive:
                        continue
                    if self.pos.distance_to(enemy.pos) < ANT_RADIUS + 6:
                        self.alive = False
                        return False

            return False

        # local enemy awareness: if an enemy is very close, briefly enter FLEEING mode
        danger_radius = COMBAT_RADIUS * 2.0
        in_danger = False
        for enemy in enemies:
            if not enemy.alive:
                continue
            dist = self.pos.distance_to(enemy.pos)
            if dist <= danger_radius:
                in_danger = True
                # drop a bit of danger pheromone so other ants avoid this region
                pheromone.deposit_danger(self.pos, 2.0)
                break

        if in_danger:
            # simple panic accumulator, capped at 1.0
            self.panic = min(1.0, self.panic + 0.15)
        else:
            self.panic = max(0.0, self.panic - 0.02)

        # FASE DE DECISÃO: atualizar estado e ângulo baseado em condições
        # (movimento físico será feito pelo kernel Cython se USE_CYTHON_KERNEL=True)
        if self.panic > 0.6 and not self.carrying:
            # FLEEING: bias movement strongly toward nest for a few frames
            self.state = AntState.FLEEING
            vec_to_nest = nest_pos - self.pos
            if vec_to_nest.length_squared() > 0:
                base_angle = math.atan2(vec_to_nest.y, vec_to_nest.x)
                self.angle = jitter_angle(base_angle, math.radians(12))
        elif self.carrying:
            # STATE 1: HAS FOOD → go directly toward nest (simple homing)
            self.state = AntState.RETURNING
            vec_to_nest = nest_pos - self.pos
            if vec_to_nest.length_squared() > 0:
                base_angle = math.atan2(vec_to_nest.y, vec_to_nest.x)
                # small noise so paths are not perfectly straight
                self.angle = jitter_angle(base_angle, math.radians(10))
        elif not self.carrying and not self.path_trace:
            # Start tracking path when leaving nest (for ACO path deposition)
            if self.pos.distance_to(nest_pos) < NEST_RADIUS * 1.5:
                self.path_trace = [Vec2(nest_pos.x, nest_pos.y), Vec2(self.pos.x, self.pos.y)]
        else:
            self.state = AntState.SEARCHING
            # Continue tracking path when searching (if started)
            if self.path_trace and len(self.path_trace) < 100:  # limit path length
                self.path_trace.append(Vec2(self.pos.x, self.pos.y))
            
            # STATE 2: NO FOOD → ACO decision: choose direction based on pheromone and visibility
            # Classical ACO formula: P(i,j) = [τ(i,j)]^α * [η(i,j)]^β / Σ
            
            # Find unvisited food piles (ACO principle 1: visit each city exactly once)
            unvisited_food = [
                f for f in food_piles
                if f.active and f.food_id not in self.visited_food_ids
            ]
            
            # Sample candidate directions (more samples for better exploration)
            candidate_angles = []
            candidate_scores = []
            
            for offset in (-1.2, -0.6, 0, 0.6, 1.2):
                a = jitter_angle(self.angle + offset, math.radians(15))
                direction = Vec2(math.cos(a), math.sin(a))
                sample_pos = self.pos + direction * (PHEROMONE_CELL * 1.2)
                
                # τ(i,j): pheromone intensity at this direction
                tau = pheromone.sample(sample_pos, to_food=True)
                tau = max(0.01, tau)  # avoid zero
                
                # η(i,j): visibility = 1/distance to nearest unvisited food (ACO principle 2)
                eta = 0.0
                if unvisited_food:
                    min_dist = min(
                        sample_pos.distance_to(f.pos) for f in unvisited_food
                    )
                    eta = 1.0 / (min_dist + 1.0)  # +1 to avoid division by zero
                else:
                    # if all food visited, use distance to nest as visibility (exploration)
                    dist_to_nest = sample_pos.distance_to(nest_pos)
                    eta = 1.0 / (dist_to_nest + 1.0)
                
                # ACO probability: [τ]^α * [η]^β (ACO principle 3)
                score = (tau ** ACO_ALPHA) * (eta ** ACO_BETA)
                
                # Penalize dangerous areas
                danger_scent = pheromone.sample_danger(sample_pos)
                score *= (1.0 - danger_scent * 0.5)  # reduce score in dangerous areas
                
                candidate_angles.append(a)
                candidate_scores.append(max(0.0, score))
            
            # Roulette wheel selection based on probabilities
            total_score = sum(candidate_scores)
            if total_score > 0.001:
                # Normalize to probabilities
                probabilities = [s / total_score for s in candidate_scores]
                # Select based on probability
                rand_val = RNG.random()
                cumsum = 0.0
                selected_angle = self.angle
                for i, prob in enumerate(probabilities):
                    cumsum += prob
                    if rand_val <= cumsum:
                        selected_angle = candidate_angles[i]
                        break
                self.angle = selected_angle
            else:
                # Fallback: random exploration
                dx, dy = self.pos.x - nest_pos.x, self.pos.y - nest_pos.y
                outward_angle = math.atan2(dy, dx) if dx or dy else self.angle
                self.angle = jitter_angle(outward_angle, math.radians(45))

        # FASE DE MOVIMENTO FÍSICO: só executa se kernel Cython estiver desligado
        if not USE_CYTHON_KERNEL:
            # calcular nova posição baseada no ângulo atual
            heading = Vec2(math.cos(self.angle), math.sin(self.angle))
            speed_mult = ANT_SPEED * (1.6 if self.state == AntState.FLEEING else 1.0)
            new_pos = self.pos + heading * speed_mult

            # obstacle avoidance: push away from obstacle center instead of getting stuck
            for obs in obstacles:
                if obs.rect.collidepoint(new_pos.x, new_pos.y):
                    center = Vec2(obs.rect.centerx, obs.rect.centery)
                    away = self.pos - center
                    if away.length_squared() > 0:
                        base_angle = math.atan2(away.y, away.x)
                        self.angle = jitter_angle(base_angle, math.radians(25))
                        heading = Vec2(math.cos(self.angle), math.sin(self.angle))
                        new_pos = self.pos + heading * (ANT_SPEED * 0.8)
                    break

            # border behavior: if the NEXT step would leave the map, enable escape mode
            margin = ANT_RADIUS + 1
            will_hit_border = (
                new_pos.x <= margin
                or new_pos.x >= WIDTH - margin
                or new_pos.y <= margin
                or new_pos.y >= WIDTH - margin
            )
            if will_hit_border:
                # start escape-from-border behavior on subsequent frames
                self.border_cooldown = 20

            new_pos.x = clamp(new_pos.x, ANT_RADIUS, WIDTH - ANT_RADIUS)
            new_pos.y = clamp(new_pos.y, ANT_RADIUS, WIDTH - ANT_RADIUS)
            self.pos = new_pos

            # enemy collision (só checamos depois de mover)
            for enemy in enemies:
                if not enemy.alive:
                    continue
                if self.pos.distance_to(enemy.pos) < ANT_RADIUS + 6:
                    self.alive = False
                    return False
        else:
            # quando kernel Cython está ativo, ainda precisamos checar borda para ativar cooldown
            # (o movimento físico será feito pelo kernel)
            heading = Vec2(math.cos(self.angle), math.sin(self.angle))
            speed_mult = ANT_SPEED * (1.6 if self.state == AntState.FLEEING else 1.0)
            tentative_pos = self.pos + heading * speed_mult
            margin = ANT_RADIUS + 1
            will_hit_border = (
                tentative_pos.x <= margin
                or tentative_pos.x >= WIDTH - margin
                or tentative_pos.y <= margin
                or tentative_pos.y >= WIDTH - margin
            )
            if will_hit_border:
                self.border_cooldown = 20

        # interact with food
        if not self.carrying:
            for pile in food_piles:
                if pile.active and self.pos.distance_to(pile.pos) < pile.radius + ANT_RADIUS:
                    if pile.take():
                        self.carrying = True
                        self.energy = ANT_MAX_ENERGY
                        # Mark this food pile as visited (ACO principle 1: visit each city exactly once)
                        self.visited_food_ids.add(pile.food_id)
                        # Complete path to food (add food location to path trace)
                        if not self.path_trace:
                            # If path wasn't started, start from nest
                            self.path_trace = [Vec2(nest_pos.x, nest_pos.y)]
                        self.path_trace.append(Vec2(self.pos.x, self.pos.y))  # add food location
                        # mark the food location with strong food pheromone
                        pheromone.deposit(self.pos, PHEROMONE_DROP * 3, to_food=True)
                        break

        # return to nest
        if self.carrying and self.pos.distance_to(nest_pos) < NEST_RADIUS:
            # ACO principle 4: After completing journey, deposit pheromone on all edges traversed
            # The shorter the journey, the more pheromone deposited
            if self.path_trace:
                # Complete path: add nest position
                self.path_trace.append(Vec2(nest_pos.x, nest_pos.y))
                
                # Calculate path length (inverse for shorter = more pheromone)
                path_length = 0.0
                for i in range(len(self.path_trace) - 1):
                    path_length += self.path_trace[i].distance_to(self.path_trace[i + 1])
                
                # Deposit pheromone along entire path (ACO: Q / path_length)
                # Shorter paths get more pheromone
                if path_length > 0:
                    pheromone_amount = ACO_Q / path_length
                    # Deposit at each point in the path
                    for point in self.path_trace:
                        pheromone.deposit(point, pheromone_amount, to_food=False)
                
                # Clear path and visited cities for next journey
                self.path_trace = []
                self.visited_food_ids.clear()
            
            self.carrying = False
            self.energy = ANT_MAX_ENERGY
            return True

        # Track path when carrying food (for pheromone deposition on return)
        if self.carrying:
            # Add current position to path trace
            self.path_trace.append(Vec2(self.pos.x, self.pos.y))
            # Also drop continuous pheromone while returning (helps other ants)
            pheromone.deposit(self.pos, PHEROMONE_DROP, to_food=False)

        return False


def spawn_food(food_piles: int = FOOD_PILES) -> List[FoodPile]:
    piles: List[FoodPile] = []
    for i in range(food_piles):
        pos = random_point(margin=32)
        amount = RNG.randint(*FOOD_AMOUNT_RANGE)
        # every third pile is a "large" regenerative source
        if i % 3 == 0:
            max_amount = int(amount * 1.5)
            piles.append(FoodPile(pos=pos, amount=amount, kind="large", max_amount=max_amount))
        else:
            piles.append(FoodPile(pos=pos, amount=amount, kind="small"))
    return piles


def spawn_obstacles(count: int = OBSTACLES) -> List[Obstacle]:
    obs: List[Obstacle] = []
    for _ in range(count):
        w, h = RNG.randint(30, 120), RNG.randint(30, 100)
        x, y = RNG.randint(0, WIDTH - w), RNG.randint(0, WIDTH - h)
        rect = pygame.Rect(x, y, w, h)
        if rect.collidepoint(*NEST_POSITION):
            continue
        obs.append(Obstacle(rect))
    return obs


def spawn_enemies(count: int = ENEMIES) -> List[Enemy]:
    return [Enemy(pos=random_point(), direction=RNG.uniform(0, math.tau)) for _ in range(count)]


def init_ants(count: int) -> List[Ant]:
    ants: List[Ant] = []
    for _ in range(count):
        angle = RNG.uniform(0, math.tau)
        offset = Vec2(math.cos(angle), math.sin(angle)) * RNG.uniform(2, NEST_RADIUS / 2)
        ants.append(Ant(pos=Vec2(*NEST_POSITION) + offset, angle=angle))
    return ants


def spawn_new_ants(ants: List[Ant], count: int):
    for _ in range(count):
        angle = RNG.uniform(0, math.tau)
        offset = Vec2(math.cos(angle), math.sin(angle)) * RNG.uniform(2, NEST_RADIUS / 2)
        ants.append(Ant(pos=Vec2(*NEST_POSITION) + offset, angle=angle))


