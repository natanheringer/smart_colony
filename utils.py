import math

import pygame

from config import WIDTH, HEIGHT, RNG

Vec2 = pygame.math.Vector2


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def random_point(margin: int = 20) -> Vec2:
    return Vec2(RNG.uniform(margin, WIDTH - margin), RNG.uniform(margin, HEIGHT - margin))


def jitter_angle(angle: float, magnitude: float) -> float:
    return angle + RNG.uniform(-magnitude, magnitude)


