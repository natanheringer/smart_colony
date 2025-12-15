import math
import random

# --- Global simulation configuration (shared across modules) ---------------

WIDTH, HEIGHT = 1280, 800
FPS = 60

ANT_COUNT = 90
ANT_SPEED = 1.6
ANT_TURN = math.radians(24)
ANT_RADIUS = 4
ANT_MAX_ENERGY = 2000  # frames until exhaustion without returning

# Pheromone behaviour
PHEROMONE_EVAP = 0.997
PHEROMONE_DIFFUSE = 0.12
PHEROMONE_DROP = 1.5
PHEROMONE_CELL = 12

# ACO Algorithm Parameters (classical Ant Colony Optimization)
ACO_ALPHA = 1.0      # pheromone importance (τ^α)
ACO_BETA = 2.0       # visibility importance (η^β) - higher = prefer closer food
ACO_Q = 100.0        # pheromone deposit constant (amount deposited)
ACO_RHO = 0.1        # evaporation rate (1 - PHEROMONE_EVAP)

# World layout
FOOD_PILES = 20
FOOD_AMOUNT_RANGE = (120, 260)
OBSTACLES = 5

# Enemies
ENEMIES = 20
ENEMY_SPEED = 1.8
ENEMY_DAMAGE = 999

# Colony dynamics & combat
MAX_ANTS = 320
REPRODUCTION_THRESHOLD = 20  # food units per new ant
COMBAT_RADIUS = 12
ANT_SWARM_KILL_COUNT = 100

NEST_RADIUS = 24
NEST_POSITION = (WIDTH // 2, HEIGHT // 2)

# Hunger dynamics (nest-level)
HUNGER_GRACE_TICKS = 2000      # ticks after food hits zero before hunger starts
HUNGER_KILL_INTERVAL = 20     # how often (in ticks) hunger can kill ants
HUNGER_KILL_FRACTION = 0.02    # fraction of ants killed each hunger event

# Performance / feature toggles
DRAW_PHEROMONES = True
PHEROMONE_UPDATE_INTERVAL = 2   # only update pheromones every N ticks
ENABLE_CLUSTER_DEFENSE = True
ENABLE_ENEMIES = True
# Kernel Cython para otimização de movimento físico
USE_CYTHON_KERNEL = True

# Base RNG used throughout the sim (can be reseeded/reset by main loop)
RNG = random.Random(2)


