#include <math.h>
#include <stddef.h>

// C version of evaporation + simple 4-neighbour diffusion
// Arrays are flat, row-major, length = rows * cols.

void evap_diffuse(
    float *to_food,
    float *to_nest,
    float *danger,
    int rows,
    int cols,
    float evap,
    float diffuse
) {
    int r, c;
    int size = rows * cols;

    // Evaporation
    for (r = 0; r < size; ++r) {
        to_food[r] *= evap;
        to_nest[r] *= evap;
        danger[r] *= (evap - 0.01f);  // slightly faster decay for danger
    }

    // Diffusion (food, nest, danger sequentially)
    for (int pass = 0; pass < 3; ++pass) {
        float *grid = (pass == 0) ? to_food : (pass == 1 ? to_nest : danger);
        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                int idx = r * cols + c;
                float v = grid[idx] * diffuse;
                if (v <= 0.01f)
                    continue;
                float share = v * 0.25f;

                // up
                if (r > 0) {
                    grid[(r - 1) * cols + c] += share;
                }
                // down
                if (r + 1 < rows) {
                    grid[(r + 1) * cols + c] += share;
                }
                // left
                if (c > 0) {
                    grid[r * cols + (c - 1)] += share;
                }
                // right
                if (c + 1 < cols) {
                    grid[r * cols + (c + 1)] += share;
                }

                grid[idx] -= v;
            }
        }
    }
}


