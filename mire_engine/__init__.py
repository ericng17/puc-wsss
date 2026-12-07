"""MIRE-Seg M0: CPU-only joint mask/presence inference."""
from .solver import (Problem, Result, Gap, solve, brute_force, class_gap,
                     region_margin, selective_mask, perturbation_bound,
                     missingness_penalty_bound, unary_from_scores, grid_edges)
