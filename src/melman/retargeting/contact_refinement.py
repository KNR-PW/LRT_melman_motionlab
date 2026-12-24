"""Alternate discrete contact selection with continuous, bounded trajectory solves."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from melman.pose.skeleton.melman_mapping import get_foot_contact_points
from melman.retargeting.collision_cost import check_collisions
from melman.retargeting.trajectory_cost import TrajectoryCost
from melman.retargeting.trajectory_optimizer import TrajectoryOptimizer
from melman.robot.floating_base import load_floating_model
from melman.stability.analyze_trajectory import analyze_trajectory
from melman.stability.static_stability import DEFAULT_TOLERANCE, compute_center_of_mass, compute_support_mask, evaluate_support

MIN_RETAINED_CONFIDENCE = 0.2


@dataclass(frozen=True)
class RefinementParams:
    rounds: int = 3
    iterations: int = 25
    on_threshold: float = 0.003
    off_threshold: float = 0.007
    support_sigma: float = 0.005

    def __post_init__(self):
        for value in (self.rounds, self.iterations):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError("Rounds and iterations must be positive integers")
        if not (0 <= self.on_threshold <= self.off_threshold < np.inf):
            raise ValueError("Expected finite 0 <= on_threshold <= off_threshold")
        if not 0 < self.support_sigma < np.inf:
            raise ValueError("support_sigma must be finite and positive")


def refine_support_masks(heights: np.ndarray, previous: np.ndarray, foot_contact: np.ndarray, contact_weights: np.ndarray, params: RefinementParams) -> np.ndarray:
    """Hysteresis across optimization rounds, separately for each source frame."""
    n = len(heights)
    if heights.shape != (n, 2, 4) or previous.shape != heights.shape or previous.dtype != np.bool_:
        raise ValueError("Expected heights and boolean previous masks of shape (N, 2, 4)")
    if foot_contact.shape != (n, 2) or foot_contact.dtype != np.bool_ or contact_weights.shape != (n, 2):
        raise ValueError("Expected foot_contact and contact_weights of shape (N, 2)")
    if not np.all((contact_weights >= 0) & (contact_weights <= 1)):
        raise ValueError("Invalid contact weights")

    # A raw contact may start support. During a transition, only a previous
    # contact with some remaining confidence can persist. Flight overrides both.
    threshold = np.where(previous, params.off_threshold, params.on_threshold)
    credible = foot_contact[:, :, None] | (previous & (contact_weights[:, :, None] > MIN_RETAINED_CONFIDENCE))
    valid = np.isfinite(heights).all(axis=(1, 2)) & foot_contact.any(axis=1)
    valid &= heights.min(axis=(1, 2)) >= -DEFAULT_TOLERANCE
    return valid[:, None, None] & credible & (np.abs(heights) <= threshold)


def compute_support_weights(heights: np.ndarray, masks: np.ndarray, contact_weights: np.ndarray, sigma: float = 0.005) -> np.ndarray:
    """Weights are frozen for one complete line-search optimizer run."""
    if not 0 < sigma < np.inf:
        raise ValueError("sigma must be finite and positive")
    if heights.shape != (len(heights), 2, 4) or masks.shape != heights.shape or masks.dtype != np.bool_:
        raise ValueError("Expected heights and boolean masks of shape (N, 2, 4)")
    if contact_weights.shape != heights.shape[:2] or not np.all((contact_weights >= 0) & (contact_weights <= 1)):
        raise ValueError("Invalid contact weights")
    if not np.isfinite(heights[masks]).all():
        raise ValueError("Non-finite height on a selected corner")
    z = np.where(masks, heights, 0.0)
    return masks * contact_weights[:, :, None] * np.exp(-0.5 * (z / sigma) ** 2)


def compute_contact_changes(previous: np.ndarray, current: np.ndarray) -> dict:
    changed = previous != current
    return dict(changed_frames=int(changed.any(axis=(1, 2)).sum()), added=int((changed & current).sum()), removed=int((changed & previous).sum()))


def _geometry(data: dict, objective: TrajectoryCost) -> tuple[np.ndarray, np.ndarray]:
    kin = objective.cost.kin
    corners = np.full((len(objective.valid), 2, 4, 3), np.nan)
    com = np.full((len(objective.valid), 3), np.nan)
    for i in np.flatnonzero(objective.valid):
        kin.forward_kinematics(data["q_ref"][i])
        rotation = objective.frames[i]["rotation"]
        base = data["base_position"][i]
        corners[i] = get_foot_contact_points(kin) @ rotation.T + base
        com[i] = rotation @ compute_center_of_mass(kin.model, kin.data) + base
    return corners, com


def compute_contact_heights(data: dict, objective: TrajectoryCost) -> np.ndarray:
    return _geometry(data, objective)[0][:, :, :, 2]


def _diagnostics(data: dict, objective: TrajectoryCost, corners: np.ndarray, com: np.ndarray) -> dict:
    """Evaluate every round with the same geometric floor tolerance as the viewer."""
    actual = np.zeros_like(data["stability_support_masks"])
    margins = np.full(len(actual), np.nan)
    excessive = 0
    for i in np.flatnonzero(objective.valid):
        actual[i] = compute_support_mask(corners[i])
        state = evaluate_support(com[i], corners[i], actual[i], data["foot_contact"][i], DEFAULT_TOLERANCE)
        if state["status"] in ("INSIDE", "OUTSIDE"):
            margins[i] = state["stability_margin"]
        excessive += int(state["status"] == "EXCESSIVE_PENETRATION")

    selected = data["stability_support_masks"] & objective.valid[:, None, None]
    lost = selected & ~actual
    missing_feet = (selected.any(axis=2) & ~actual.any(axis=2)).any(axis=1)
    measurable = np.isfinite(margins)
    # Use a fixed reference across rounds. Missing expected support receives a
    # one-reference-height deficit so dropping a foot cannot erase its error.
    weights = data["stability_weights"][objective.valid]
    deficit = np.where(measurable, np.maximum(objective.cost.stability_margin - margins, 0), objective.cost.robot_reference_height)
    mean_deficit = float(weights @ deficit[objective.valid] / max(float(weights.sum()), 1e-12))
    return dict(inside=int((margins >= 0).sum()), outside=int((margins < 0).sum()), excessive=excessive,
                selected_frames=int(selected.any(axis=(1, 2)).sum()), selected_corners=int(selected.sum()),
                unassessable=int((~measurable & objective.valid).sum()),
                lost_corner_frames=int(lost.any(axis=(1, 2)).sum()), lost_foot_frames=int(missing_feet.sum()),
                lost_corners=int(lost.sum()), validation_deficit_mm=1000 * mean_deficit)


def refine_contacts(data: dict, objective: TrajectoryCost, params: RefinementParams = RefinementParams(), save_round=None) -> tuple[dict, list[dict]]:
    """Refine a completed initial pass. Keep the best independently evaluated round."""
    if objective.frames is None:
        raise ValueError("Refinement requires prepared spatial targets")
    current = data
    corners, com = _geometry(current, objective)
    previous = current["stability_support_masks"]
    params_dynamic = objective.dynamic.params if objective.dynamic else None
    model = load_floating_model(objective.cost.kin.mj_model_path) if params_dynamic else None
    reference = None

    def diagnostics():
        nonlocal reference
        report = _diagnostics(current, objective, corners, com)
        if objective.cost.collision is not None:
            report.update(check_collisions(objective.cost.kin.mj_model_path, current))
        if params_dynamic:
            r = analyze_trajectory(model, current, dynamic=True, window_length=params_dynamic.window_length)
            if reference is None:
                reference = r
            # Keep the original denominator. Losing an assessable frame must not erase a violation.
            support = reference["dynamic_assessable"]
            flight = reference["flight_assessable"]
            deficit = np.maximum(0, objective.cost.stability_margin - r["dynamic_margin"])
            deficit = np.nan_to_num(deficit, nan=objective.cost.robot_reference_height)
            error = np.nan_to_num(r["flight_force_error"], nan=objective.dynamic.weight)
            score = params_dynamic.dynamic_scale * np.sum((deficit[support] / objective.dynamic.height)**2)
            score += params_dynamic.flight_scale * np.sum((error[flight] / objective.dynamic.weight)**2)
            report.update(dynamic_score=float(score), dynamic_inside=int((r["dynamic_margin"] >= 0).sum()),
                          dynamic_frames=int(r["dynamic_assessable"].sum()), lost_dynamic=int((support & ~r["dynamic_assessable"]).sum()))
        return report

    history = [dict(round=0, **diagnostics())]
    best = current
    best_index = 0

    def rank(row):
        # Compare actual support, not objective values from different frozen masks.
        return row.get("collision_samples", 0), row["excessive"], row["lost_foot_frames"], row["lost_corner_frames"], row.get("dynamic_score", 0), row["validation_deficit_mm"]

    masks = refine_support_masks(corners[..., 2], previous, data["foot_contact"], data["contact_weights"], params)
    seen = set()
    for iteration in range(1, params.rounds + 1):
        seen.add(masks.tobytes())
        support = compute_support_weights(corners[..., 2], masks, data["contact_weights"], params.support_sigma)
        frames = [None if frame is None else dict(frame, support_mask=masks[i] if masks[i].any() else None, support_weights=support[i] if masks[i].any() else None)
                  for i, frame in enumerate(objective.frames)]
        frozen = TrajectoryCost(objective.cost, data["timestamps_ms"], frames, current, params_dynamic)
        start = perf_counter()
        Q, result = TrajectoryOptimizer(frozen, params.iterations).optimize(frozen.dynamic.initial if frozen.dynamic else current["q_ref"])
        if not result.success and result.status != 1:
            raise RuntimeError(f"L-BFGS-B failed during refinement round {iteration}: {result.message}")
        current = frozen.rebuild_trajectory(current, Q)
        final_cost = float(current["cost"][frozen.valid].sum())
        if final_cost > result.initial_cost + 1e-9 * max(1.0, abs(result.initial_cost)):
            raise RuntimeError("Frozen objective increased during contact refinement")
        current.update(stability_support_masks=masks, support_weights=support, refinement_round=np.asarray(iteration),
                       preservation_scale=np.asarray(objective.cost.preservation_scale), preservation_tolerance=np.asarray(objective.cost.preservation_tolerance),
                       optimization_converged=np.asarray(result.success), optimization_iterations=np.asarray(result.nit),
                       optimization_evaluations=np.asarray(result.nfev), optimization_message=np.asarray(result.message),
                       optimization_initial_cost=np.asarray(result.initial_cost), optimization_final_cost=np.asarray(final_cost))
        corners, com = _geometry(current, frozen)
        next_masks = refine_support_masks(corners[..., 2], masks, data["foot_contact"], data["contact_weights"], params)
        changes = compute_contact_changes(masks, next_masks)
        reason = ""
        if not changes["changed_frames"]:
            reason = "unchanged"
        elif next_masks.tobytes() in seen:
            reason = "cycle"
        elif iteration == params.rounds:
            reason = "limit"
        row = dict(round=iteration, **diagnostics(), **changes, stop=reason,
                   initial_cost=result.initial_cost, final_cost=final_cost, iterations=result.nit, evaluations=result.nfev,
                   converged=bool(result.success), seconds=perf_counter() - start)
        history.append(row)
        if save_round is not None:
            save_round(current, row)
        if rank(row) < rank(history[best_index]):
            best, best_index = current, iteration
        if reason:
            break
        masks = next_masks

    return {**best, "refinement_round": np.asarray(best_index), "refinement_rounds_run": np.asarray(len(history) - 1),
            "refinement_stop": np.asarray(history[-1]["stop"]), "contact_on_threshold": np.asarray(params.on_threshold),
            "contact_off_threshold": np.asarray(params.off_threshold), "support_sigma": np.asarray(params.support_sigma)}, history
