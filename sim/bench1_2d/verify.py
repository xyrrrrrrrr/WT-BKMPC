"""Independently verify the pendulum preflight and frozen benchmark artifacts."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "sim/results/pendulum_preflight"


def observable(state, dictionary):
    angle, velocity = np.asarray(state)[..., 0], np.asarray(state)[..., 1]
    columns = [angle, velocity, np.sin(angle), np.cos(angle) - 1]
    if dictionary in ("omega_cos", "both"):
        columns.append(velocity * np.cos(angle))
    if dictionary in ("theta_omega", "both"):
        columns.append(angle * velocity)
    return np.stack(columns, axis=-1)


def integrate(state, torque, dt, damping):
    """Reconstruct RK4 independently from its four stage arrays."""
    state = np.asarray(state)
    stages = []
    for previous, factor in ((None, 0), (0, .5), (1, .5), (2, 1)):
        stage_state = state if previous is None else state + dt * factor * stages[previous]
        stages.append(np.stack((stage_state[..., 1],
                                9.81 * np.sin(stage_state[..., 0])
                                - damping * stage_state[..., 1] + torque), axis=-1))
    return state + dt * (stages[0] + 2 * stages[1] + 2 * stages[2] + stages[3]) / 6


def verify():
    audit = json.loads((OUT / "audit.json").read_text(encoding="utf8"))
    counts = np.load(OUT / "identification_counts.npz", allow_pickle=False)
    designs = np.load(OUT / "identification_designs.npz", allow_pickle=False)
    atoms = np.array(audit["noise"]["atoms"])
    probabilities = np.array(audit["noise"]["probabilities"])
    direction = np.array(audit["noise"]["direction"])
    coefficient_error = eigen_error = input_error = 0.
    failed = condition_pass = 0
    for model in audit["models"]:
        samples = designs[f"theta_{model['theta_halfwidth']}"]
        phi = np.column_stack((np.ones(len(samples)), observable(samples, model["dictionary"])))
        assert np.linalg.matrix_rank(phi) == model["rank_X"] == model["h"] + 1
        assert np.isclose(np.linalg.cond(phi), model["cond_X"], atol=1e-8, rtol=0)
        condition_pass += int(model["cond_X"] < 500)
        if model["empirical"]:
            draws = counts[model["name"]]
            assert np.all(draws.sum(axis=-1) == model["M"])
            regenerated = np.random.default_rng(model["seed"]).multinomial(
                model["M"], probabilities, size=(2, len(samples)))
            assert np.array_equal(draws, regenerated)
        fits = []
        for i, torque in enumerate(audit["identification_inputs"]):
            successor = integrate(samples, torque, model["dt"], model["damping"])
            observation = observable(successor[:, None, :] + atoms[None, :, None] * direction,
                                     model["dictionary"])
            frequency = draws[i] / model["M"] if model["empirical"] else probabilities
            mean = np.sum(observation * np.asarray(frequency)[..., None], axis=-2)
            fits.append(np.linalg.lstsq(phi, mean, rcond=None)[0].T)
        a = np.array(model["A_reduced_affine"])
        b = np.array(model["B_reduced_affine"])
        coefficient_error = max(coefficient_error, float(np.max(abs(a-fits[0]))),
                                float(np.max(abs(b-(fits[1]-fits[0])))))
        valid_witnesses = 0
        for witness in model["witnesses"]:
            x = np.array(witness["physical_state"])
            z = observable(x, model["dictionary"])
            left = np.array(witness["left_eigenvector"])
            value = witness["eigenvalue"]
            er = float(np.linalg.norm(left @ a[:, 1:] - value * left))
            br = abs(float(left @ b @ np.r_[1., z]))
            eigen_error, input_error = max(eigen_error, er), max(input_error, br)
            assert np.allclose(z, witness["lifted_state"], atol=1e-13, rtol=0)
            assert abs(x[0]) < model["theta_halfwidth"] and abs(x[1]) < model["omega_halfwidth"]
            assert abs(np.linalg.norm(left)-1) < 1e-12
            assert value > 1+1e-7 and er < 1e-10 and br < 1e-10
            end = []
            for theta in (-model["theta_halfwidth"], model["theta_halfwidth"]):
                end.append(float(left @ b @ np.r_[1., observable([theta, 0.], model["dictionary"])]))
            assert end[0]*end[1] < 0
            valid_witnesses += 1
        failed += int(valid_witnesses > 0)
    assert coefficient_error < 1e-11
    assert len(audit["models"]) == audit["total_configurations"] == failed == audit["necessary_failures"]
    test = audit["rk4_input_affine_test"]
    x, dt, damping = np.array(test["state"]), test["dt"], test["damping"]
    defect = integrate(x, -4., dt, damping) + integrate(x, 4., dt, damping) - 2*integrate(x, 0., dt, damping)
    assert np.allclose(defect, audit["rk4_input_affine_defect"], atol=1e-13, rtol=0)
    with (OUT / "scan.csv").open(newline="", encoding="utf8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == failed
    assert all(row["necessary_contraction_fail"] == "True" for row in rows)
    for test in audit["lmi_tests"]:
        assert test["certificate_pass"] is False
        assert test["rho"] < 1 and test["kbar"] > 0
        assert test["status"] in ("infeasible", "infeasible_inaccurate", "solver_error")
    manifest = json.loads((OUT / "frozen_manifest.json").read_text(encoding="utf8"))["files"]
    changed = []
    for name, expected in manifest.items():
        path = ROOT / name
        if name == "sim/experiment-report.md":
            path = OUT / "previous_report.md"
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != expected:
            changed.append(name)
    assert not changed, changed
    current_report = (ROOT / "sim/experiment-report.md").read_text(encoding="utf8")
    previous_report = (OUT / "previous_report.md").read_text(encoding="utf8")
    assert previous_report in current_report
    result = dict(verification_pass=True, gate1="FAIL", configurations=failed,
                  empirical_configurations=sum(m["empirical"] for m in audit["models"]),
                  condition_number_below_500=condition_pass,
                  coefficient_max_error=coefficient_error, eigenvector_max_residual=eigen_error,
                  input_projection_max_residual=input_error, frozen_files_verified=len(manifest),
                  frozen_files_changed=changed, legacy_report_archive_verified=True,
                  numerical_witness_tolerance=1e-10,
                  tests={f"Test {i}": "NOT_RUN_GATE1_FAILED" for i in range(1, 5)})
    (OUT / "verification.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    verify()
