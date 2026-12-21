"""Write an affected-check plan, falling back to all ordinary tests for unknown scope."""

import argparse
import json
import os
import subprocess
from pathlib import Path

DATA = "tests/data/test_*.py"
COVARIATES = "tests/covariates/test_*.py"
MODELS = "tests/models/**/test_*.py"
ANALYSIS = "tests/analysis/test_*.py"
INFERENCE = "tests/inference/test_*.py"
SCORING = "tests/scoring/test_*.py"
COMMON = "tests/common/test_*.py"
GOLDEN = "tests/data/test_redesign_golden.py"
PERSISTENCE = "tests/integration/test_io.py"
MCMC_SMOKE = "tests/integration/test_mcmc_smoke.py"

# Select whole files when an end-to-end behavior spans several owners.
PUBLIC_MODEL = (
    "tests/test_model.py tests/test_fit.py tests/test_config.py tests/test_runtime.py "
    "tests/models/test_assembly.py tests/analysis/test_publication.py "
    "tests/analysis/test_description.py"
)
SUMMARIES = (
    "tests/analysis/test_summary.py tests/analysis/test_coefficients.py "
    "tests/analysis/test_regression_coefficients.py tests/analysis/test_traits.py "
    "tests/analysis/test_labels.py tests/analysis/test_observed.py tests/analysis/test_output.py "
    "tests/analysis/test_description.py tests/analysis/test_samples.py tests/test_model.py"
)
INFORMATION = (
    "tests/analysis/test_information*.py tests/analysis/test_reliability.py "
    "tests/analysis/test_checks.py tests/analysis/test_inputs.py tests/analysis/test_samples.py "
    "tests/analysis/test_publication.py tests/data/test_validation.py "
    f"tests/test_model.py {PERSISTENCE}"
)
RESULT_CONSUMERS = (
    f"{ANALYSIS} {PUBLIC_MODEL} {SCORING} {PERSISTENCE} tests/test_simulation.py "
    "tests/models/test_composition.py tests/data/test_design.py"
)
BINDINGS = (
    f"{COVARIATES} tests/data/test_targets.py tests/data/test_regressions.py "
    "tests/data/test_prepare.py tests/data/test_generation.py"
)
REGRESSION_CONSUMERS = f"{BINDINGS} {MODELS} {RESULT_CONSUMERS} {GOLDEN}"
MEASUREMENT_CONSUMERS = (
    f"{MODELS} {INFERENCE} {COMMON} {RESULT_CONSUMERS} {GOLDEN} "
    "tests/data/test_constraints.py tests/data/test_regressions.py "
    "tests/covariates/test_pairwise.py tests/covariates/test_spike_slab.py"
)
CONSTRUCTION = f"{MEASUREMENT_CONSUMERS} {BINDINGS}"
MODEL_RUNTIME = f"{CONSTRUCTION} {DATA} tests/test_plotting.py"
INFERENCE_CONSUMERS = (
    f"{INFERENCE} {PUBLIC_MODEL} "
    "tests/models/thurstonian/test_gtum.py tests/analysis/test_checks.py"
)
VALIDATION = f"{COMMON} {DATA} {REGRESSION_CONSUMERS}"
EXAMPLES = (
    "tests/data/test_examples.py tests/test_simulation.py tests/data/test_validation.py "
    "tests/models/test_specification.py tests/models/test_priors.py tests/scoring/test_transfer.py "
    "tests/analysis/test_coefficients.py tests/analysis/test_description.py "
    "tests/analysis/test_publication.py"
)
EXAMPLE_DATA = (
    f"{EXAMPLES} {PERSISTENCE} tests/data/test_design.py tests/models/test_assembly.py "
    "tests/test_runtime.py tests/analysis/test_samples.py tests/scoring/test_scoring.py"
)
OBSERVED = f"{SUMMARIES} tests/test_plotting.py tests/data/test_comparisons.py"

# Files with narrower or wider consumers override their directory's ordinary scope.
RULES = {
    "pyfcirt/data/examples.py": EXAMPLES,
    "pyfcirt/data/regressions.py": REGRESSION_CONSUMERS,
    "pyfcirt/data/targets.py": REGRESSION_CONSUMERS,
    "pyfcirt/models/assembly.py": CONSTRUCTION,
    "pyfcirt/models/specification.py": f"{CONSTRUCTION} {DATA}",
    "pyfcirt/models/graph.py": CONSTRUCTION,
    "pyfcirt/models/priors.py": CONSTRUCTION,
    "pyfcirt/models/population.py": CONSTRUCTION,
    "pyfcirt/config.py": CONSTRUCTION,
    "pyfcirt/analysis/samples.py": RESULT_CONSUMERS,
    "pyfcirt/analysis/inputs.py": RESULT_CONSUMERS,
    "pyfcirt/analysis/publication.py": f"{RESULT_CONSUMERS} tests/inference/test_gtum.py",
    "pyfcirt/analysis/labels.py": f"{OBSERVED} tests/analysis/test_dif.py",
    "pyfcirt/analysis/output.py": SUMMARIES,
    "pyfcirt/analysis/description.py": REGRESSION_CONSUMERS,
    "pyfcirt/analysis/dif.py": REGRESSION_CONSUMERS,
    "pyfcirt/analysis/observed.py": f"{OBSERVED} tests/analysis/test_checks.py",
    "pyfcirt/analysis/coefficients.py": f"{RESULT_CONSUMERS} {BINDINGS}",
    "pyfcirt/analysis/summary.py": f"{SUMMARIES} tests/analysis/test_checks.py",
    "pyfcirt/analysis/traits.py": REGRESSION_CONSUMERS,
    "pyfcirt/analysis/prediction.py": (
        f"{RESULT_CONSUMERS} tests/data/test_prepare.py tests/data/test_regressions.py "
        "tests/data/test_targets.py tests/data/test_comparisons.py"
    ),
    "pyfcirt/analysis/checks.py": (
        "tests/analysis/test_checks.py tests/test_plotting.py tests/test_model.py "
        f"tests/data/test_comparisons.py {PERSISTENCE}"
    ),
    "pyfcirt/analysis/information.py": INFORMATION,
    "pyfcirt/analysis/reliability.py": "tests/analysis/test_reliability.py",
    "pyfcirt/analysis/comparison.py": "tests/analysis/test_comparison.py",
    "pyfcirt/analysis/__init__.py": f"{ANALYSIS} tests/test_model.py",
    "pyfcirt/common/__init__.py": VALIDATION,
    "pyfcirt/common/validation.py": VALIDATION,
    "pyfcirt/inference/__init__.py": INFERENCE_CONSUMERS,
    "pyfcirt/inference/gtum.py": INFERENCE_CONSUMERS,
    "pyfcirt/inference/runner.py": INFERENCE_CONSUMERS,
    "pyfcirt/inference/task.py": INFERENCE_CONSUMERS,
    "pyfcirt/inference/conditional_mode.py": INFERENCE_CONSUMERS,
    "pyfcirt/model.py": MODEL_RUNTIME,
    "pyfcirt/runtime.py": MODEL_RUNTIME,
    "pyfcirt/__init__.py": MODEL_RUNTIME,
    "pyfcirt/simulation.py": (
        f"{DATA} {COMMON} {BINDINGS} {RESULT_CONSUMERS} tests/models/test_graph.py"
    ),
    "pyfcirt/plotting.py": f"{OBSERVED} tests/analysis/test_checks.py",
    "scripts/install_env.py": "tests/integration/test_install_env.py",
    "scripts/execute_tutorial.py": "tests/integration/test_notebook_runner.py",
}
FOLDERS = {
    "pyfcirt/data": VALIDATION,
    "pyfcirt/models": MEASUREMENT_CONSUMERS,
    "pyfcirt/models/thurstonian": MEASUREMENT_CONSUMERS,
    "pyfcirt/covariates": REGRESSION_CONSUMERS,
    "pyfcirt/scoring": REGRESSION_CONSUMERS,
}
CI_FILES = {
    ".github/workflows/ci.yml",
    ".github/workflows/docs.yml",
    "scripts/ci.py",
    "scripts/check_docs.py",
    ".github/tests/test_ci.py",
}
R_API_FILES = {
    "pyfcirt/__init__.py",
    "pyfcirt/model.py",
    "pyfcirt/runtime.py",
    "pyfcirt/scoring/__init__.py",
    "pyfcirt/scoring/scoring.py",
    "pyfcirt/scoring/approximation.py",
    "pyfcirt/simulation.py",
    "pyfcirt/analysis/samples.py",
    "pyfcirt/analysis/publication.py",
    "pyfcirt/analysis/inputs.py",
    "pyfcirt/analysis/labels.py",
    "pyfcirt/analysis/output.py",
    "pyfcirt/analysis/prediction.py",
    "pyfcirt/analysis/observed.py",
    "pyfcirt/analysis/coefficients.py",
    "pyfcirt/analysis/summary.py",
    "pyfcirt/analysis/dif.py",
    "pyfcirt/analysis/description.py",
}


def git(root, *args):
    return subprocess.check_output(
        ["git", "-c", "safe.directory=" + root.as_posix(), *args], cwd=root
    )


def changed_files(root, base, head):
    """Use NUL delimiters so filenames never become shell expressions."""
    fields = iter(
        git(root, "diff", "--name-status", "-z", "--find-renames", base, head).split(b"\0")
    )
    changes = []
    for status in fields:
        if not status:
            break
        name = next(fields)
        if status.startswith(b"R"):
            changes.append(("R-old", os.fsdecode(name)))
            name = next(fields)
        changes.append((status.decode(), os.fsdecode(name)))
    return changes


def baseline(root, event, head, explicit=None):
    pull_base = event.get("pull_request", {}).get("base", {}).get("sha")
    value = explicit or pull_base or event.get("before")
    if not value or set(value) == {"0"}:
        raise ValueError("No reliable baseline; use the full ordinary suite")
    base = (
        git(root, "rev-parse", "--verify", "--end-of-options", value + "^{commit}").decode().strip()
    )
    return git(root, "merge-base", base, head).decode().strip() if "pull_request" in event else base


def select(root, changes, *, full=False):
    plan = dict(
        full=full,
        tests=[],
        lint=[],
        docs=[],
        package=full,
        run_r=full,
        reasons=[],
        fallback=[],
    )
    tests, lint, docs = set(), set(), set()
    for status, name in changes:
        path = root / name
        patterns = RULES.get(name) or FOLDERS.get(Path(name).parent.as_posix())
        if path.is_file() and path.suffix in {".py", ".ipynb"}:
            lint.add(name)
        plan["run_r"] |= name.startswith("r/") or name in R_API_FILES
        if name in CI_FILES:
            reason = "CI self-checks only"
        elif name.startswith("r/"):
            reason = "R interface tests"
        elif name == "pyproject.toml":
            reason = "Project dependencies or test configuration changed"
            plan["fallback"].append(reason)
        elif name == MCMC_SMOKE:
            reason = "manual MCMC smoke tests only"
        elif name.startswith("tests/"):
            if path.name.startswith("test_") and path.suffix == ".py":
                if status != "R-old":
                    if status == "D" or not path.is_file():
                        plan["fallback"].append(f"Deleted test {name}")
                    else:
                        tests.add(name)
                reason = "changed test (renames select the destination)"
            else:
                plan["fallback"].append(f"Shared test helper {name}")
                reason = "shared helper affects multiple modules"
        elif patterns or name.startswith("pyfcirt/_example_data/"):
            for pattern in (patterns or EXAMPLE_DATA).split():
                matches = {
                    p.relative_to(root).as_posix() for p in root.glob(pattern) if p.is_file()
                }
                matches.discard(MCMC_SMOKE)
                if not matches:
                    plan["fallback"].append(f"Missing test mapping {pattern} for {name}")
                tests.update(matches)
            reason = "declared owner and downstream tests"
        elif name.startswith("docs/") or name in {"README.md", "PROJECT_RULES.md"}:
            reason = "documentation syntax and local links only"
            if path.is_file() and path.suffix in {".md", ".ipynb"}:
                docs.add(name)
            if status.startswith(("D", "R")):
                docs.update(
                    p.relative_to(root).as_posix()
                    for pattern in ("*.md", "*.ipynb")
                    for p in (root / "docs").rglob(pattern)
                )
                if (root / "README.md").is_file():
                    docs.add("README.md")
        elif name in {"LICENSE", "NOTICE", "pyfcirt/py.typed", ".gitignore"} or name.startswith(
            "LICENSES/"
        ):
            reason = "repository metadata"
        else:
            plan["fallback"].append(f"Unmapped path {name}")
            reason = "unknown impact"
        plan["package"] |= name in {
            "pyproject.toml",
            "pyfcirt/__init__.py",
            "pyfcirt/py.typed",
            "LICENSE",
            "NOTICE",
        } or name.startswith(("pyfcirt/_example_data/", "LICENSES/"))
        plan["reasons"].append(f"{status} {name}: {reason}")
    plan["full"] = full or bool(plan["fallback"])
    plan.update(
        tests=["tests"] if plan["full"] else sorted(tests),
        lint=["."] if full else sorted(lint),
        docs=sorted(docs),
    )
    if plan["full"]:
        plan["reasons"].append("Full ordinary tests; long MCMC remains excluded")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--base")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    full = args.full or os.environ.get("FULL_CHECKS") == "true"
    try:
        head = git(root, "rev-parse", "HEAD").decode().strip()
        event_path = os.environ.get("GITHUB_EVENT_PATH")
        event = json.loads(Path(event_path).read_text(encoding="utf-8")) if event_path else {}
        base = (
            None if full else baseline(root, event, head, args.base or os.environ.get("CHECK_BASE"))
        )
        plan = select(root, [] if full else changed_files(root, base, head), full=full)
        plan.update(base=base, head=head)
    except (ValueError, subprocess.CalledProcessError) as error:
        plan = select(root, [], full=full)
        plan.update(full=True, tests=["tests"], fallback=[str(error)])
    args.plan.parent.mkdir(parents=True, exist_ok=True)
    args.plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan, indent=2))
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as stream:
            for key in ("full", "tests", "lint", "docs", "package", "run_r"):
                stream.write(f"{key}={str(bool(plan[key])).lower()}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
