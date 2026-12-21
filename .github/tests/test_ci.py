"""Lightweight CI checks: no scientific dependencies and no real pytest invocation."""

import ast
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from graphlib import TopologicalSorter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ci", ROOT / "scripts/ci.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


SMOKE = "tests/integration/test_mcmc_smoke.py"


def _test_paths(*modules):
    """Spell out expected owners independently of the selector's patterns."""
    return {
        (Path("tests") / path.parent / f"test_{path.name}.py").as_posix()
        for path in map(Path, modules)
    }


class CITests(unittest.TestCase):
    def test_selection_examples(self):
        summaries = _test_paths(
            "analysis/checks",
            "analysis/coefficients",
            "analysis/description",
            "analysis/labels",
            "analysis/observed",
            "analysis/output",
            "analysis/regression_coefficients",
            "analysis/samples",
            "analysis/summary",
            "analysis/traits",
            "model",
        )
        cases = [
            ("README.md", [], False),
            ("pyfcirt/analysis/summary.py", sorted(summaries), False),
            ("pyfcirt/analysis/comparison.py", ["tests/analysis/test_comparison.py"], False),
            ("tests/integration/test_io.py", ["tests/integration/test_io.py"], False),
            (SMOKE, [], False),
            ("scripts/ci.py", [], False),
            (".github/workflows/docs.yml", [], False),
            ("pyfcirt/unknown.py", ["tests"], True),
            ("pyfcirt/common/posterior.py", ["tests"], True),
            ("pyfcirt/inference/conditional.py", ["tests"], True),
        ]
        for name, tests, fallback in cases:
            with self.subTest(name=name):
                plan = ci.select(ROOT, [("M", name)])
                self.assertEqual(plan["tests"], tests)
                self.assertEqual(bool(plan["fallback"]), fallback)
                self.assertEqual(plan["full"], fallback)
                self.assertFalse(plan["package"])

    def test_analysis_owners_select_direct_and_downstream_tests(self):
        cases = {
            "samples": (
                "analysis/summary",
                "analysis/checks",
                "analysis/prediction",
                "scoring/approximation",
                "integration/io",
            ),
            "publication": (
                "analysis/prediction",
                "model",
                "inference/gtum",
                "analysis/information",
                "integration/io",
            ),
            "inputs": (
                "analysis/summary",
                "analysis/information",
                "analysis/dif",
                "scoring/scoring",
                "simulation",
            ),
            "labels": ("analysis/summary", "analysis/dif", "plotting"),
            "output": ("analysis/summary",),
            "observed": ("analysis/summary", "plotting", "analysis/checks"),
            "coefficients": (
                "analysis/summary",
                "analysis/regression_coefficients",
                "model",
                "integration/io",
            ),
            "summary": (
                "analysis/checks",
                "analysis/coefficients",
                "analysis/regression_coefficients",
                "analysis/traits",
            ),
            "checks": ("data/comparisons", "model", "plotting", "integration/io"),
            "information": (
                "analysis/information_references",
                "analysis/reliability",
                "data/validation",
                "model",
                "integration/io",
            ),
            "prediction": (
                "analysis/log_likelihood",
                "analysis/checks",
                "scoring/scoring",
                "simulation",
                "integration/io",
                "data/targets",
            ),
        }
        for module, required in cases.items():
            with self.subTest(module=module):
                plan = ci.select(
                    ROOT, [("M", f"pyfcirt/analysis/{module}.py"), ("M", "PROJECT_RULES.md")]
                )
                self.assertFalse(plan["full"], plan["fallback"])
                self.assertEqual(plan["docs"], ["PROJECT_RULES.md"])
                self.assertLessEqual(
                    _test_paths(f"analysis/{module}", *required), set(plan["tests"])
                )

    def test_shared_data_includes_downstream_without_full(self):
        plan = ci.select(ROOT, [("M", "pyfcirt/data/prepare.py")])
        required = _test_paths(
            "data/prepare",
            "data/parameters",
            "data/redesign_golden",
            "models/composition",
            "scoring/scoring",
            "simulation",
            "analysis/prediction",
            "integration/io",
        )
        self.assertLessEqual(required, set(plan["tests"]))
        self.assertFalse(plan["full"])
        self.assertEqual(plan["tests"], sorted(set(plan["tests"])))

    def test_model_runtime_selection(self):
        required = _test_paths(
            "data/regressions",
            "data/inputs",
            "data/design",
            "covariates/design",
            "models/population",
            "models/composition",
            "models/dist",
            "models/assembly",
            "model",
            "fit",
            "runtime",
            "inference/gtum",
            "scoring/approximation",
            "scoring/scoring",
            "simulation",
            "integration/io",
            "analysis/dif",
            "analysis/comparison",
            "models/priors",
            "analysis/prediction",
            "analysis/publication",
            "analysis/checks",
            "analysis/information",
            "analysis/reliability",
            "analysis/summary",
        )
        owners = ["pyfcirt/runtime.py", "pyfcirt/model.py", "pyfcirt/__init__.py"]
        runtime = ci.select(ROOT, [("M", owners[0])])
        self.assertLessEqual(required, set(runtime["tests"]))
        for name in owners:
            with self.subTest(name=name):
                plan = ci.select(ROOT, [("M", name)])
                self.assertFalse(plan["full"], plan["fallback"])
                self.assertTrue(plan["run_r"])
                self.assertEqual(plan["tests"], runtime["tests"])

        changes = [("M", "pyfcirt/runtime.py"), ("M", "PROJECT_RULES.md")]
        self.assertEqual(ci.select(ROOT, changes)["tests"], runtime["tests"])
        changes.extend(
            ("M", name) for name in ("pyfcirt/model.py", "pyfcirt/scoring/scoring.py", SMOKE)
        )
        combined = ci.select(ROOT, changes)
        self.assertEqual(combined["docs"], ["PROJECT_RULES.md"])
        self.assertEqual(combined["tests"], sorted(set(runtime["tests"])))
        self.assertNotIn(SMOKE, combined["tests"])
        unknown = ci.select(ROOT, changes + [("A", "pyfcirt/unknown.py")])
        self.assertTrue(unknown["fallback"] and unknown["full"])
        self.assertEqual(unknown["tests"], ["tests"])

    def test_regression_consumers(self):
        expected = _test_paths(
            "data/design",
            "data/targets",
            "data/regressions",
            "data/prepare",
            "data/generation",
            "data/redesign_golden",
            "model",
            "runtime",
            "fit",
            "config",
            "simulation",
            "integration/io",
        )
        for domain in ("covariates", "models", "analysis", "scoring"):
            expected.update(
                p.relative_to(ROOT).as_posix() for p in (ROOT / "tests" / domain).rglob("test_*.py")
            )
        owners = [
            "data/targets.py",
            "data/regressions.py",
            "covariates/priors.py",
            "covariates/design.py",
            "covariates/specification.py",
            "covariates/effects.py",
            "covariates/model.py",
            "covariates/pairwise.py",
            "covariates/spike_slab.py",
            "analysis/dif.py",
            "analysis/traits.py",
        ]
        for owner in owners:
            with self.subTest(owner=owner):
                path = f"pyfcirt/{owner}"
                self.assertTrue((ROOT / path).is_file())
                plan = ci.select(ROOT, [("M", path)])
                self.assertFalse(plan["full"], plan["fallback"])
                self.assertEqual(plan["tests"], sorted(expected))
        for changes in (
            [("D", "pyfcirt/covariates/removed.py")],
            [("R-old", "pyfcirt/data/regressions.py"), ("R100", "pyfcirt/data/targets.py")],
        ):
            plan = ci.select(ROOT, changes)
            self.assertFalse(plan["full"], plan["fallback"])
            self.assertEqual(plan["tests"], sorted(expected))
        for owner in (
            "data/parameters.py",
            "data/prepare.py",
            "data/generation.py",
            "models/graph.py",
            "models/priors.py",
            "scoring/scoring.py",
            "scoring/approximation.py",
            "analysis/description.py",
            "model.py",
        ):
            with self.subTest(owner=owner):
                plan = ci.select(ROOT, [("M", f"pyfcirt/{owner}")])
                self.assertFalse(plan["full"], plan["fallback"])
                self.assertLessEqual(expected, set(plan["tests"]))

    def test_measurement_and_inference_consumers(self):
        golden = "data/redesign_golden"
        runner = {
            "inference/gtum",
            "inference/task",
            "inference/runner",
            "model",
            "fit",
            "analysis/publication",
        }
        response = {
            "models/thurstonian/rank",
            "models/thurstonian/normal",
            "models/thurstonian/gtum",
            "models/dist",
            "models/composition",
            "scoring/scoring",
            "analysis/prediction",
            "analysis/checks",
            "analysis/information",
            "analysis/information_references",
            "analysis/reliability",
            "simulation",
            "scoring/approximation",
            golden,
        }
        construction = response | runner | {"models/priors", "covariates/design", "integration/io"}
        common = {
            "common/validation",
            "data/encoding",
            "data/regressions",
            "data/prepare",
            "covariates/design",
            "scoring/scoring",
            "scoring/approximation",
            "integration/io",
            "simulation",
            golden,
        }
        cases = {
            "models": {
                "__init__ dist categorical likert mgppm sequential": response,
                "assembly graph priors population": construction,
                "specification": construction
                | {
                    "data/inputs",
                    "data/encoding",
                    "data/validation",
                    "data/constraints",
                    "covariates/priors",
                },
            },
            "models/thurstonian": {"__init__ gtum normal rank tirt": response | runner},
            "inference": {
                "__init__ task runner conditional_mode": runner | {"inference/conditional_mode"},
                "gtum": runner | {"analysis/checks", "models/thurstonian/gtum"},
            },
            "common": {"__init__ validation": common},
            "scoring": {
                "__init__ approximation scoring": {
                    "scoring/scoring",
                    "scoring/approximation",
                    "integration/io",
                    golden,
                }
            },
            "": {
                "config": {"config", "fit", "models/graph", "analysis/publication"},
                "plotting": {"plotting", "analysis/checks", "analysis/summary", "data/comparisons"},
                "simulation": {
                    "simulation",
                    "data/examples",
                    "scoring/scoring",
                    "models/composition",
                    "model",
                    "covariates/design",
                    "data/comparisons",
                    "data/prepare",
                    "data/encoding",
                    "integration/io",
                    golden,
                },
            },
        }
        for directory, cases_by_owner in cases.items():
            for owners, required in cases_by_owner.items():
                for module in owners.split():
                    name = (Path("pyfcirt") / directory / f"{module}.py").as_posix()
                    with self.subTest(name=name):
                        self.assertTrue((ROOT / name).is_file())
                        plan = ci.select(ROOT, [("M", name)])
                        self.assertFalse(plan["full"], plan["fallback"])
                        self.assertLessEqual(_test_paths(*required), set(plan["tests"]))
                        self.assertEqual(
                            plan["run_r"], directory == "scoring" or module == "simulation"
                        )

    def test_owner_rename_deletion_and_unknown_fallback(self):
        old = "pyfcirt/inference/runner.py"
        new = "pyfcirt/common/validation.py"
        removed = ci.select(ROOT, [("D", old)])
        self.assertFalse(removed["full"])
        self.assertIn("tests/inference/test_runner.py", removed["tests"])
        renamed = ci.select(ROOT, [("R-old", old), ("R100", new)])
        self.assertFalse(renamed["full"])
        self.assertEqual(
            renamed["tests"],
            sorted(set(removed["tests"]) | set(ci.select(ROOT, [("M", new)])["tests"])),
        )
        for path in ("pyfcirt/common/posterior.py", "pyfcirt/inference/conditional.py"):
            for changes in ([("D", path)], [("R-old", path), ("R100", new)]):
                plan = ci.select(ROOT, changes)
                self.assertTrue(plan["full"] and plan["fallback"])
                self.assertEqual(plan["tests"], ["tests"])

    def test_scoring_selection(self):
        required = _test_paths(
            "scoring/scoring",
            "scoring/fixed_targets",
            "scoring/approximation",
            "scoring/transfer",
            "scoring/history",
            "integration/io",
            "analysis/dif",
            "simulation",
        )
        for module in ("__init__", "scoring", "approximation"):
            with self.subTest(module=module):
                plan = ci.select(ROOT, [("M", f"pyfcirt/scoring/{module}.py")])
                self.assertFalse(plan["full"], plan["fallback"])
                self.assertTrue(plan["run_r"])
                self.assertLessEqual(required, set(plan["tests"]))

    def test_deleted_and_renamed_paths(self):
        data = b"R100\0old file.py\0new\nfile.py\0D\0removed.py\0"
        with patch.object(ci, "git", return_value=data):
            self.assertEqual(
                ci.changed_files(ROOT, "base", "head"),
                [("R-old", "old file.py"), ("R100", "new\nfile.py"), ("D", "removed.py")],
            )
        owner = "pyfcirt/analysis/summary.py"
        self.assertEqual(
            ci.select(ROOT, [("D", owner)])["tests"], ci.select(ROOT, [("M", owner)])["tests"]
        )
        for file in (ROOT / "tests").rglob("test_*.py"):
            name = file.relative_to(ROOT).as_posix()
            if name == SMOKE:
                continue
            with self.subTest(name=name):
                for changes in (
                    [("M", name)],
                    [("A", name)],
                    [("R-old", "tests/test_old.py"), ("R100", name)],
                ):
                    plan = ci.select(ROOT, changes)
                    self.assertEqual(plan["tests"], [name])
                    self.assertFalse(plan["full"])
                deleted = ci.select(ROOT, [("D", name)])
                self.assertTrue(deleted["full"] and deleted["fallback"])
                self.assertEqual(deleted["tests"], ["tests"])

    def test_tracked_ordinary_modules_are_reachable_and_direct_owners_selected(self):
        tracked = {
            os.fsdecode(p)
            for p in ci.git(ROOT, "ls-files", "-z", "--", "tests", "pyfcirt", "scripts").split(
                b"\0"
            )
            if p
        }
        ordinary = {
            name for name in tracked if name.startswith("tests/") and Path(name).match("test_*.py")
        } - {SMOKE}
        reached = set()
        for name in sorted(tracked):
            source = Path(name)
            if not name.startswith(("pyfcirt/", "scripts/")) or source.suffix != ".py":
                continue
            plan = ci.select(ROOT, [("M", name)])
            with self.subTest(name=name):
                self.assertNotIn(SMOKE, plan["tests"])
                if name.startswith("pyfcirt/"):
                    owner = source.relative_to("pyfcirt").with_name("test_" + source.name)
                    direct = (Path("tests") / owner).as_posix()
                    if direct in ordinary:
                        self.assertIn(direct, plan["tests"])
                if not plan["full"]:
                    reached.update(plan["tests"])
        self.assertTrue(ordinary)
        self.assertEqual(ordinary - reached, set())

    def test_all_declared_patterns_resolve_to_ordinary_files(self):
        patterns = {
            pattern
            for group in (*ci.RULES.values(), *ci.FOLDERS.values(), ci.EXAMPLE_DATA)
            for pattern in group.split()
        }
        for pattern in sorted(patterns):
            with self.subTest(pattern=pattern):
                matches = [p for p in ROOT.glob(pattern) if p.is_file()]
                self.assertTrue(matches)
                self.assertNotIn(ROOT / SMOKE, matches)
                for path in matches:
                    self.assertTrue(path.is_relative_to(ROOT / "tests") and path.match("test_*.py"))

    def test_missing_or_nonfile_mapping_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for exists in (False, True):
                if exists:
                    (root / "tests/integration/test_install_env.py").mkdir(parents=True)
                plan = ci.select(root, [("M", "scripts/install_env.py")])
                self.assertTrue(plan["full"])
                self.assertIn("Missing test mapping", plan["fallback"][0])
                self.assertEqual(plan["tests"], ["tests"])

    def test_shared_support_always_falls_back(self):
        for name in (
            "tests/factories/inputs.py",
            "tests/factories/__init__.py",
            "tests/assertions.py",
            "tests/reference/mgppm.py",
            "tests/reference/mirt_information.json",
            "tests/conftest.py",
            "tests/inference/conftest.py",
            "tests/models/thurstonian/__init__.py",
        ):
            with self.subTest(name=name):
                self.assertTrue((ROOT / name).is_file())
                for status in ("A", "M", "D", "R-old", "R100"):
                    plan = ci.select(ROOT, [(status, name)])
                    self.assertTrue(plan["full"] and plan["fallback"])
                    self.assertEqual(plan["tests"], ["tests"])
                    self.assertFalse(plan["package"])

    def test_smoke_is_manual_even_with_mixed_changes(self):
        for status in ("A", "M", "D", "R-old", "R100"):
            with self.subTest(status=status):
                self.assertEqual(ci.select(ROOT, [(status, SMOKE)])["tests"], [])
                for name in (
                    "tests/analysis/test_inputs.py",
                    "tests/assertions.py",
                    "pyproject.toml",
                ):
                    changes = [("M", name)]
                    self.assertEqual(
                        ci.select(ROOT, [(status, SMOKE), *changes])["tests"],
                        ci.select(ROOT, changes)["tests"],
                    )
        with patch.dict(ci.RULES, {"scripts/install_env.py": "tests/integration/test_*.py"}):
            self.assertNotIn(SMOKE, ci.select(ROOT, [("M", "scripts/install_env.py")])["tests"])

    def test_no_imports_between_collected_modules(self):
        files = list((ROOT / "tests").rglob("*.py"))
        modules = {path.stem for path in files if path.match("test_*.py")}
        for path in files:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import | ast.ImportFrom):
                    names = [alias.name for alias in node.names]
                    if isinstance(node, ast.ImportFrom) and node.module:
                        names.append(node.module)
                elif (
                    isinstance(node, ast.Call)
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and ast.unparse(node.func)
                    in {"__import__", "import_module", "importlib.import_module"}
                ):
                    names = [node.args[0].value]
                else:
                    continue
                for name in names:
                    self.assertTrue(
                        modules.isdisjoint(name.split(".")),
                        f"{path}:{node.lineno}: {ast.unparse(node)}",
                    )

    def test_document_removal_rechecks_notebook_links_without_scientific_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "docs").mkdir()
            (root / "docs/example.ipynb").write_text("{}")
            plan = ci.select(root, [("D", "docs/removed.md")])
            self.assertIn("docs/example.ipynb", plan["docs"])
            self.assertNotIn("README.md", plan["docs"])
            self.assertFalse(plan["tests"] or plan["package"])

    def test_full_and_packaging_controls(self):
        plan = ci.select(ROOT, [], full=True)
        self.assertEqual(plan["tests"], ["tests"])
        self.assertTrue(plan["package"])
        project = ci.select(ROOT, [("M", "pyproject.toml")])
        self.assertTrue(project["full"] and project["package"])
        self.assertEqual(project["tests"], ["tests"])
        self.assertFalse(project["run_r"])
        for name in ("pyproject.toml", "pyfcirt/py.typed", "pyfcirt/_example_data/new.json"):
            self.assertTrue(ci.select(ROOT, [("M", name)])["package"])

    def test_bundled_examples_select_loaders_and_round_trip_consumers(self):
        loaders = _test_paths(
            "data/examples",
            "data/validation",
            "simulation",
            "models/specification",
            "models/priors",
            "analysis/coefficients",
            "analysis/description",
            "analysis/publication",
            "scoring/transfer",
        )
        module = ci.select(ROOT, [("M", "pyfcirt/data/examples.py")])
        self.assertLessEqual(loaders, set(module["tests"]))
        consumers = _test_paths(
            "integration/io",
            "data/design",
            "models/assembly",
            "runtime",
            "analysis/samples",
            "scoring/scoring",
        )
        for status in ("A", "M", "D"):
            plan = ci.select(ROOT, [(status, "pyfcirt/_example_data/studies/example.csv")])
            self.assertTrue(plan["package"])
            self.assertLessEqual(loaders | consumers, set(plan["tests"]))

    def test_r_runs_for_explicit_full_checks_or_interface_changes(self):
        self.assertTrue(ci.select(ROOT, [], full=True)["run_r"])
        for name in (
            "r/pyfcirt/tests/tirt.R",
            "pyfcirt/__init__.py",
            "pyfcirt/model.py",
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
        ):
            with self.subTest(name=name):
                self.assertTrue(ci.select(ROOT, [("M", name)])["run_r"])
        plan = ci.select(ROOT, [("R-old", "r/pyfcirt/tests/old.R")])
        self.assertTrue(plan["run_r"])
        self.assertFalse(plan["tests"])
        for name in (
            "README.md",
            "pyfcirt/models/graph.py",
            "pyfcirt/unknown.py",
            "r-other/test.R",
        ):
            with self.subTest(name=name):
                self.assertFalse(ci.select(ROOT, [("M", name)])["run_r"])

    def test_baseline_uses_complete_pr_range_or_push_before(self):
        with patch.object(ci, "git", side_effect=[b"base\n", b"common\n"]) as git:
            event = {"before": "previous-pr-head", "pull_request": {"base": {"sha": "base-sha"}}}
            self.assertEqual(ci.baseline(ROOT, event, "head"), "common")
            self.assertEqual(git.call_args_list[0].args[-1], "base-sha^{commit}")
            self.assertEqual(git.call_args.args[1:], ("merge-base", "base", "head"))
        with patch.object(ci, "git", return_value=b"before\n"):
            self.assertEqual(ci.baseline(ROOT, {"before": "old-sha"}, "head"), "before")
        for event in ({}, {"before": "0" * 40}):
            with self.assertRaises(ValueError):
                ci.baseline(ROOT, event, "head")

    def test_real_git_range_keeps_changes_from_multiple_commits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ci.git(root, "init", "-q")
            ci.git(root, "config", "user.email", "ci@example.invalid")
            ci.git(root, "config", "user.name", "CI test")
            ci.git(root, "config", "commit.gpgsign", "false")
            (root / "first.py").write_text("x = 1\n")
            ci.git(root, "add", ".")
            ci.git(root, "commit", "-qm", "base")
            base = ci.git(root, "rev-parse", "HEAD").decode().strip()
            (root / "first.py").write_text("x = 2\n")
            ci.git(root, "commit", "-qam", "first")
            (root / "second.py").write_text("y = 1\n")
            ci.git(root, "add", ".")
            ci.git(root, "commit", "-qm", "second")
            self.assertEqual(
                {name for _, name in ci.changed_files(root, base, "HEAD")},
                {"first.py", "second.py"},
            )
            # Match checkout's depth-2 PR merge: both parents remain available.
            ci.git(root, "branch", "feature")
            ci.git(root, "checkout", "-qb", "pr-merge", base)
            ci.git(root, "merge", "--no-ff", "feature", "-qm", "PR merge")
            shallow = root / "shallow"
            ci.git(root, "clone", "--quiet", "--depth", "2", root.as_uri(), str(shallow))
            event = {"pull_request": {"base": {"sha": base}}}
            self.assertEqual(ci.baseline(shallow, event, "HEAD"), base)
            self.assertEqual(
                {name for _, name in ci.changed_files(shallow, base, "HEAD")},
                {"first.py", "second.py"},
            )

    def test_cli_reports_missing_baseline_as_full_without_running_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = Path(directory) / "plan.json"
            output = Path(directory) / "outputs"
            with (
                patch.object(ci, "git", return_value=b"head\n"),
                patch.object(sys, "argv", ["ci.py", "--plan", str(plan)]),
                patch.dict(os.environ, {"GITHUB_OUTPUT": str(output)}, clear=True),
                patch("builtins.print"),
            ):
                self.assertEqual(ci.main(), 0)
            result = json.loads(plan.read_text(encoding="utf-8"))
            outputs = output.read_text(encoding="utf-8").splitlines()
            self.assertEqual(result["tests"], ["tests"])
            self.assertTrue(result["fallback"])
            self.assertIn("tests=true", outputs)
            self.assertIn("full=true", outputs)
            self.assertIn("run_r=false", outputs)

    def test_cli_exports_r_output_for_full_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = Path(directory) / "plan.json"
            output = Path(directory) / "outputs"
            with (
                patch.object(ci, "git", return_value=b"head\n"),
                patch.object(sys, "argv", ["ci.py", "--plan", str(plan)]),
                patch.dict(os.environ, {"FULL_CHECKS": "true", "GITHUB_OUTPUT": str(output)}),
                patch("builtins.print"),
            ):
                self.assertEqual(ci.main(), 0)
            self.assertIn("run_r=true", output.read_text(encoding="utf-8").splitlines())

    def test_workflow_keeps_native_commands_and_gates_r_and_mcmc(self):
        text = (ROOT / ".github/workflows/ci.yml").read_text()
        self.assertEqual(text.count("branches: [main]"), 2)
        for required in (
            "contents: read",
            "cancel-in-progress: true",
            "default: false",
            "env.FULL_CHECKS == 'true'",
            "needs.plan.outputs.package == 'true'",
            "'--dist', 'loadfile'",
            "cache-dependency-path: pyproject.toml",
            "github.event_name == 'push'",
            "--cov-branch",
            "not slow and not reference and not recovery",
            "cast_policy=numpy+floatX",
            "cast_policy=custom",
            "python -m pytest tests/data/test_redesign_golden.py",
            "needs.plan.outputs.run_r == 'true'",
            "PYFCIRT_R_INTEGRATION: 'true'",
            "PYFCIRT_R_SAMPLE: 'false'",
            "github.event_name == 'workflow_dispatch' && inputs.mcmc_smoke",
        ):
            self.assertIn(required, text)
        smoke = text.split("  mcmc-smoke:", 1)[1].split("  quality:", 1)[0]
        self.assertIn("if: github.event_name == 'workflow_dispatch' && inputs.mcmc_smoke", smoke)
        self.assertIn("PYFCIRT_RUN_MCMC_SMOKE: '1'", smoke)
        self.assertEqual(text.count("PYFCIRT_RUN_MCMC_SMOKE"), 1)
        self.assertIn('tests/integration/test_mcmc_smoke.py -m "slow and mcmc"', smoke)
        ordinary = text.split("  test:\n", 1)[1]
        self.assertIn("FULL_CHECKS: ${{ needs.plan.outputs.full }}", ordinary)
        self.assertIn(
            "command += [*tests, '-m', 'not slow and not reference and not recovery']", ordinary
        )
        self.assertNotIn("test_mcmc_smoke.py", ordinary)
        self.assertIn("env.FULL_CHECKS == 'true' && runner.os == 'Linux'", ordinary)
        self.assertNotIn("pull_request_target", text)
        self.assertNotIn("--run-recovery", text)
        self.assertNotIn("sphinx -", text)
        docs = (ROOT / ".github/workflows/docs.yml").read_text()
        self.assertIn("nb_execution_mode=off", docs)


def _package_imports(node, package, modules, *, local=False, type_only=False):
    """Resolve each import to the submodule if present, otherwise to the exporting module."""
    if isinstance(node, ast.Import | ast.ImportFrom):
        base = ""
        if isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
        for alias in node.names:
            target = alias.name if not base else f"{base}.{alias.name}"
            if base and target not in modules:
                target = base
            if target == "pyfcirt" or target.startswith("pyfcirt."):
                yield target, node.lineno, local, type_only
        return

    local = local or isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    guarded = isinstance(node, ast.If) and ast.unparse(node.test) in {
        "TYPE_CHECKING",
        "typing.TYPE_CHECKING",
    }
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.stmt | ast.ExceptHandler | ast.match_case):
            yield from _package_imports(
                child,
                package,
                modules,
                local=local,
                type_only=type_only or (guarded and child in node.body),
            )


def _class_fields(tree, name):
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    for statement in owner.body:
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            yield statement.name  # Includes properties exposing private state.
        elif isinstance(statement, ast.Assign | ast.AnnAssign):
            for node in ast.walk(statement):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    yield node.id
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    yield node.value  # Includes __slots__.
    for node in ast.walk(owner):
        match node:
            case ast.Attribute(value=ast.Name(id="self" | "cls"), attr=field):
                yield field
            case ast.Call(
                func=ast.Name(id="getattr" | "setattr"),
                args=[ast.Name(id="self" | "cls"), ast.Constant(value=field), *_],
            ):
                yield field


class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trees = {}
        packages = {}
        for path in sorted((ROOT / "pyfcirt").rglob("*.py")):
            package = ".".join(path.parent.relative_to(ROOT).parts)
            module = package if path.stem == "__init__" else f"{package}.{path.stem}"
            packages[module] = package
            cls.trees[module] = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        cls.dependencies = {module: set() for module in cls.trees}
        cls.executable = {module: set() for module in cls.trees}
        cls.local_imports = []
        for module, tree in cls.trees.items():
            for target, line, local, type_only in _package_imports(
                tree, packages[module], cls.trees
            ):
                cls.dependencies[module].add(target)
                if not type_only:
                    cls.executable[module].add(target)
                if local:
                    cls.local_imports.append((module, line, target))

    def test_package_import_graph(self):
        for name, graph in (
            ("executable", self.executable),
            ("including types", self.dependencies),
        ):
            with self.subTest(graph=name):
                self.assertEqual(set(TopologicalSorter(graph).static_order()), set(self.trees))
        self.assertEqual(self.local_imports, [])

    def test_blackjax_import_remains_deferred(self):
        deferred = {"blackjax", "arviz_plots", "matplotlib", "seaborn"}
        for module, tree in self.trees.items():
            pending = [tree]
            while pending:
                node = pending.pop()
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                    continue
                if isinstance(node, ast.Import | ast.ImportFrom):
                    names = (
                        [node.module or ""]
                        if isinstance(node, ast.ImportFrom)
                        else [alias.name for alias in node.names]
                    )
                    for name in names:
                        self.assertNotIn(name.partition(".")[0], deferred, (module, node.lineno))
                pending.extend(ast.iter_child_nodes(node))

    def test_runtime_ownership(self):
        runtime = "pyfcirt.runtime"
        self.assertFalse(
            self.dependencies[runtime]
            & {"pyfcirt.model", "pyfcirt.scoring.scoring", "pyfcirt.simulation"}
        )
        self.assertNotIn("_model", set(_class_fields(self.trees[runtime], "ModelRuntime")))
        facade = self.trees["pyfcirt.model"]
        state = {"_prepared", "_idata", "_built", "_calibration_prior", "_person_data"}
        self.assertFalse(state & set(_class_fields(facade, "Model")))
        publication = {"replace_output_groups", "prepare_outputs", "finalize_samples"}
        aliases = {
            alias.asname or alias.name: alias.name
            for node in ast.walk(facade)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        for node in ast.walk(facade):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    self.assertNotIn(aliases.get(node.func.id, node.func.id), publication)
                elif isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, publication)
        for name in ("POSTERIOR_CALIBRATION", "CALIBRATION_COORDINATES"):
            definitions = [
                module
                for module, tree in self.trees.items()
                for node in ast.walk(tree)
                if isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Store)
                and node.id == name
            ]
            self.assertEqual(definitions, [runtime], name)

    def test_model_consumers(self):
        consumers = {
            module for module, deps in self.dependencies.items() if "pyfcirt.model" in deps
        }
        self.assertEqual(consumers, {"pyfcirt"})
        for module, deps in self.dependencies.items():
            if module == "pyfcirt.data" or module.startswith("pyfcirt.data."):
                self.assertNotIn("pyfcirt.runtime", deps, module)


if __name__ == "__main__":
    unittest.main()
