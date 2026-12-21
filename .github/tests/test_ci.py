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


class CITests(unittest.TestCase):
    def test_selection_examples(self):
        cases = [
            ("README.md", [], False),
            (
                "pyfcirt/analysis/summary.py",
                ["tests/test_checks.py", "tests/test_summary.py"],
                False,
            ),
            ("tests/test_io.py", ["tests/test_io.py"], False),
            ("tests/integration/test_mcmc_smoke.py", [], False),
            ("scripts/ci.py", [], False),
            (".github/workflows/docs.yml", [], False),
            ("tests/factories/inputs.py", ["tests"], True),
            ("tests/factories/__init__.py", ["tests"], True),
            ("tests/assertions.py", ["tests"], True),
            ("tests/reference/mgppm.py", ["tests"], True),
            ("tests/reference/mirt_information.json", ["tests"], True),
            ("tests/conftest.py", ["tests"], True),
            ("pyfcirt/unknown.py", ["tests"], True),
            ("pyfcirt/common/posterior.py", ["tests"], True),
            ("pyfcirt/inference/conditional.py", ["tests"], True),
        ]
        for name, tests, fallback in cases:
            with self.subTest(name=name):
                plan = ci.select(ROOT, [("M", name)])
                self.assertEqual(plan["tests"], tests)
                self.assertEqual(bool(plan["fallback"]), fallback)
                self.assertFalse(plan["package"])

    def test_analysis_owners_select_direct_and_downstream_tests(self):
        cases = {
            "samples": {"summary", "checks", "predictive", "posterior_approximation", "io"},
            "publication": {"predictive", "model", "gtum_blackjax", "information", "io"},
            "inputs": {"summary", "information", "dif_evidence", "scoring", "simulation"},
            "labels": {"summary", "dif_evidence", "plotting"},
            "output": {"summary"},
            "observed": {"summary", "plotting", "checks"},
            "coefficients": {"summary", "model", "io"},
        }
        for module, required in cases.items():
            with self.subTest(module=module):
                plan = ci.select(
                    ROOT, [("M", f"pyfcirt/analysis/{module}.py"), ("M", "PROJECT_RULES.md")]
                )
                self.assertFalse(plan["full"], plan["fallback"])
                self.assertEqual(plan["docs"], ["PROJECT_RULES.md"])
                self.assertTrue(
                    {f"tests/test_{name}.py" for name in required} <= set(plan["tests"])
                )

    def test_shared_data_includes_downstream_without_full(self):
        plan = ci.select(ROOT, [("M", "pyfcirt/data/prepare.py")])
        for name in (
            "tests/data/test_preparation.py",
            "tests/test_composition.py",
            "tests/test_scoring.py",
            "tests/test_io.py",
        ):
            self.assertIn(name, plan["tests"])
        self.assertFalse(plan["full"])
        self.assertEqual(len(plan["tests"]), len(set(plan["tests"])))

    def test_model_runtime_selection(self):
        required = {
            "tests/data/test_covariates.py",
            "tests/data/test_schema.py",
            "tests/models/test_population.py",
            "tests/test_composition.py",
            "tests/test_distributions.py",
            "tests/test_model.py",
            "tests/test_gtum_blackjax.py",
            "tests/test_posterior_approximation.py",
            "tests/test_scoring.py",
            "tests/test_simulation.py",
            "tests/test_io.py",
            "tests/test_dif_evidence.py",
            "tests/test_model_comparison.py",
            "tests/test_priors.py",
            "tests/test_predictive.py",
            "tests/test_checks.py",
            "tests/test_information.py",
            "tests/test_reliability.py",
            "tests/test_summary.py",
        }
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
            ("M", name)
            for name in (
                "pyfcirt/model.py",
                "pyfcirt/scoring/scoring.py",
                "tests/integration/test_mcmc_smoke.py",
            )
        )
        combined = ci.select(ROOT, changes)
        self.assertEqual(combined["docs"], ["PROJECT_RULES.md"])
        self.assertEqual(combined["tests"], sorted(set(runtime["tests"])))
        self.assertNotIn("tests/integration/test_mcmc_smoke.py", combined["tests"])
        unknown = ci.select(ROOT, changes + [("A", "pyfcirt/unknown.py")])
        self.assertTrue(unknown["fallback"] and unknown["full"])
        self.assertEqual(unknown["tests"], ["tests"])

    def test_track3_selection(self):
        expected = {
            "tests/data/test_covariates.py",
            "tests/data/test_redesign_golden.py",
            "tests/models/test_pairwise.py",
            "tests/models/test_population.py",
            "tests/test_priors.py",
            "tests/test_dif_evidence.py",
            "tests/test_summary.py",
            "tests/test_scoring.py",
            "tests/test_simulation.py",
            "tests/test_posterior_approximation.py",
            "tests/test_composition.py",
            "tests/test_io.py",
            "tests/test_predictive.py",
            "tests/test_checks.py",
            "tests/test_distributions.py",
        }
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

    def test_track4_affected_selection(self):
        golden = "data/test_redesign_golden"
        runner = {"test_gtum_blackjax", "test_inference_runner", "test_model"}
        response = {
            "models/test_tirt_rank",
            "test_distributions",
            "test_composition",
            "test_scoring",
            "test_predictive",
            "test_checks",
            "test_information",
            "test_information_references",
            "test_reliability",
            "test_simulation",
            "test_posterior_approximation",
            golden,
        }
        construction = response | runner | {"test_priors", "data/test_covariates", "test_io"}
        common = {
            "models/test_validation",
            "data/test_encoding",
            "data/test_covariates",
            "data/test_preparation",
            "test_scoring",
            "test_posterior_approximation",
            "test_io",
            "test_simulation",
            golden,
        }
        cases = {
            "models": {
                "__init__ dist categorical likert mgppm sequential": response,
                "assembly graph priors population specification": construction,
            },
            "models/thurstonian": {"__init__ gtum normal rank tirt": response | runner},
            "inference": {
                "__init__ task runner conditional_mode": runner | {"test_conditional_mode"},
                "gtum": runner,
            },
            "common": {"__init__ validation": common},
            "scoring": {
                "__init__ approximation scoring": {
                    "test_scoring",
                    "test_posterior_approximation",
                    "test_io",
                    golden,
                }
            },
            "": {
                "plotting": {
                    "test_plotting",
                    "test_checks",
                    "test_summary",
                    "data/test_comparisons",
                },
                "simulation": {
                    "test_simulation",
                    "test_datasets",
                    "test_scoring",
                    "test_composition",
                    "test_model",
                    "data/test_covariates",
                    "data/test_comparisons",
                    "data/test_preparation",
                    "data/test_encoding",
                    "test_io",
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
                        self.assertLessEqual(
                            {f"tests/{test}.py" for test in required}, set(plan["tests"])
                        )
                        self.assertEqual(
                            plan["run_r"], directory == "scoring" or module == "simulation"
                        )

    def test_track4_rename_deletion_and_unknown_fallback(self):
        old = "pyfcirt/inference/runner.py"
        new = "pyfcirt/common/validation.py"
        removed = ci.select(ROOT, [("D", old)])
        self.assertFalse(removed["full"])
        self.assertIn("tests/test_inference_runner.py", removed["tests"])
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
        required = {"scoring", "posterior_approximation", "io", "dif_evidence", "simulation"}
        for module in ("__init__", "scoring", "approximation"):
            with self.subTest(module=module):
                plan = ci.select(ROOT, [("M", f"pyfcirt/scoring/{module}.py")])
                self.assertFalse(plan["full"], plan["fallback"])
                self.assertTrue(plan["run_r"])
                self.assertLessEqual(
                    {f"tests/test_{name}.py" for name in required}, set(plan["tests"])
                )

    def test_deleted_and_renamed_paths(self):
        data = b"R100\0old file.py\0new\nfile.py\0D\0removed.py\0"
        with patch.object(ci, "git", return_value=data):
            self.assertEqual(
                ci.changed_files(ROOT, "base", "head"),
                [("R-old", "old file.py"), ("R100", "new\nfile.py"), ("D", "removed.py")],
            )
        plan = ci.select(ROOT, [("R-old", "tests/test_old.py"), ("R100", "tests/test_io.py")])
        self.assertEqual(plan["tests"], ["tests/test_io.py"])
        self.assertTrue(ci.select(ROOT, [("D", "tests/test_old.py")])["full"])
        self.assertEqual(
            ci.select(ROOT, [("D", "pyfcirt/analysis/summary.py")])["tests"],
            ["tests/test_checks.py", "tests/test_summary.py"],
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
        for name in ("pyproject.toml", "pyfcirt/py.typed", "pyfcirt/_example_data/new.json"):
            self.assertTrue(ci.select(ROOT, [("M", name)])["package"])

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
