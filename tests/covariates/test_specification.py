"""Regression declarations, formula syntax and option validation."""

import pandas as pd
import pymc as pm
import pytest

import pyfcirt as fc
from pyfcirt.covariates.design import fit_design
from tests.factories.inputs import item_input


@pytest.mark.parametrize("formula", ["log(age)", "age ** 2", "age - site", "age / site"])
def test_formula_syntax_requires_explicit_feature_columns(formulae, formula):
    people = pd.DataFrame({"pid": [1, 2], "age": [10.0, 30.0], "site": ["A", "B"]})
    with pytest.raises(ValueError, match="Regression formulas"):
        fit_design(fc.Regression(formula, people, id="pid"), people[["pid"]])


def test_direct_fit_reports_malformed_formula_as_value_error(formulae):
    people = pd.DataFrame({"pid": [1, 2], "site": ["A", "B"]})
    with pytest.raises(ValueError, match="Invalid regression formula syntax"):
        fit_design(fc.Regression("site +", people, id="pid"), people[["pid"]])


@pytest.mark.parametrize(
    "options, error",
    [
        ({"formula": 1}, TypeError),
        ({"formula": " "}, ValueError),
        ({"id": ["id"]}, TypeError),
        ({"id": ()}, ValueError),
        ({"id": ("id", "id")}, ValueError),
        ({"center_predictors": 1}, TypeError),
        ({"deviation_noncentered": 1}, TypeError),
        ({"priors": []}, TypeError),
        ({"priors": {"": pm.Normal.dist()}}, ValueError),
        ({"priors": {"x": "Normal"}}, TypeError),
        ({"parameter_residual_sd": "1"}, TypeError),
        ({"parameter_residual_sd": 0}, ValueError),
    ],
)
def test_regression_declaration_rejects_invalid_contracts(options, error):
    arguments = dict(formula="x", data=pd.DataFrame({"id": [1, 2], "x": [0, 1]}), id="id")
    with pytest.raises(error):
        fc.Regression(**(arguments | options))


@pytest.mark.parametrize(
    "option", ["statement_data", "item_data", "pair_data", "id_columns", "regression_options"]
)
def test_factory_rejects_unused_regression_settings(option):
    with pytest.raises(ValueError, match="require regressions"):
        fc.PreparedData.from_inputs(
            item_input(pd.DataFrame({"item_id": ["a"], "trait": ["A"]})), **{option: {}}
        )
