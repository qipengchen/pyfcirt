"""Bayesian forced-choice analysis with native PyMC graphs and JAX kernels."""

from importlib.metadata import version as _distribution_version

# Apply precision defaults before numerical model components are imported.
from pyfcirt.config import set_platform

# isort: split

from pyfcirt.analysis.checks import chi_ppp, residuals
from pyfcirt.analysis.coefficients import coef
from pyfcirt.analysis.comparison import dic, waic
from pyfcirt.analysis.information import information
from pyfcirt.analysis.inputs import parameter_point
from pyfcirt.analysis.observed import data_coverage, response_counts, response_data
from pyfcirt.analysis.prediction import (
    log_likelihood,
    posterior_predictive,
    predictive_view,
    prior_predictive,
)
from pyfcirt.analysis.reliability import (
    empirical_reliability,
    information_reliability,
    reliability,
)
from pyfcirt.analysis.traits import trait_summary
from pyfcirt.covariates.specification import Regression, RegressionOptions
from pyfcirt.data import (
    CategoryScale,
    ComparisonColumn,
    ExampleData,
    FCInput,
    ItemInput,
    PreparedData,
    ResponseTable,
    UnitIntervalScale,
    generation_schedule,
    load_example,
)
from pyfcirt.inference import sample_gtum
from pyfcirt.model import Model
from pyfcirt.models import (
    GGUM,
    GPCM,
    GTUM,
    MGPPM,
    TIRT,
    DichotomousIRT,
    GGUMRank,
    IdentificationWarning,
    PopulationSpec,
    TIRTRank,
    TwoPLRank,
)
from pyfcirt.plotting import plot_ppp, plot_response_distribution, plot_ridge
from pyfcirt.scoring import score, score_model
from pyfcirt.scoring.approximation import PosteriorApproximation
from pyfcirt.simulation import simulate

__version__ = _distribution_version("pyfcirt")

__all__ = [
    "set_platform",
    "Model",
    "PreparedData",
    "Regression",
    "RegressionOptions",
    "IdentificationWarning",
    "PopulationSpec",
    "PosteriorApproximation",
    "MGPPM",
    "TwoPLRank",
    "GGUMRank",
    "TIRT",
    "GTUM",
    "TIRTRank",
    "DichotomousIRT",
    "GPCM",
    "GGUM",
    "CategoryScale",
    "ComparisonColumn",
    "FCInput",
    "ExampleData",
    "ItemInput",
    "ResponseTable",
    "UnitIntervalScale",
    "generation_schedule",
    "load_example",
    "data_coverage",
    "response_data",
    "response_counts",
    "coef",
    "trait_summary",
    "parameter_point",
    "posterior_predictive",
    "prior_predictive",
    "predictive_view",
    "log_likelihood",
    "chi_ppp",
    "residuals",
    "information",
    "reliability",
    "empirical_reliability",
    "information_reliability",
    "waic",
    "dic",
    "plot_ppp",
    "plot_response_distribution",
    "plot_ridge",
    "score",
    "score_model",
    "sample_gtum",
    "simulate",
]
