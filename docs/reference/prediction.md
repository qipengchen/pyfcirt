# Prediction and model checks

Use prior prediction to examine the implications of priors and posterior
prediction to compare replicated and observed answers. Use
`chi_ppp()` for a categorical Pearson check and `log_likelihood()` for
pointwise densities. Stored log likelihood is reusable only when its
`posterior_run_id` matches the current posterior and its sample and observation
labels match. Posterior state selection and forward sampling use independent
streams derived from `random_seed`. Match the data and observation units when comparing models.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~pyfcirt.parameter_point
   ~pyfcirt.prior_predictive
   ~pyfcirt.posterior_predictive
   ~pyfcirt.predictive_view
   ~pyfcirt.log_likelihood
   ~pyfcirt.chi_ppp
   ~pyfcirt.residuals
   ~pyfcirt.plot_ppp
   ~pyfcirt.waic
   ~pyfcirt.dic
```
