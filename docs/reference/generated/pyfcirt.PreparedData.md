# PreparedData

```{eval-rst}
.. autoclass:: pyfcirt.PreparedData
```

Read the prepared identities and arrays shared by construction and analysis.

Use [PreparedData.from_inputs()](pyfcirt.PreparedData.from_inputs.md) to
prepare design and response declarations, or access `model.prepared` after
preparing a model. Pass the same object to `fc.Model(prepared)` to start
another analysis with the same measurement settings and responses.

## Components

- `design` gives the ordered units, scales, entity labels and population groups.
- `cohort` gives the current person labels in `people` and group positions in `person_group`.
- `parameters` holds the canonical layouts, measurement bindings, population
  and fitted regressions. Look up a kind with `prepared.parameters.layouts["loading"]`.
- `observations` holds the purpose, administration, response rows, event index
  and encoded batches. Use `prepared.batches` for the current model bindings.

## Labelled views

- `coords` maps dimension names to primary labels such as person and trait IDs.
- `design_dataset` gives the entity and observation catalogues.
- `observed_data` gives recorded answers and administration state.
- `output_coords` gives auxiliary identities for parameter and observation axes.
- `result_metadata` supplies the design, categories, response support,
  parameter entries, uses and applicable fixed values for the result tree.
- `fixed_parameters` gives the calibration dataset when supplied, otherwise `None`.

## Notes

`annotate_coordinates(dataset, *, require=False)` attaches auxiliary labels using the dataset's
existing axes and returns a dataset in the same order. Unknown primary labels
and conflicting auxiliary coordinates raise `ValueError`. With `require=True`,
all applicable auxiliary coordinates must already be present. Use
`dataset.copy(deep=True)` before editing prepared data.

## Examples

```python
import pyfcirt as fc

example = fc.load_example("simulated_mirt", model="DichotomousIRT", n_persons=3)
prepared = fc.PreparedData.from_inputs(example.data)
print({axis: len(prepared.coords[axis]) for axis in ("person", "item", "trait")})
```

```text
{'person': 3, 'item': 8, 'trait': 1}
```

## See also

[PreparedData.from_inputs](pyfcirt.PreparedData.from_inputs.md) and the [coordinate contract](../parameter_contract.md).
