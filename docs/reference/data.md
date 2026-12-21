# Data and design

Declare what each block or item measures and how the answers are stored.
Register your tables with [`model.add_fc()`](generated/pyfcirt.Model.md#add-a-forced-choice-response-table)
or [`model.add_items()`](generated/pyfcirt.Model.md#add-an-individual-item-response-table),
then call [`model.prepare()`](generated/pyfcirt.Model.md#prepare-data).

## Examples and data summaries

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~pyfcirt.load_example
   ~pyfcirt.data_coverage
```

## Design and response options

You can supply a design as a table, a design string or a dictionary. In an
FC design dictionary, `blocks` lists the statements in presentation order.
The separate `blocks=` argument to `add_fc()` or `FCInput()` sets options by
block ID, for example `blocks={"B2": {"model": "TwoPLRank"}}`. For items,
use `items={"I3": {"model": "GPCM", "categories": (0, 1, 2)}}`.
Bracketed declarations such as `[TwoPLRank, pick]` belong inside design strings.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~pyfcirt.CategoryScale
   ~pyfcirt.UnitIntervalScale
   ~pyfcirt.ComparisonColumn
   ~pyfcirt.ExampleData
```

## Explicit inputs and prepared data

`FCInput` and `ItemInput` let you assemble input declarations separately and
pass them to `model.prepare()`. Use `PreparedData.from_inputs()` if you need
the prepared data independently of the model. The result contains
`design`, `cohort`, `parameters` and `observations`. Pass it to `fc.Model(prepared)`
to reuse those bindings. See the [parameter and coordinate contract](parameter_contract.md)
for the labelled views and the relationships between entries and units.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   ~pyfcirt.FCInput
   ~pyfcirt.ItemInput
   ~pyfcirt.ResponseTable
   ~pyfcirt.PreparedData
   ~pyfcirt.PreparedData.from_inputs
   ~pyfcirt.generation_schedule
```
