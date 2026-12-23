# JSON schema

The JSON schema defines the nested structure of a QECX file: required and optional keys
(also called fields), the type and accepted set of values for each key, etc., in
accordance with the format specification. This page should be used as a reference when
unsure which keys and values to use. The more complex cross-field rules that a schema
cannot express are only defined in the [format specification](format_specification.md).
Validation checks every file against the schema of the newest format version the package
supports, whatever version the file declares; the declared version itself is subject to the
specification's [version rules](format_specification.md#top-level-and-versioning).

:::{note}
This page shows the schema of format version 0.2. Download the raw schemas:
{download}`qecx_v0.2.schema.json <../src/qecx/validation/schema/qecx_v0.2.schema.json>` and, for
format version 0.1, {download}`qecx_v0.1.schema.json <../src/qecx/validation/schema/qecx_v0.1.schema.json>`.
:::

% The schema document is distributed with the package; its own title is skipped in favour of this page's.

```{include} ../src/qecx/validation/schema/qecx_v0.2.schema.md
:start-line: 1
```
