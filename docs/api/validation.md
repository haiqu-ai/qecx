# Validation

Validation of a QECX file's content against the JSON schema and the format's semantic
rules. Validation returns its findings as {py:class}`~qecx.ValidationError` values instead
of raising them.

```{eval-rst}
.. currentmodule:: qecx

.. autosummary::
   :toctree: .

   validate_qecx
   validate_qecx_file
   QECXSemanticValidator
   ValidationError
   DecoderConfigValidator
   CURRENT_QECX_VERSION
   minimum_version
   required_features
```
