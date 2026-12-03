# Documents and files

A {py:class}`~qecx.QECXDocument` is the typed, editable model of one QECX file's content:
it loads, validates, edits and saves files. {py:func}`~qecx.load_qecx` reads a file into
a read-only {py:class}`~qecx.QECXFile` instead, and {py:func}`~qecx.dump_qecx` writes a
document.

```{eval-rst}
.. currentmodule:: qecx

.. autosummary::
   :toctree: .

   QECXDocument
   qecx_creator
   load_qecx
   dump_qecx
   QECXFile
```
