# Changelog

Notable changes to the `python-qecx` package, release by release, newest first. The
entries follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the package
version follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Changes not yet released go under `## [Unreleased]` at the top; the first change after a
release adds that heading. At a release, it becomes `## [X.Y.Z] - YYYY-MM-DD`, with a
link reference to the release at the end of this file. Later releases list their changes
under Added, Changed, Fixed and Removed, and name the format versions they read and write.

## [Unreleased]

### Added

- Format version 0.2, which adds the optional top-level field `required_features`. The package
  reads format versions 0.1 and 0.2.
- Validation reports an error when the declared version is older than the version that introduced
  a format feature the document uses. Whatever version is declared, it also reports an error when
  `required_features` is not an array of unique strings, names a feature the package does not
  know, or does not list exactly the features the document uses that a reader must understand.
- `QECXDocument.load`, `loads` and `from_dict` refuse a document whose `required_features` is not
  a list of strings or names a feature the package does not know. With `validate=False` they
  raise `QECXLoadError`. `load_qecx` with `validate=False` still reads such a document for
  display, and the viewer's summary and HTML view name the unknown features.
- `minimum_version` returns the lowest format version that covers every format feature a
  document uses, and `required_features` returns the names of the used features that a reader
  must understand. Both take the document as a dictionary, so tools that write QECX files
  without `QECXDocument` can set `qec_version` and `required_features` with them.

### Changed

- Written documents declare the lowest format version that covers the format features they
  use, instead of the newest version the package supports; a document that uses none declares
  0.1. Features that a reader must understand are listed in the top-level field
  `required_features`, which is left out when there are none. This applies to
  `QECXDocument.save`, `dumps` and `to_dict`, and to `dump_qecx`.
- `CURRENT_QECX_VERSION` is now `"0.2"`. Tools that write it into `qec_version` should write the
  result of `minimum_version` instead, so that documents using no 0.2 feature still declare 0.1.

## [0.1.1] - 2026-12-10

### Fixed

- Loading and saving documents no longer slows down about tenfold under openqasm3 1.0.2, whose
  parser takes a slow path on every gate call. The package now excludes that release.

## [0.1.0] - 2026-12-03

Initial release.

Reads and writes format version 0.1.

[0.1.1]: https://github.com/haiqu-ai/qecx/releases/tag/v0.1.1
[0.1.0]: https://github.com/haiqu-ai/qecx/releases/tag/v0.1.0
