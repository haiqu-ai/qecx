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

- Support for format version 0.2, which adds the optional field `required_features`: the format
  features a reader must know to use the file. `QECXDocument` refuses a file that lists an unknown one.
- `minimum_version` and `required_features`, for tools that write QECX files without `QECXDocument`.

### Changed

- Saved files declare the lowest format version they need instead of the newest supported one.

## [0.1.1] - 2026-12-10

### Fixed

- Loading and saving documents no longer slows down about tenfold under openqasm3 1.0.2, whose
  parser takes a slow path on every gate call. The package now excludes that release.

## [0.1.0] - 2026-12-03

Initial release.

Reads and writes format version 0.1.

[0.1.1]: https://github.com/haiqu-ai/qecx/releases/tag/v0.1.1
[0.1.0]: https://github.com/haiqu-ai/qecx/releases/tag/v0.1.0
