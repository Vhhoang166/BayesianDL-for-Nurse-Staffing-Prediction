# Folder-change record

This is a layout change, not a new research run.

- `migration.json`: every original file, its old and new location, its original
  SHA-256 hash, and the before/after hashes of text files updated for the layout.
- `validation.json`: checks that the moved files match the recorded hashes.
- `original_text_files.zip`: exact copies of files before their path updates.

The original experiment protocols, freeze records, numerical outputs, model files,
data, figures, and PDFs were not rewritten. Old paths in those historical records
are intentional. `layout_support.py` in Weeks 11 and 12 checks the actual files
against the original hash, or against the exact, recorded layout-only revision.
It does not replace the hash function or disable frozen-file checks.

The original delivery ZIPs are unchanged in each week's `archives/` folder.
