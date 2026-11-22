# Contributing

Issues and pull requests are welcome, especially:

- **Scanner tests.** If you run `study/results/lowfield_mrf_50mT.seq` (or your own design) on a low-field system, please open an issue with what you found.
- **Published schedules** to compare against (FISP-MRF, OPTIMUM, low-field protocols).
- **Physics additions:** slice profiles, B0 effects, other sequence types (bSSFP-MRF), undersampled readouts.

Development setup:

```bash
pip install -e ".[dev]"
pytest -q
```

Please keep new code covered by a test, and keep tests fast (the whole suite runs in about 15 s on a laptop CPU).
