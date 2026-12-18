# Model configurations and study catalogue

Each supported backbone has an explicitly named YAML configuration whose
`backend` matches its filename:

- `chronos2.yaml`: frozen Amazon Chronos-2 checkpoint and inference settings.
- `timesfm3.yaml`: frozen Google TimesFM 3 checkpoint, source revision and adapter settings.
- `moirai11.yaml`: frozen Moirai 1.1-R Base, native patch size and fixed sampling policy.
- `toto313m.yaml`: frozen Datadog Toto 2.0-313M checkpoint, source revision and adapter settings.

All four contain the same temporal grouping settings. `window_periods` and
`bin_periods` are expressed in the dataset's native frequency. The runner applies
the frozen cohort manifest's window and bin size (52/2 weekly, 26/2 for UCI Weekly; 12/1 monthly).
Model-specific attention or decoding settings remain in the corresponding YAML.
The unused `threads` setting was removed; it had not configured runtime threads.

`catalog.json` lists the canonical dataset IDs, titles, frequencies, cohort sizes and
the v10 cohort directories.
