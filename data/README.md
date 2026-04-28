# Data

This folder is optional now. The project uses the Central Bank API by default.

If you want to run in fallback CSV mode, put your Taiwan domestic rate series here as a CSV with at least these columns:

- `date`
- one rate column, such as `domestic_rate`

Example shape:

```text
date,domestic_rate
2020-01-01,1.25
2020-02-01,1.20
```

The fallback mode downloads the FX series from Yahoo Finance and the U.S. rate series from FRED.
