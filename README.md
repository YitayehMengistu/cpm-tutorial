# Clinical Prediction Models

[Open the course website](https://yitayehmengistu.github.io/cpm-tutorial/)

The course teaches clinical prediction modelling in Stata, R and Python using a simulated pregnancy cohort. Start with A0 to set up the software and data, then use A1 to frame the prediction question. The full course covers binary and continuous outcomes, with worked results, downloadable scripts and reporting worksheets.

## Preview locally

Install [Quarto](https://quarto.org/docs/get-started/) and run this command from the repository root.

```bash
quarto preview
```

The [data dictionary](data/README.md) describes the synthetic cohort. Use the analysis CSV for modelling exercises and the truth CSV to compare predictions after fitting.

## Publish updates

Push changes to `main`. The GitHub Pages workflow renders the site and deploys it to the course address above. Render computational pages locally and commit their `_freeze/` results with the source pages.
