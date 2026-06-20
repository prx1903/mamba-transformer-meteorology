# Data Sources

Project: **Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation**

The project supports real-data experiments only from legally documented sources. Raw datasets are not included in the repository.

## Selected Default Source

| Dataset | Source URL | Access | Terms | Target Used | Submission Status |
|---|---|---|---|---|---|
| Open-Meteo Historical Weather API | https://open-meteo.com/ | HTTPS API, no key for free non-commercial use | API data under CC BY 4.0 with attribution and rate limits | `target_temperature_next` | Selected |

Open-Meteo is selected because the terms are visible, no private token is required for the free non-commercial API, and the data matches the meteorological scope of the project.

- Terms: https://open-meteo.com/en/terms
- Access: HTTPS API, no API key for the free non-commercial service.
- License/terms: API data under CC BY 4.0; free API use is limited by rate limits and non-commercial terms.
- Attribution: Required.
- Target type in this project: `weather_only`.

The project downloader requests hourly temperature, humidity, wind speed, surface pressure, and precipitation. The preprocessing script creates `target_temperature_next` from the next observed timestamp.

## Final Target Decision

The default target is `target_temperature_next`, a next-step observed weather variable. It is used only for meteorological time-series modeling and threshold-derived proxy classification.

## Not Selected for Submission

Kaggle and electricity-system datasets are not used in the final submitted experiment. They require separate license, provenance, and target-review work before they could be used responsibly.

## Conditional Secondary Source

**Open Power System Data time-series package**

- URL: https://data.open-power-system-data.org/
- Dataset: Time series package, load/wind/solar/prices in hourly resolution.
- Access: Direct documented CSV downloads.
- Target types: `load`, `demand`, or `generation`.
- Limitation: OPSD notes that some data can be subject to primary-owner rights.

Use OPSD only after documenting the exact package version, citation, selected columns, and primary-source limitations in the experiment report.

## Kaggle Policy

Kaggle datasets are not automatically downloaded. A Kaggle dataset is acceptable only if:

- the dataset license is visible and permissive,
- upstream provenance is documented,
- credentials are handled through Kaggle's standard local configuration,
- no private API key is committed,
- the report cites the dataset URL, license, and usage limitations.

If the license or upstream rights are unclear, reject the dataset.

## Claim Boundary

The prepared target is a next-step observed weather variable. It must not be used for voltage prediction, deployment readiness, safety behavior, real event detection, or broad architecture-superiority claims.
