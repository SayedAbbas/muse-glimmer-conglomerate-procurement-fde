# Contributing

This repository is a synthetic FDE fine-tuning blueprint. Contributions should make the training data, held-out evaluation, or entity-scoped human review more realistic while keeping results reproducible.

## Start locally

Python 3.10+ is enough to generate data and run the contract checks; no model weights or GPU are needed.

```bash
python prepare.py
python -m unittest discover -s tests -v
```

## Good contribution areas

- Add synthetic procurement phrasing, especially ambiguous or adversarial notes, with split isolation checks.
- Add evaluation slices for subsidiary mix-ups, missing fields, abstention, and unsafe approval language.
- Add a customer-owned authorization adapter that checks the entity before any queue write.
- Compare the base model with an adapter on the held-out set, reporting hardware, run configuration, error cases, and costs.

Use fictional entities and identifiers only. Never include real invoices, tax IDs, credentials, or model weights. Keep training examples separate from held-out test cases. Do not claim training or improved performance without a run and measured results. The model normalizes records; approval and payment status remain outside its control. Include a focused test and a concise explanation of limitations with each PR.
