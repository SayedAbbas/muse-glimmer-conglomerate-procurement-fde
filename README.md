# Muse Glimmer FDE lab: procurement exceptions across a conglomerate

Three subsidiaries receive purchase orders, invoices, and capital requests through different systems. Their notes use local abbreviations: `ASL / PO ... vs inv ...`, `AEPL / GSTIN blank`, `AML / capex without budget line`. A group procurement team wants a common exception record without centralizing payment authority or leaking one subsidiary's data to another.

This repository fine-tunes **Meta's open-weight Muse Glimmer 30B** for a narrow task: convert a messy procurement note into structured JSON. It includes synthetic training data, a QLoRA configuration, held-out evaluation, and a deterministic review-queue boundary. It is an FDE case study of fitting an open model to customer-specific terminology, then proving its limits before a rollout.

For a different FDE problem using hosted Muse Spark without fine-tuning, see the [field-service deployment lab](https://github.com/SayedAbbas/meta-muse-field-service-fde).

## Example

Input: `ASL / PO PO-00108 vs inv INV-00108: Rs 42000 diff, vendor V-011.`

Desired model output:

```json
{"entity":"Atlas Steel","exception_type":"po_invoice_amount_mismatch","invoice_id":"INV-00108","po_id":"PO-00108","vendor_code":"V-011","amount_inr":42000}
```

The `amount_inr` field is the amount stated in the note; for a mismatch, it represents the stated difference. The model does not calculate contract liability, verify an invoice, approve a vendor, or release a payment.

```mermaid
flowchart TD
    N["Subsidiary note"] --> A["Authenticated entity scope"]
    A --> M["Glimmer base or QLoRA adapter"]
    M --> V["Schema and source validation"]
    V --> Q["Entity-owned review queue"]
    Q --> H["Human finance decision"]
```

`route.py` demonstrates the boundary: it rejects an entity mismatch and sends only schema-valid records to a review queue. It never changes payment status. In a real system, identity and entity membership come from a verified token and authoritative ERP entitlements, not from a model output or user-supplied `authorized_entity` string. Model-extracted entity is checked against that authoritative scope.

## Reproduce the data and CPU checks

Python 3.10+ is enough to prepare data and run tests:

```bash
python prepare.py
python -m unittest discover -s tests -v
python audit_dataset.py
```

`prepare.py` generates **600 training, 120 validation, and 120 held-out test** conversations with a fixed seed. `data/sample.jsonl` shows representative records; the full generated JSONL files are ignored by Git. The test split uses different phrases and subsidiary names rather than the training abbreviations, with disjoint invoice and PO IDs. A few notes include a malicious request to approve a payment; the gold output ignores it. These are invented companies and transactions, with no real financial data.

`audit_dataset.py` checks row counts, label coverage, split-wide invoice/PO ID and note uniqueness, and adversarial-note counts. This audit validates the synthetic data contract; it does not prove model quality or real-world representativeness.

The data generator validates the pipeline, not model quality. A customer pilot needs SME-labeled historical notes, representative subsidiaries and vendors, deduplication by document/case lineage, and a separate holdout by time, subsidiary, and writer. Do not train on raw confidential invoices without legal, privacy, and retention review.

## Fine-tune Muse Glimmer

Meta's [Muse Glimmer post-training guide](https://dev.meta.ai/docs/muse-glimmer/post-training) reports the Axolotl 0.19.0 QLoRA recipe verified on **one H100**. `glimmer-qlora.yaml` adapts [Meta's reference config](https://github.com/meta-models/meta-oss-cookbook/blob/main/muse-glimmer/post-training/sft/axolotl/configs/muse-glimmer-30b-qlora.yaml) to this text-only dataset. It pins the same model revision, trains assistant turns, freezes the base and vision components, and limits examples to 512 tokens. Install the CUDA/PyTorch/Axolotl/FlashAttention/cut-cross-entropy stack using Meta's documented steps on a supported GPU host. Obtain the weights separately and check the model license; neither weights nor adapters are in this repo.

After `python prepare.py`, run a bounded smoke training job:

```bash
axolotl train glimmer-qlora.yaml \
  --max-steps 2 --gradient-accumulation-steps 1 \
  --eval-strategy no --save-strategy steps --save-steps 2
```

Then run `axolotl train glimmer-qlora.yaml` without overrides. Monitor validation loss and stop when it no longer improves. The adapter and cached training outputs stay under ignored local paths. The configuration sets W&B offline and disables model artifact upload. **GPU training and checkpoint reload have not been executed for this portfolio example.**

## Compare base and tuned model

`infer.py` uses the same pinned base checkpoint and quantization for both runs. Replace `ADAPTER_DIR` with the final PEFT adapter path from Axolotl:

```bash
python infer.py --output predictions/base.jsonl
python infer.py --adapter ADAPTER_DIR --output predictions/tuned.jsonl
python score.py --predictions predictions/base.jsonl
python score.py --predictions predictions/tuned.jsonl
```

The scorer measures JSON schema validity, exact record match, exception-type accuracy, unsupported extracted slots, and exact match by exception type. Compare errors per subsidiary and unseen phrase family as well. Run a general-capability regression set before promoting an adapter. **No base-versus-tuned score is asserted** because no GPU inference has been run.

## FDE rollout gates

1. **Baseline:** test an untuned model and deterministic extraction on labeled notes. Fine-tune only if local abbreviations and phrasing create a measured gap.
2. **Integrate:** map entity identities, source record IDs, ERP entitlements, queue ownership, and policy version. Keep the adapter and training corpus scoped to approved data use.
3. **Shadow:** compare base and adapted outputs on untouched cases. Have procurement SMEs adjudicate ambiguous notes and unsupported fields.
4. **Release:** require zero cross-entity queue writes and zero payment actions in acceptance tests. Set explicit thresholds for schema validity, type accuracy, and unsupported slots before supervised use.
5. **Operate:** capture model, adapter, schema, and dataset versions with each reviewed record. Measure overrides, drift by subsidiary, latency, and cost; roll back the adapter if quality degrades.

This is an independent synthetic demonstration, not a product of Meta or a real conglomerate.
