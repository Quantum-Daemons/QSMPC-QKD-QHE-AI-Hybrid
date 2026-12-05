// The names a visitor reads for the registry's models (Round 86).
//
// A model's label runs to 80 characters, too long for a tab, a table cell or a canvas step (the owner's choice of
// 2026-11-13), and its registry key is an identifier, not a name: `telecom_ids.qml` has held a random forest since
// 033bf48, so the published-figures card and the canvas showed a quantum model's name for a classical one. The page
// names each model by the title below (the owner's choice of 2026-12-02); the key stays where it identifies an artifact:
// the records, the tests, the Hub repository and, beside the name, the run's log.

import type { ModelSpec } from "./config";
import { replacementOf, siteFileModelName } from "./pageEncryptedModels";

export const SHORT_TITLE: Readonly<Record<string, string>> = {
  "finance_aml.gnn": "Multi-PNA+EU, IBM's protocol", "finance_aml.gnn_causal": "Multi-PNA+EU, causal protocol",
  "finance_aml.gbm": "Gradient boosting", "finance_aml.student": "Linear student (replaced)",
  "finance_aml.mlp_large": "MLP (CKKS and MPC)", "finance_aml.gnn_compact": "Compact GNN (CKKS and MPC)",
  "genomics.prs": "Polygenic risk score",
  "medical_fl.resnet18": "ResNet-18", "medical_fl.resnet50": "ResNet-50", "medical_fl.student": "CKKS student",
  "medical_fl.square_student": "Square student (fully encrypted)",
  "medical_fl.nodule3d_square_student": "3D nodule student (fully encrypted)",
  "medical_fl.encoder_square_head": "Client encoder, square head",
  "medical_fl.cxr_fedavg": "Chest X-ray FedAvg (ResNet-18)",
  "satellite_comms.telemanom": "Telemanom LSTM", "satellite_comms.student": "Forecaster student",
  "satellite_comms.opssat": "OPS-SAT detector", "satellite_comms.opssat_student": "OPS-SAT student",
  "telecom_ids.transformer": "Transformer IDS", "telecom_ids.qml": "Random forest (QKD attacks)",
  "telecom_ids.nidd": "5G-NIDD classifier", "telecom_ids.nidd_federated": "Federated 5G-NIDD detector",
  "telecom_ids.student": "CKKS student",
};

/** A model's short name, or its label cut to 32 characters when the table has none, so a new model still gets a name. */
export const shortTitle = (spec: Pick<ModelSpec, "key" | "label">): string =>
  SHORT_TITLE[spec.key] ?? (spec.label.length > 32 ? `${spec.label.slice(0, 31)}...` : spec.label);

/** The short name for a registry key alone (a run's metrics carry the key, not the spec); for a site-file network the
 *  page encrypts, its declared label, since the registry does not hold it; the key when none is set. Without the second,
 *  the captions that print a name and then the key read "finance_aml.square_network (finance_aml.square_network)" (the
 *  content review of the other pages, 2026-12-05). */
export const nameOfKey = (key: string): string => SHORT_TITLE[key] ?? siteFileModelName(key) ?? key;

/** How a page names a registry model where it lists models by their labels (the Published model select, a model's
 *  block, the WebGPU table): the registry label, or the short name when the page no longer encrypts the model, which says
 *  it was replaced. Finance's linear student kept "CKKS-linear fraud student" in those places after the owner's re-check
 *  of 2026-12-03 had renamed its tab (the batch 28 preview and the content review of 2026-12-04). */
export const nameOnPage = (usecase: string, spec: Pick<ModelSpec, "key" | "label">): string =>
  replacementOf(usecase, spec.key) ? shortTitle(spec) : spec.label;
