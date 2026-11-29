# Configuration

`local.env.example` documents wrapper overrides. Copy it to `local.env` and edit locally; do not commit machine-specific settings.

The root converter generates `generated/fanuc_haptic.json` from the observed dataset, including feature dimensions. Prefer this generated configuration to the inherited `policy_learning/src/policies/config/fanuc_haptic_1s.json`, whose data path is a development example.

`policy_learning/src/policies/config/` and `policy_learning/experiment/` retain upstream configurations and experiment code for review. They include historical settings and absolute lab paths. Choosing the final per-task paper configuration still requires matching dataset, force modality, history lengths, action encoding, and checkpoint. Do not substitute one experiment's configuration for another.
