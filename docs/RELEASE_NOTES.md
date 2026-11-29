# Integration notes

## Changes made

- Imported tracked files from exact `JGH` snapshots into three separate modules, without modifying upstream repositories or copying their Git histories.
- Preserved original module documentation and code organization.
- Excluded binary artifacts, model weights, recordings, generated results, vendor manuals, local agent configuration, and development logs. The manifest records every exclusion; source images referenced by old experiment notes may therefore be absent.
- Added a root README and conversion, training, and deployment wrappers.
- Changed the deployment launcher's default policy root to the sibling `policy_learning` directory.
- Replaced the fixed `/home/msc/miniconda3/bin/conda` fallback in shell scripts with `conda`; `CONDA_BIN` remains configurable.
- Root conversion explicitly selects output/config paths and does not force overwrite. The inherited convenience converter still contains historical defaults and overwrite behavior; use `scripts/convert.sh` instead.

## Remaining work before public release

- Confirm contributor approval and licensing; choose a license only with appropriate authorization.
- Select exact paper task configurations, dataset versions, checkpoints, and seeds. The broad upstream experiment archive is retained for review, not claimed as a finished reproduction suite.
- Validate Windows builds, camera capture, RTOS control, dataset conversion, GPU training, and live deployment on the actual system.
- Confirm external RTOS/Simulink and calibration setup instructions are sufficient for other users.
- Review inherited machine-specific addresses and paths in legacy scripts/docs; the root wrappers do not make every historical script portable.
- Review remaining third-party source and local configuration material before publication.

Public repository: https://github.com/GuanhuaJi/haptic-policy-learning. This is a code snapshot, not a tagged software release. Static checks cannot establish that independently fetched branch tips are behaviorally compatible; the commits are pinned for the hardware integration review.

## Known inherited configuration issue

`policy_learning/src/policies/config/l4_single_stage_longer.json` contains comments that are invalid in strict JSON. It is not used by the unified FANUC workflow and is retained unchanged. See validation notes.
