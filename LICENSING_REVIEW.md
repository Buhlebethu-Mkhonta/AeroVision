# Licensing Review

## Current Findings

### AeroVision Application Source

The repository has no source-code `LICENSE` file, and `pyproject.toml` does not declare a license. The project licence decision remains pending confirmation of the rights holder and intended terms. No licence is assigned by this review.

### Ultralytics Software

The upstream Ultralytics repository currently publishes its software under AGPL-3.0 and offers a separate Enterprise licensing option. AGPL-3.0 is a strong copyleft licence with source and network-use provisions; the upstream licensing page describes Enterprise licensing for certain proprietary, commercial, SaaS/API, and other deployments. AeroVision depends on Ultralytics, so the intended distribution and service use must be reviewed against the applicable upstream terms. This summary is not legal advice or approval. Verify the licence version and terms applicable to the exact dependency version and deployment before release.

### VisDrone Dataset

The model is described as VisDrone-trained, but the exact dataset release, source, applicable licence/terms, attribution requirements, and permitted uses have not been established. Do not infer the dataset terms from its public availability or from the software licence.

### Trained Model

The creator, ownership chain, checkpoint ancestry, training-data inputs, and rights in `models/visdrone_person_vehicle_pilot.pt` are unknown. Permission to use or redistribute the trained weights, including in Git or Docker images, has not been established. The model is therefore excluded from Git tracking and is not included in a clean repository checkout. Ultralytics software terms and dataset terms do not by themselves establish this checkpoint's ownership or redistribution permission.

### Sample Media and Other Dependencies

Source and redistribution permissions for `data/samples/` image/video assets need independent confirmation. Python packages and system components such as FFmpeg/OpenCV have separate licences; produce an inventory for the exact locked packages and distribution artifacts before redistribution.

## Required Decisions and Evidence

1. Confirm the application source rights holder and decide the project licence; add a root `LICENSE` only after evaluating obligations, including the Ultralytics dependency.
2. Review the current Ultralytics AGPL-3.0 terms and Enterprise option for the actual source distribution and hosted/API use; get qualified legal advice where needed.
3. Identify the exact VisDrone dataset version and all training inputs, review their terms, and document attribution and derivative-model constraints.
4. Confirm model authorship, checkpoint ancestry, ownership, and explicit permissions for local use and any Git, container, or hosted distribution.
5. Establish source and redistribution rights for each sample-media asset.
6. Produce a dependency and bundled-binary licence inventory for the intended release artifact.

## Status

The project licence decision and all unresolved rights questions above remain pending. This review is an issue log, not legal approval. Do not infer permission from public availability, repository visibility, or successful use of the model.

## References

- [Ultralytics upstream licence](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)
- [Ultralytics licensing information](https://www.ultralytics.com/license)
