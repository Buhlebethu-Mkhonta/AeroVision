# Licensing Review

## Current Findings

- The repository does not include a source-code license, and `pyproject.toml` does not declare one. The application source therefore remains pending an explicit rights-holder and license decision. No license has been assigned by this review.
- `models/visdrone_person_vehicle_pilot.pt` is a custom trained model, but its creator, ownership chain, training-data provenance, and redistribution terms are not documented here. Its presence in the repository or Docker image does not establish permission to redistribute it.
- The README identifies the model as VisDrone-trained. The exact dataset release, source URLs, applicable dataset terms, any annotations or supplemental datasets, and whether those terms permit model-weight distribution or commercial/public demonstration use are unknown.
- Sample media in `data/samples/` also needs provenance and redistribution terms confirmed independently of the model.
- Python and system dependencies have their own licenses. Review the exact locked package versions and the FFmpeg/OpenCV distribution used for each release; this file is not a third-party notice inventory.

## Required Decisions and Evidence

1. Confirm the application source-code rights holder(s) and choose an intended license, or explicitly keep the source unlicensed. Add a root `LICENSE` only after that decision.
2. Record who created and owns the model, whether any contributor or employer rights apply, and whether the model was modified from another checkpoint.
3. Identify every training dataset and version, obtain the applicable license/terms and attribution requirements, and establish that training and redistribution of derived weights are permitted.
4. Confirm whether the trained weights themselves may be distributed in Git, Docker images, and public demos. Until confirmed, do not treat the model as redistributable.
5. Establish source and permission records for sample image/video assets.
6. Produce a dependency and bundled-binary license inventory for the intended distribution format.

## Status

Pending rights-holder confirmation and evidence above. Do not infer permission from public availability, repository visibility, or successful use of the model.
