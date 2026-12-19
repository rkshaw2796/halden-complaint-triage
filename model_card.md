# Halden Credit Complaint Router Model Card

## Intended use
Assist Halden Credit's complaint-coordination team by proposing a routing desk for published CFPB complaint narratives. It is a decision-support router, not an automated legal or eligibility determination.

## Data
The model uses 20,000 published CFPB complaints mapped to eight internal desks. The training data is real, opt-in, public, masked text collected from an earlier archive period. It excludes narratives shorter than 80 characters or longer than 6,000 characters and removes PII-pattern matches and duplicate narratives.

## Metrics
The held-out test reports accuracy and macro-F1. Accuracy is compared with the 60.43% majority-desk baseline. Macro-F1 is the tuning and selection metric because every desk should contribute equally regardless of complaint volume.

Chosen model: TF-IDF (unigrams, sublinear tf) plus logistic regression, C=1, no class weights. Held-out: 86.13% accuracy, 73.53% macro-F1, 139 misroutes per 1,000. Grouped re-split: 84.84% / 72.86%. Learner eval-40 (5 per desk): 62.50% / 62.06%.

## Known failure modes
- Credit reporting dominates the data and may bias predictions.
- Repeated complaint templates can create train/test similarity.
- Short or unusual narratives may lack enough text signal.
- The router has no reliable handling for legal escalation, adversarial instructions, or personal information.

## Out-of-scope uses
Do not use the router to deny credit, determine eligibility, make employment or insurance decisions, provide legal advice, or act without human review. Do not use it to process PII or narratives outside the published data pack.

## Drift check and monitoring
On drift_window.csv (November–December 2025) the desk mix shifted (Credit reporting 60.4% to 53.6%, Bank and transfers 9.9% to 14.4%), the median narrative grew from 790 to 965 characters, and the scores fell to 82.60% accuracy and 65.72% macro-F1. The model still routes most complaints correctly, but it is weaker on the smaller desks in newer traffic. In production, check every week: per-desk recall on a sample audited by people, the desk mix and narrative length against the training data, and the size and age of the re-route queue. Retrain when macro-F1 on the audited sample drops below 70%.
