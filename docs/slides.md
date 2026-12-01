# CattleClass course presentation

The 18-slide deck is available as an [editable PowerPoint with speaker notes](submission/CattleClass-Presentation.pptx) and a [presentation PDF](submission/CattleClass-Presentation.pdf). The 14 main slides cover the six CS4045 topics in 10 minutes, including a short demo. Slides 15 through 18 are for questions.

## Main presentation

| Slide | Time | What to explain |
| --- | ---: | --- |
| CattleClass | 0:20 | Introduce the team and the visual recognition task. |
| Problem Definition | 0:35 | Define the single-photo input, supervised training labels, five breed classes and top-three output. |
| Novelty – Real Life Application | 1:35 | Start with a livestock keeper checking an uncertain breed entry. Show how the phone demo ranks three suggestions. Explain the contribution of the prototype and its grouped and photo-quality tests. Mention Eid briefly as another possible use. |
| Dataset | 0:50 | Follow the CID photo counts from the full archive to the grouped benchmark. Read the breed distribution and describe the recorded age and weight coverage. |
| How we prevent test leakage | 0:35 | Read one row of the five-fold diagram. Explain why linked photos stay together and how grouped validation controls early stopping. |
| Al-Emaan Cattle Farm | 0:45 | Credit the farm and show its photographed logo and three cattle-only crops. The team collected 115 photos and ran the classifier on 100 single-subject photos, including 43 clear side views. The farm photos stayed outside training. Verified labels are needed to score accuracy. |
| Implementation | 0:55 | Follow an uploaded image through preprocessing, the EfficientNet-B0 backbone and the new five-class head. Point out the original ImageNet head that was removed. |
| Train the head, then fine-tune | 0:40 | Explain which weights update in each stage, the learning rates, class weights and early stopping. |
| Performance Evaluation | 0:45 | Lead with balanced accuracy rising from 20.0% for always guessing Local to 58.0%. Fine-tuning raised macro-F1 from 0.453 to 0.500. Compare both top-1 scores and explain why a breed-balanced metric matters. |
| Breed strengths and errors | 0:45 | Read the row-normalized confusion matrix. The model correctly identified 101 of 122 Holstein cross photos. The highlighted cell shows 64 of 137 recorded Sindhi photos classified as Sahiwal. |
| Engineered Test Photos | 0:35 | Compare the effects of blur, darkening and occlusion on the same held-out photos. Strong darkening left macro-F1 at 0.477, while strong blur lowered it to 0.189. |
| What Grad-CAM Shows | 0:35 | Explain how score gradients weight the spatial feature maps. Inspect the overlay on an example photo outside CID. |
| Age and Weight as Regression | 0:30 | Explain the joint result and 22.72 kg average absolute weight error on CID. Show that the median-age baseline had lower error. Use the backup slide for the weight transfer check. |
| Ethical Considerations | 0:35 | Explain how to verify model suggestions, get permission for photography and handle the limits of the farm evidence. End the main talk here. |

Open the app before the talk. Follow the [pretrained setup](../README.md#run-the-research-demo) and launch it with `python demo.py --research`. Use a clear side-view photo you are allowed to share.

## Defending the novelty claim

- **What did the team add?** The team adapted EfficientNet-B0 to five CID labels, built a phone-browser workflow that ranks three breed suggestions, and compared frozen and fine-tuned models on the same animal-grouped folds. It also measured what happens when photo quality drops. EfficientNet-B0 and CID are published work. [EfficientNet paper](https://proceedings.mlr.press/v97/tan19a.html) · [CID paper](https://doi.org/10.1145/3542954.3543018) · [Evaluation report](report.md)
- **Why would someone use it?** At intake, a keeper can use the suggestions to decide which records to check or what to ask a handler. A model score ranks the five supported classes. Breed ancestry needs records or expert verification. Time savings and adoption would need a user study.
- **What did the photo-quality tests add?** Applying controlled changes to the same held-out photos showed that strong blur lowered macro-F1 from 0.500 to 0.189. This supports asking for a sharp photo or retaking a blurry one. [Engineered-test metrics](../results/metrics.csv)
- **Does it work beyond CID?** The team ran the released model on 100 single-subject photos from Al-Emaan Cattle Farm. That exercise demonstrates inference on a separate collection. Accuracy at the farm needs independently verified breed labels and animal IDs. The age and weight estimates remain research outputs. [Farm review](farm-review.md) · [Joint trait benchmark](../results/cid_joint.json)
- **Where does Eid fit?** It is a secondary example of the same workflow. A shopper could shortlist animals by breed and then confirm age, health and suitability with the seller or an experienced handler.

## Backup slides

| Slide | Use it to explain |
| --- | --- |
| How a Photo Becomes Model Input | How aspect-ratio-preserving padding and cropping produce a 224 × 224 input. |
| Inside EfficientNet-B0 | How a typical MBConv6 block expands channels, filters them, applies channel attention, and projects back. Explain the skip connection and how tensor dimensions change across the backbone. |
| Farm Predictions by Label | How often the model chose each class on the 100 single-subject photos and the overlapping subset of 43 clear side views. |
| Why External Validation Matters | Mean absolute error, and why the separate public Angus weight test helps check whether CID results transfer. |

## Sources

- [Course guidelines](submission/course-alignment.md) · [Farm review and aggregate outputs](farm-review.md)
- [CID data](data.md) · [Grouped folds](../results/cid_folds.csv) · [Keras model and Grad-CAM](../cattle_breed/model.py) · [EfficientNet paper](https://proceedings.mlr.press/v97/tan19a.html)
- [Breed and engineered-test metrics](../results/metrics.csv) · [Confusion matrix](../results/cid_cv_details.json) · [Joint results](../results/cid_joint.json) · [Public Angus weight check](../results/cowdatabase2_weight.json)
- The deck uses cattle-only crops from the collection and a crop of the Al-Emaan Cattle Farm logo from its photographed sign. The phone screenshots and Grad-CAM use a public-domain photograph by Keith Weller / USDA with the released models. [Public-domain photo](https://commons.wikimedia.org/wiki/File:Cow_female_black_white.jpg)
