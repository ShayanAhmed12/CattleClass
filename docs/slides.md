# CattleClass course presentation

The 19-slide deck is available as an [editable PowerPoint with speaker notes](submission/CattleClass-Presentation.pptx) and a [presentation PDF](submission/CattleClass-Presentation.pdf). The 15 main slides cover the six CS4045 topics in 10 minutes, including the demo. Slides 16 through 19 are for questions or a longer presentation.

## Main presentation

| Slide | Time | What to explain |
| --- | ---: | --- |
| CattleClass | 0:25 | Introduce the team and the visual recognition task. |
| Problem definition | 0:30 | Training uses photos with known labels. At inference, the model gets only RGB pixel values. |
| Novelty and real-life application | 1:25 | Show the Gradio demo and explain how a keeper might check the top three suggestions against records. |
| Dataset | 0:30 | Explain CID, the photo and animal counts, and why near-duplicates matter. |
| Local dominates the dataset | 0:30 | Read the class distribution chart and explain why overall accuracy can favour a common breed. |
| How we avoid test leakage | 0:35 | Read a row of the fold diagram. Explain how we keep linked photos together and hold out each group once. |
| From a photo to model input | 0:35 | Compare the original, padded and cropped images. Explain why training varies the crop. |
| Implementation | 0:40 | Follow pixels through convolution, pooling and softmax to the five breed scores. |
| Transfer learning in two stages | 0:55 | Explain what changes when the backbone is frozen or unfrozen. Connect class weights and early stopping to the training loss. |
| Performance evaluation | 0:45 | Compare three methods on the same test folds. Explain why macro-F1 gives each breed equal weight. |
| Read the confusion matrix | 0:35 | Trace the Sindhi row and compare correct predictions with mistakes to Sahiwal. |
| What Grad-CAM shows | 1:00 | The gradients for a chosen breed score weight the spatial feature maps. Use the overlay to inspect influential regions. |
| Engineered and hand-collected tests | 0:30 | Compare the scored CID robustness test with the unlabelled farm photo review. |
| Age and weight as regression | 0:30 | Explain the three targets and why the median-age baseline matters. |
| Ethical considerations | 0:35 | Explain how to check suggestions, give the field evidence limit, handle identifiable photos, and disclose AI assistance. End the main talk here. |

Open the app before the talk. Follow the [pretrained setup](../README.md#run-the-research-demo) and launch it with `python demo.py --research`. Use a clear side-view photo you are allowed to share.

## Backup slides

| Slide | Use it to explain |
| --- | --- |
| How a filter makes a feature map | A worked example of weight sharing and average pooling. |
| How training updates the model | Cross-entropy, gradients, Adam, and the learning-rate change during fine-tuning. |
| How image quality changed the scores | Controlled blur, darkening, and occlusion. The four images illustrate the treatments. The scores come from the held-out CID folds. |
| Age and weight need more evidence | Mean absolute error, the age baseline, and the separate public Angus weight check. |

## Sources

- [Course guidelines](submission/course-alignment.md) · [Farm review and aggregate outputs](farm-review.md)

- [CID data and folds](data.md) · [Keras model and Grad-CAM implementation](../cattle_breed/model.py) · [Training and evaluation methods](report.md)
- [Breed metrics](../results/metrics.csv) · [Confusion matrix](../results/cid_cv_details.json) · [Joint results](../results/cid_joint.json) · [Separate public Angus weight check](../results/cowdatabase2_weight.json)
- The illustrative photo is public-domain photography by Keith Weller / USDA. The demo screenshot and Grad-CAM overlay are real outputs from the published models using that photo, which is outside CID. The diagram with small integer matrices is a teaching example. [Cover photo source](https://commons.wikimedia.org/wiki/File:Cow_female_black_white.jpg)
