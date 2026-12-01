# CattleClass course presentation

Use the [editable PowerPoint with speaker notes](submission/CattleClass-Presentation.pptx) or the [presentation PDF](submission/CattleClass-Presentation.pdf). The deck follows the six CS4045 presentation topics. The suggested timing is 9 minutes 30 seconds, including the live demo.

| Slide | Time | What to explain |
| --- | ---: | --- |
| CattleClass | 0:25 | Introduce the team and the visual recognition task. |
| Problem definition | 0:40 | Training uses photos with known labels. At inference, the model gets only the photo. |
| Novelty and real-life application | 1:20 | Explain what the project contributes. Show how a keeper can use the app to narrow down which breed to check. |
| Dataset | 0:55 | Split by animal and near-duplicate groups so similar photos stay together. Hold out each group once across five folds. |
| Implementation | 1:00 | A convolution detects patterns across the photo. Pooling summarises each feature map. Softmax gives five relative scores that sum to one. |
| Transfer learning in two stages | 1:05 | Explain what changes when we freeze or unfreeze the backbone. Use class weights to explain why a rarer breed contributes more to the training loss. |
| Performance evaluation | 1:05 | Compare the majority baseline, frozen backbone and fine-tuned model on the same test folds. Explain why macro-F1 is useful with imbalanced classes. |
| Explaining model errors | 1:10 | Contrast what the confusion matrix counts with what Grad-CAM shows. Explain that Grad-CAM weights feature maps with gradients from a chosen breed score. |
| Age and weight as regression | 0:45 | Breed is a category. Age and weight are numbers. Give the joint criteria and be clear about the median-age baseline. |
| Ethical considerations | 1:05 | Give the field-testing limitation, the human check and the rules for handling photos. Invite questions. |

Open the app before the talk. Follow the [pretrained setup](../README.md#run-the-research-demo) and launch it with `python demo.py --research`. Use a clear side-view photo you are allowed to share. The slide shows the actual Gradio interface before upload.

## Sources

- [CID data and folds](data.md) · [Keras model and Grad-CAM implementation](../cattle_breed/model.py) · [Training and evaluation methods](report.md)
- [Breed metrics](../results/metrics.csv) · [Error analysis](error-analysis.md) · [Joint results](../results/cid_joint.json)
- The cover uses an illustrative public-domain photo by Keith Weller / USDA. [Cover photo source](https://commons.wikimedia.org/wiki/File:Cow_female_black_white.jpg)
