# CattleClass course presentation

The 21-slide deck is available as an [editable PowerPoint with speaker notes](submission/CattleClass-Presentation.pptx) and a [presentation PDF](submission/CattleClass-Presentation.pdf). The 14 main slides run for **9:00 including the demo**, leaving one minute within the course's 10-minute slot. Slides 15 through 20 are for questions. Slide 21 repeats the **Thank you** summary after the appendix. Start with the [study guide PDF](submission/CattleClass-Presentation-Study-Guide.pdf) to learn the pipeline or prepare for the individual defence.

## Main presentation

| Slide | Time | What to explain |
| --- | ---: | --- |
| CattleClass | 0:20 | Introduce the team and the visual recognition task. |
| Problem Definition | 0:30 | Define the single-photo input, supervised labels, five breed classes and top-three output. |
| Novelty – Real Life Application | 1:05 | Explain the breed-record use case for about 35 seconds and demo one breed prediction for about 30 seconds. Eid is a secondary example. |
| Dataset | 0:40 | Follow the CID photo counts from archive to benchmark. Show why the Local label dominates. |
| How we reduce test leakage | 0:35 | Read one row of the five-fold diagram. Explain why linked photos stay together and why validation controls early stopping. |
| Al-Emaan Cattle Farm | 0:40 | Credit the farm and show its sign and cattle photos. Of 115 collected photos, 100 single-subject photos went through inference, including 43 clear side views. Explain that a scored comparison needs independently verified breed labels and animal IDs. |
| Implementation | 0:55 | Trace an uploaded photo through preprocessing, the TensorFlow/Keras backbone and the five-class head. Point out which original ImageNet layers were replaced. |
| One training step | 0:55 | Use a labelled Sahiwal photo to explain a forward pass, weighted cross-entropy, backpropagation and Adam. Identify which weights update in each stage and why the learning rate changes. |
| Performance Evaluation | 0:45 | Lead with improvement over the frozen backbone on all three metrics, including higher F1 for four of five breeds. Show the macro-F1 gain from 0.453 to 0.500 and the majority baseline’s higher raw accuracy. |
| Breed strengths and errors | 0:40 | Use Holstein cross to distinguish precision (101/192) from recall (101/122). Then find the 64 of 137 recorded Sindhi photos predicted as Sahiwal. |
| Engineered Test Photos | 0:35 | Explain why changing the same held-out photos isolates the effect of each treatment. Strong blur lowered macro-F1 from 0.500 to 0.189. |
| One held-out error | 0:40 | The case was recorded as Sahiwal and predicted Local at 95%. Describe what was visible in the original image and how to test a possible background effect. |
| Ethical Considerations | 0:20 | Explain verification by a person, permission for photography and access to identifiable photos. |
| Thank you | 0:20 | Give the main result and scope. The fine-tuned model reached 58.0% balanced accuracy on held-out CID photos. The app gives a shortlist, and farm accuracy still needs a labelled field test. |

## Demo and handoffs

From the repository root in the prepared Python environment, cache the breed model ahead of time with `python -m cattle_breed.pretrained --breed` and start the local app with `python demo.py`. Open the browser tab before the talk. Use a clear, permission-cleared photo. Upload it, run the prediction and read the shortlist. If the app stalls, use the screenshots on slide 3. [Setup](../README.md#run-the-research-demo)

A possible split is slides 1–5, 6–8, and 9–14. Agree on who takes each section and rehearse both transitions as part of the nine-minute run. Each person should prepare an example of work they actually did and be ready to trace a photo through the whole pipeline. [Individual defence questions](defense_questions.md)

Before presenting, confirm with the lecturer whether the hand-collected inference review meets the course expectation. Check which farm images are cleared for sharing. [Farm review](farm-review.md)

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
| Inside EfficientNet-B0 | Expansion, depthwise filtering, channel attention, projection, and the optional skip connection. |
| What Grad-CAM Shows | How gradients weight spatial feature maps. The example is an illustration from outside CID. |
| Farm Predictions by Label | How often the model chose each class on 100 single-subject photos and the overlapping 43 side views. |
| Age and Weight as Regression | On the same 503 held-out CID animals, weight error was 22.72 kg versus 39.33 kg for the predicted-breed median. The simpler age baseline did better. Explain the joint thresholds. |
| Why External Validation Matters | The weight model beat the CID-median baseline on the separate Angus check. Its error remained high and zero estimates were within 10%. |

## Sources

- [Course guidelines](submission/course-alignment.md) · [Farm review and aggregate outputs](farm-review.md)
- [CID data](data.md) · [Grouped folds](../results/cid_folds.csv) · [Keras model and Grad-CAM](../cattle_breed/model.py) · [EfficientNet paper](https://proceedings.mlr.press/v97/tan19a.html)
- [Breed and engineered-test metrics](../results/metrics.csv) · [Confusion matrix](../results/cid_cv_details.json) · [Joint results](../results/cid_joint.json) · [Public Angus weight check](../results/cowdatabase2_weight.json)
- The deck uses cattle-only crops from the collection and a crop of the Al-Emaan Cattle Farm logo from its photographed sign. The phone screenshots and Grad-CAM use a public-domain photograph by Keith Weller / USDA with the released models. [Public-domain photo](https://commons.wikimedia.org/wiki/File:Cow_female_black_white.jpg)
