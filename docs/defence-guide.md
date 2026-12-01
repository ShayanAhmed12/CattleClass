---
geometry: margin=0.85in
fontsize: 11pt
documentclass: article
title-meta: CattleClass Presentation and Oral Defence Study Guide
mainfont: DejaVu Serif
sansfont: DejaVu Sans
monofont: DejaVu Sans Mono
colorlinks: true
linkcolor: MidnightBlue
urlcolor: MidnightBlue
papersize: a4
header-includes:
  - \usepackage{fancyhdr}
  - \usepackage{titlesec}
  - \definecolor{GuideGreen}{HTML}{174E3A}
  - \definecolor{GuidePanel}{HTML}{EFF5F0}
  - \definecolor{MidnightBlue}{HTML}{173F70}
  - \titleformat{\section}{\Large\sffamily\bfseries\color{GuideGreen}}{}{0pt}{}
  - \titleformat{\subsection}{\normalsize\sffamily\bfseries\color{GuideGreen}}{}{0pt}{}
  - \titlespacing*{\section}{0pt}{12pt}{8pt}
  - \titlespacing*{\subsection}{0pt}{10pt}{5pt}
  - \setlength{\parskip}{5pt plus 1pt}
  - \setlength{\headheight}{15pt}
  - \pagestyle{fancy}
  - \fancyhf{}
  - \fancyhead[L]{\small\sffamily\color{GuideGreen} CattleClass}
  - \fancyhead[R]{\small\sffamily CS4045 · Presentation study guide}
  - \fancyfoot[R]{\small\sffamily\thepage}
  - \renewcommand{\headrulewidth}{0.4pt}
---

```{=latex}
\thispagestyle{empty}
\vspace*{1.0cm}
{\large\sffamily\color{GuideGreen} CS4045 · Deep Learning for Perception\par}
\vspace{0.65cm}
{\fontsize{38}{45}\selectfont\sffamily\bfseries\color{GuideGreen} CattleClass\par}
\vspace{0.15cm}
{\Large\sffamily Presentation and oral defence study guide\par}
\vspace{0.55cm}
```

Start here if you have never opened the project. CattleClass is a small website that takes a cattle photo and suggests possible breeds. This guide first shows what a user sees, then explains how the software learned to make those suggestions and what our tests found.

```{=latex}
\vspace{0.25cm}
\noindent\colorbox{GuidePanel}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{\vspace{0.15cm}\sffamily\bfseries\color{GuideGreen} The path to explain aloud\par\vspace{0.10cm}\normalfont\small Upright RGB photo $\rightarrow$ square crop $\rightarrow$ EfficientNet features\par\vspace{0.08cm} Feature averages $\rightarrow$ five breed scores $\rightarrow$ top three in the app\par\vspace{0.15cm}}}
```

## Read, then rehearse

| Page | What to be able to explain |
|:----|:---------------------------------------|
| 2 | What the app does, with a real demo example |
| 3 | What training, inference and baselines mean, and where to find the files |
| 4 | Where CID labels come from, why groups matter and what the farm photos add |
| 5 | How pixels become feature maps, logits and the breed ranking |
| 6 | What happens in a training step and what changes from E1 to E2 |
| 7 | Why Local-only is hard to beat on accuracy and how to read the confusion matrix |
| 8 | What the engineered tests and the anonymized error show |
| 9 | How age and weight are estimated and what would validate field use |
| 10 | How to run the demo and rehearse the nine-minute presentation |
| 11 | How to answer individual defence questions with evidence |

### Explain the contribution in one breath

“We adapted a published image model to five cattle labels, built a phone-browser demo and evaluated it on grouped CID photos. The split keeps photos of the same animal and suspected duplicates together. We also tested how deliberate blur, darkening and occlusion change the breed results.” [Project report](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/report.md) · [Course submission](https://github.com/ShayanAhmed12/CattleClass/tree/main/docs/submission)

\newpage

## Meet CattleClass

Imagine a livestock keeper takes in an animal and sees an uncertain breed entry in its records. Using a phone or computer, the keeper uploads a clear side photo of that animal. CattleClass replies with a short list of likely labels. The keeper can use the list to choose which record to check or what to ask an experienced handler. Eid shopping is another example of this workflow.

### Follow one example

The presentation uses a public-domain photo of a black-and-white cow. In the breed demo, the top three results were **Holstein cross (about 93%)**, **Local (about 5%)** and **Sahiwal (about 1%)**. The scores show how the model ranked the labels it knows. The 93% is a score for this particular photo. The test accuracy of the whole system is measured separately using many labelled photos. The example photo is outside the cattle dataset used to train and evaluate the model. [Demo photo](https://commons.wikimedia.org/wiki/File:Cow_female_black_white.jpg) · [How to open the app](https://github.com/ShayanAhmed12/CattleClass#run-the-research-demo)

### What the project covers

| Part | In plain language |
|:--------|:----------------|
| Breed demo | The main course project. One picture of one animal goes in. The app scores five labels and displays the top three. |
| Research demo | The same upload also gives estimated age in months and live weight in kilograms. These estimates are studied separately. |
| CID benchmark | The Cow Images Dataset supplies photos and recorded labels. The team used it to train and test the model on separate groups. |
| Al-Emaan Cattle Farm | The team collected a separate set of photos and ran the breed demo on them. Scoring farm accuracy requires verified breed records. |

The five labels are Holstein cross, Local, Red Chittagong, Sahiwal and Sindhi. **Local** is a broad dataset label for indigenous cattle. The project falls under the course’s image classification option. It assigns labels to the photo as a whole. An application that finds and labels several animals in one photo would need to locate each animal as well.

### Start here if you have ten minutes

Read these two introductory pages. Then read **Read the breed results** on page 7 and **Run the demo and rehearse the talk** on page 10. Return to the technical pages to practise explaining the steps in your own words. You can learn the whole presentation from this guide before running any code. [Presentation slides](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/submission/CattleClass-Presentation.pdf)

\newpage

## The terms you will hear

### Learning from labelled examples

- **Dataset and label.** A dataset is a set of examples. In CattleClass an example is a photo with a recorded breed. That recorded breed is its label. CID also supplies age and weight records for the research experiments.
- **Model and training.** The model takes numbers from a photo and produces five breed scores. During training, the software compares those scores with the recorded label and adjusts the model’s weights, the numbers it can learn.
- **Validation and testing.** Validation helps decide when to stop training. The test set is held aside to measure performance on examples the model has not seen during training. We keep pictures of the same animal in the same group so a second view cannot accidentally give the model a head start.
- **Inference.** This is using a trained model on a new photo. The demo runs inference. It can give suggestions without a breed, age or weight record supplied by the user.
- **Baseline.** This is a comparison method. One baseline guesses the most common label, Local, for every photo. Another uses features learned on ImageNet and trains only the final breed-scoring part. We use both so we can explain what each stage adds.
- **Classification and regression.** Classification predicts a category such as Sahiwal. Regression predicts an amount such as 310 kg. CattleClass uses classification for breed and regression for the optional age and weight estimates.

### Where to look in the repository

Open the [CattleClass GitHub repository](https://github.com/ShayanAhmed12/CattleClass) in your browser. You can read these files directly online.

| File or folder | What you will find |
|:--------|:----------------|
| [README.md](https://github.com/ShayanAhmed12/CattleClass#readme) | How to run the demo with the released model. |
| [PROJECT.md](https://github.com/ShayanAhmed12/CattleClass/blob/main/PROJECT.md) | The project overview, model limits and commands to reproduce the experiments. |
| [prepare_data.py](https://github.com/ShayanAhmed12/CattleClass/blob/main/prepare_data.py), [train.py](https://github.com/ShayanAhmed12/CattleClass/blob/main/train.py), [evaluate.py](https://github.com/ShayanAhmed12/CattleClass/blob/main/evaluate.py) | The steps for preparing the data, learning the weights and checking the results. |
| [demo.py](https://github.com/ShayanAhmed12/CattleClass/blob/main/demo.py) | The browser app that takes a photo and displays the scores. |
| [results](https://github.com/ShayanAhmed12/CattleClass/tree/main/results) and [submission files](https://github.com/ShayanAhmed12/CattleClass/tree/main/docs/submission) | The saved benchmark evidence, report and slides. |

**Check your understanding.** Why does the model need recorded breed labels when learning, while the person using the demo only uploads a photo? During training, labels tell the software how well it predicted. During inference, it uses the weights it already learned.

\newpage

## Data, labels and leakage

### From the CID archive to the benchmark

CID is the Cow Images Dataset, collected in Bangladeshi cattle markets. Its metadata CSV supplies the **recorded labels**. The stock keeping unit (SKU) joins each photo folder to its animal record after spaces are removed. CID uses **Local** for indigenous cattle. This study uses the main image archive. [CID paper](https://doi.org/10.1145/3542954.3543018) · [Dataset and licence](https://github.com/bhuiyanmobasshir94/CID) · [Preparation](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/data.md)

| Stage | What happened | Count |
|:----------|:----------------------------------|-------------------:|
| Main archive | 514 folders, four photos each, and 513 metadata rows | 2,056 photos |
| Index | Skip one unlabeled folder and the sparse Pabna, Brahma and Mir Kadim classes | 2,012 photos, 503 source IDs |
| Clean and group | Remove 119 photos and link source IDs | 1,893 photos, 371 groups |

**Class balance in model output order, before deduplication.** Holstein cross 32, Local 353, Red Chittagong 21, Sahiwal 59 and Sindhi 38 source IDs. Roughly seven out of ten records are Local. CID largely represents young market cattle, so breed results describe this collection and split.

### How one animal stays on one side of a split

A **perceptual hash** is a compact fingerprint of how an image looks. We computed a 64-bit fingerprint per upright photo and flagged pairs whose hashes differed in at most four bits. If a suspect photo links IDs A and B, and another links B and C, the whole A–B–C group stays together. A match can join different animals, so each retained photo keeps its recorded breed. The 371 groups are split units. Grouping guards against a model seeing an almost identical view during training and receiving test credit for recognizing it. [Grouping code](https://github.com/ShayanAhmed12/CattleClass/blob/main/cattle_breed/data.py) · [Locked fold manifest](https://github.com/ShayanAhmed12/CattleClass/blob/main/results/cid_folds.csv)

**Five grouped folds.** One fold is the test set at a time. The remaining groups supply training and validation. Within that remainder, 15% of groups are reserved for validation and early stopping. Stratification aims to keep breed representation across splits. Each photo gets one held-out test prediction, from the model for its own fold. The five fold scores are then averaged.

### The separate Al-Emaan Cattle Farm collection

**115** photos were reviewed. **100** have one main cattle subject, including **43** clear side views. Ten photos show multiple cattle without a clear target, three focus on goats and two show wide farm scenes. The farm photos stayed outside CID training and scoring. The released breed classifier ran on the 100 single-subject photos. Holstein cross was the highest-scoring label on 82 of those photos and on 35 of the 43 side views. With zero independently confirmed breed labels or animal IDs, these frequencies cannot establish farm breed mix, accuracy or independent animal count. The 14 visually inferred repeat groups are provisional. Site permission and reuse terms remain pending. [Farm review](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/farm-review.md) · [Aggregate counts](https://github.com/ShayanAhmed12/CattleClass/blob/main/results/cattlefarm_review.json)

\newpage

## From RGB pixels to five breed scores

### 1. Make the input shape predictable

An RGB **tensor** is a grid of numbers with three channels. A pixel such as `(140, 91, 57)` stores red, green and blue intensities on a 0–255 scale. The loader applies EXIF orientation and converts to upright RGB. It resizes without stretching, pads with black to 240 × 240 and crops to 224 × 224. Training uses a random crop, whereas validation, testing and the demo use a centre crop. The model expects 0–255 values because EfficientNet rescales them internally. One photo in a batch is shaped $1 \times 224 \times 224 \times 3$. [Image pipeline](https://github.com/ShayanAhmed12/CattleClass/blob/main/cattle_breed/data.py) · [Keras EfficientNet implementation](https://github.com/keras-team/keras/blob/v3.15.1/keras/src/applications/efficientnet.py)

### 2. Learn local patterns and combine them

A **convolution** slides a small filter across the image. At each position it multiplies nearby pixel values by learned weights and sums the products. As a toy example on one channel, the filter `[-1, 1]` gives $140 - 90 = 50$ for adjacent values `[90, 140]`, and gives zero when the two values match. Applying a filter everywhere gives a **feature map** that shows where a pattern activates. A real early filter combines multiple channels. Later layers combine activations into features that can respond to textures and larger shapes.

The **backbone** is EfficientNet-B0 with weights pretrained on ImageNet. We drop its ImageNet classifier and reuse the feature extractor. A typical **MBConv** block expands channels, applies a spatial convolution separately to each channel, reweights channels with squeeze-and-excitation, then projects to the target width. A skip connection can add the block input back when dimensions match and the stride is one. With a 224 × 224 input, the final B0 map is 7 × 7 × 1,280. [EfficientNet paper](https://proceedings.mlr.press/v97/tan19a.html) · [CattleClass model](https://github.com/ShayanAhmed12/CattleClass/blob/main/cattle_breed/model.py)

### 3. Turn the features into a rankable output

**Global average pooling** averages the 49 spatial values per channel into one value. For a toy 2 × 2 map with values 1, 2, 3 and 6, the pooled value is 3. Pooling leaves 1,280 numbers and discards exact positions. During training, **dropout** randomly zeros 30% of pooled activations to reduce reliance on particular features. A dense layer combines the pooled features into five **logits**, one raw score per label.

**Softmax** exponentiates and normalizes the five logits so the five outputs add to 1. A toy set of logits `[2, 1, 0, 0, 0]` gives roughly `[56.4%, 20.7%, 7.6%, 7.6%, 7.6%]`. The highest logit remains the highest score. The app displays the three highest labels. A high score means the model puts much of the score distribution on that label. It needs calibration evidence before it can be read as a reliability percentage, especially for breeds outside the five labels. [Demo output code](https://github.com/ShayanAhmed12/CattleClass/blob/main/demo.py)

\newpage

## A training step and the two stages

Training adjusts parameters using labelled photos. An **epoch** is one pass over the training set. A **batch** supplies one update and contains up to 32 photos here.

### Walk through one update

1. **Prepare a batch.** Take random 224 × 224 crops. Apply random horizontal flips, small rotations and mild brightness and contrast changes. Preserve hue and saturation because coat colour can be a useful cue.
2. **Predict.** Run the batch through the backbone and head to get five scores per photo. For a Sahiwal photo, the ordinary one-hot target is `[0, 0, 0, 1, 0]` in the fixed class order.
3. **Measure loss.** Categorical cross-entropy grows when a model gives low probability to target classes. With ordinary one-hot targets, the loss for giving the true class probability 0.8 is $-\ln(0.8) \approx 0.22$. At 0.2 it is about 1.61. Label smoothing of 0.1 blends the one-hot target with a uniform five-way target so the true class gets 0.92 and each other class gets 0.02. The loss now uses all five probabilities and discourages extreme outputs.
4. **Weight, backpropagate and update.** Each rarer class gets more influence per training photo. Its weight is the training photo count divided by (5 × that class’s photo count) when all five are present. Backpropagation computes **gradients**, which describe how changing each parameter would affect loss. **Adam** uses recent gradients and their squared sizes to adapt the update for each trainable parameter. [Model and loss](https://github.com/ShayanAhmed12/CattleClass/blob/main/cattle_breed/model.py) · [Training settings](https://github.com/ShayanAhmed12/CattleClass/blob/main/cattle_breed/config.py) · [Adam paper](https://arxiv.org/abs/1412.6980)

### What changes between E1 and E2?

| Stage | Trainable weights | Adam learning rate | Epoch cap |
|:---------------|:--------------------------|-------------------:|---------:|
| E1, frozen backbone | Head | 0.001 | 10 |
| E2, fine-tuning | Head and backbone | 0.00001 | 20 |

E1 learns a mapping from existing features. E2 uses a 100-fold lower learning rate to adapt those features gradually. Both stages monitor **validation loss** and restore the best epoch’s weights. Test photos stay outside training and epoch selection.

**Batch Normalization (BatchNorm)** standardizes activations using means and variances. Both stages call the backbone in inference mode, so its stored BatchNorm means and variances stay fixed. In E2, gradients still reach the unfrozen convolution weights and trainable BatchNorm scale and offset. Trainable status controls which weights can be updated. The forward call mode controls the statistics used and whether they are updated. [Backbone wrapper](https://github.com/ShayanAhmed12/CattleClass/blob/main/cattle_breed/model.py)

**Which model runs where?** Benchmark scoring uses the five fold models. The demo refits on all prepared CID photos and uses the median selected epoch count for each stage. Resume checks the saved protocol, fold ID and model checksum. [Training orchestration](https://github.com/ShayanAhmed12/CattleClass/blob/main/train.py)

\newpage

## Read the breed results

These are means across the same five CID test folds, with 1,893 scored photos in total. **Accuracy** counts the share of photos whose top label matches the recorded breed. **Balanced accuracy** averages recall across breeds. **Macro-F1** first combines precision and recall into an F1 score for each breed, then averages the five scores equally. [Fold results](https://github.com/ShayanAhmed12/CattleClass/blob/main/results/metrics.csv)

| Experiment | Accuracy | Balanced accuracy | Macro-F1 |
|:---|---:|---:|---:|
| B0 always predicts Local | 70.3% | 20.0% | 0.165 |
| E1 trains the new head | 61.1% | 53.3% | 0.453 |
| E2 fine-tunes the backbone and head | 65.6% | 58.0% | 0.500 |
| E6 uses half the training groups | 61.9% | 55.9% | 0.467 |

The majority baseline finds every Local photo and zero photos of the other breeds, so balanced accuracy is $(100 + 0 + 0 + 0 + 0)/5 = 20\%$. E2 beat E1 on all three fold-mean metrics. It trailed B0 in accuracy by about 4.7 percentage points and led by 38.0 points in balanced accuracy. E2 improved pooled F1 for four breeds from E1. Holstein cross F1 fell from 67.1% to 64.3% as the model made more Holstein predictions and precision fell. E6 used half the training groups while keeping validation and test splits fixed. [Per-breed metrics](https://github.com/ShayanAhmed12/CattleClass/blob/main/results/cid_per_class.csv)

### Confusion matrix and a worked example

Read across a **row** for the recorded breed and down a **column** for the predicted breed. The diagonal contains correct predictions. On a row-normalized chart, divide each count by its row total. For example, 64 of 137 Sindhi photos were predicted as Sahiwal, about 46.7% of the Sindhi row. Here are the pooled E2 counts for all five folds. Abbreviations expand to Holstein cross (HC), Local (L), Red Chittagong (RC), Sahiwal (Sa) and Sindhi (Si). [Pooled confusion matrix](https://github.com/ShayanAhmed12/CattleClass/blob/main/results/cid_cv_details.json)

| Recorded ↓ / Predicted → | HC | L | RC | Sa | Si | Row total |
|:---|---:|---:|---:|---:|---:|---:|
| Holstein cross | **101** | 12 | 4 | 5 | 0 | 122 |
| Local | 86 | **942** | 77 | 179 | 46 | 1,330 |
| Red Chittagong | 4 | 8 | **44** | 15 | 8 | 79 |
| Sahiwal | 0 | 51 | 15 | **112** | 47 | 225 |
| Sindhi | 1 | 15 | 15 | 64 | **42** | 137 |

**Holstein cross recall** answers “How many of the 122 recorded Holstein cross photos did we find?” It is $101/122 = 82.8\%$. **Holstein cross precision** answers “Of all 192 Holstein cross calls, how many matched?” It is $101/192 = 52.6\%$. F1 is $2PR/(P+R)$, about 64.3% in this case. The gap means that E2 found most recorded Holstein cross photos and sometimes assigned the label to other breeds, including 86 Local photos. Sindhi had the lowest recall, $42/137 = 30.7\%$.

\newpage

## Test image quality and explain one error

### The engineered CID test changes one condition at a time

Use the same labelled held-out photos and the same fold model for each photo. Alter a copy, keep the original breed label and compare the results. This pairs each clean case with its altered counterpart. Each condition has the same 1,893 CID test photos. Strong settings are shown below. [Evaluation code](https://github.com/ShayanAhmed12/CattleClass/blob/main/evaluate.py) · [All corruption results](https://github.com/ShayanAhmed12/CattleClass/blob/main/results/metrics.csv)

| Condition | Deliberate change | Macro-F1 | Drop from clean |
|:---|:---|---:|---:|
| Clean | Original test crop | 0.500 | — |
| Strong blur | Gaussian blur, radius 4 pixels | 0.189 | 0.311 |
| Strong darkening | Multiply brightness by 0.3 | 0.477 | 0.023 |
| Strong occlusion | Grey square covers about one-quarter of the crop area | 0.239 | 0.261 |

**What to say.** “Strong blur hurt most in this test. A sharp photo with the body visible is a sensible input request. The small change under this particular darkening operation leaves other real lighting conditions untested.” The farm review answers a different question by showing what the app outputs for photos from a new source. It has no reference truth for comparing breed metrics. [Error analysis](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/error-analysis.md) · [Farm review](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/farm-review.md)

### The held-out mistake on the main slide

A recorded **Sahiwal** received the highest score for **Local, 95%**. The scene was a dark brown side view with railings and a yellow scale board. A second Sahiwal in a similar setting was called Local at 93%. The gallery also records a dark-coated Local animal called Holstein cross at 97%. Discuss what is visible and name possible explanations as hypotheses. Coat, pose and background could contribute. A controlled comparison, such as varying the background while keeping the animal and capture fixed, would give stronger evidence about a specific cue. [Anonymized observations](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/error-analysis.md)

### Grad-CAM is a diagnostic for a chosen class

The code measures how the chosen **logit** changes with the final spatial feature maps. It averages the gradients within each channel, uses those averages to weight the channels, keeps positive contributions and enlarges the resulting heatmap to the input size. A bright patch means the method found a region with positive influence on the selected score in that image. The starting map is only 7 × 7, so the overlay is coarse. It cannot verify a label, isolate a causal feature or turn the model’s score into a probability of being correct. A public-demo Grad-CAM overlay and the anonymized CID error are examples from different photos. [Grad-CAM implementation](https://github.com/ShayanAhmed12/CattleClass/blob/main/cattle_breed/model.py) · [Grad-CAM paper](https://doi.org/10.1109/ICCV.2017.74)

\newpage

## Age, weight and responsible use

### How the research estimates work

The research bundle puts a final breed classifier and two separate regression heads behind the same upload. The age and weight heads take features from a separate frozen ImageNet EfficientNet-B0. **Ridge regression** fits a linear combination of features while penalizing large weights. The heads learn logarithms of positive target values. Exponentiating brings the estimates back to months or kilograms. The breed model has its own fine-tuned backbone. [Research bundle code](https://github.com/ShayanAhmed12/CattleClass/blob/main/cattle_breed/research.py)

**Mean absolute error (MAE)** averages how far the estimates are from their references in the original units. For a 280 kg reference and a 260 kg estimate, the absolute error is 20 kg. With a second error of 10 kg, the two-case MAE is 15 kg. In the app the displayed weight error is a CID average. The error on a new individual animal can be larger or smaller.

| Held-out study | Result and interpretation |
|:------------------|:--------------------------------------------|
| Numeric age on CID | 2.23 months MAE versus 1.59 months for the training-median baseline. The baseline did better. |
| Age coverage | 375 records at 24 months, 123 at 30 and 5 at 36. Predictions ranged from 23.3 to 27.8 months. |
| Weight on CID | 22.72 kg MAE versus 39.33 kg for the guessed breed’s median. A small background-only control also showed signal. |
| Joint on CID | 179 of 503 animals (35.6%) met all three thresholds on one representative photo per source ID. |
| Separate external weight check | A CID-trained weight candidate underestimated every one of 95 paired CowDatabase2 Angus animals in both views. Left MAE was 222.41 kg and right MAE was 237.11 kg. |

**Joint means all three.** A success requires a matching recorded breed, age within three months and weight within 10% of the record on the same photo. For a 24-month, 300 kg reference, the acceptable ranges are 21–27 months and 270–330 kg. A matching breed, 26 months and 334 kg fails the joint criterion. The earlier 53.3% balanced accuracy result came from a separate two-age-band experiment. For the current numeric age demo, cite 2.23 versus 1.59 months MAE. [Joint results](https://github.com/ShayanAhmed12/CattleClass/blob/main/results/cid_joint.json) · [Earlier trait benchmark](https://github.com/ShayanAhmed12/CattleClass/blob/main/results/traits_evaluation.json)

### What a stronger field study would need

Confirm breed with independent records or a qualified reviewer. Use documented birth dates, dated photographs and same-session scale weights. Reserve previously unseen farms and animals for the final test. The external Angus check shows a transfer problem for that collection. Its photo dates and scale provenance remain unverified, and one collection cannot establish performance across farms. [External weight results](https://github.com/ShayanAhmed12/CattleClass/blob/main/results/cowdatabase2_weight.json) · [CowDatabase2 paper](https://doi.org/10.3390/ani12162128) · [Field protocol](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/traits.md)

**Use and share responsibly.** Verify any suggestion before acting on it. Obtain site and photo reuse permission, keep identifiable people out of shared examples, and keep originals and animal-level records private. The model is limited to its five supported labels and can score an unfamiliar animal highly. [Course privacy guidance](https://github.com/ShayanAhmed12/CattleClass/blob/82b6f78/docs/guidelines.pdf)

\newpage

## Run the demo and rehearse the talk

### Before entering the room

Run from the repository root with Python 3.12. The first download needs internet access and verifies and caches the model. Open the Gradio URL and try an upload before presenting. Inference can run offline after setup. [Run instructions](https://github.com/ShayanAhmed12/CattleClass#run-the-research-demo) · [Model release](https://github.com/ShayanAhmed12/CattleClass/releases/tag/cid-models-v1)

```bash
python -m pip install -r requirements.txt
python -m cattle_breed.pretrained --breed
python demo.py
```

Upload the public-domain USDA demo photo, select **Identify breed** and read the top three. Use **Reset** to clear the result. Keep the deck’s demo view open locally as a fallback. For optional research mode, run `python -m cattle_breed.pretrained`, then `python demo.py --research` and use **Estimate traits**. [App implementation](https://github.com/ShayanAhmed12/CattleClass/blob/main/demo.py) · [USDA demo photo](https://commons.wikimedia.org/wiki/File:Cow_female_black_white.jpg)

### Nine minutes, including the 30-second demo

| Slides | Cue for the speaker |
|:-----------------|:------------------------------------------------------|
| **1–3** · 1:55 | Introduce the five-class scope and livestock intake. Slide 3 has 35 seconds for the use case and a brief Eid example, then 30 seconds for the demo. |
| **4–6** · 1:55 | Trace 2,056 → 2,012 → 1,893 photos. Show how groups stay together and explain the farm’s 115 / 100 / 43 counts. |
| **7–8** · 1:50 | Follow the photo from RGB to softmax. On **One training step**, explain loss, one update, E1 and E2. |
| **9–12** · 2:40 | Compare metrics, read the confusion matrix and report the blur drop. On **One held-out error**, explain the Sahiwal → Local case. |
| **13–14** · 0:40 | Explain permission and verification. Close on **Thank you** with the main result and the remaining validation gap. |

**Demo cue.** “I upload a clear side photo and select Identify breed. The app shows its three highest breed scores. A keeper can use the suggestions to decide which records to check.”

**Backup slides 15–20.** Preprocessing, MBConv, Grad-CAM, farm prediction counts, age and weight, and the external weight check. Keep them for questions following the main talk. Slide 21 returns to the **Thank you** summary. [Presenter notes](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/slides.md)

### Rehearse twice as a team

1. Time the main slides from the first word to the close, including the upload, waiting time and speaker handoffs. Aim for the full planned **9:00** without opening backup slides.
2. Rehearse again with one person asking why each choice was made. Rotate roles so everyone can explain another person’s section and give their own contribution with a concrete example.

\newpage

## Individual defence practice

Answer in three moves. State the conclusion, show one fact or mechanism, and name the limit that matters. Practise the answers aloud before reading the cues below.

### Why image classification, and what did your team contribute?

One animal’s breed is a whole-image label, so the task needs one classification without bounding boxes. Credit the CID and EfficientNet authors, then name the five-class adaptation, grouped evaluation, quality tests and app. For your own contribution, describe a completed task, where to find it and what you checked. The proposal records planned roles. The report records Codex assistance with implementation, debugging, testing, documentation and the provisional farm review. [Report and contributions](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/report.md) · [Original proposal](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/submission/CattleClass-Project-Proposal.pdf)

### Why did you use grouped cross-validation?

Show an animal photographed four times and near-duplicate photos filed under two IDs. A photo-level split could put related views on both sides. The group-level split holds them together, validation selects epochs within the training remainder, and each test fold supplies independent predictions for its held-out groups. A new farm is a further test of transfer. [Fold manifest](https://github.com/ShayanAhmed12/CattleClass/blob/main/results/cid_folds.csv)

### Why did you freeze the model first, and are BatchNorm weights frozen in E2?

The new head first learns on stable ImageNet features. Then a smaller step size lets the feature extractor adapt. In E2 the stored BatchNorm means and variances are fixed by the forward mode. Its trainable scale and offset can still update. [Model code](https://github.com/ShayanAhmed12/CattleClass/blob/main/cattle_breed/model.py)

### If your accuracy is below the baseline, why report E2 as an improvement?

B0 gets 70.3% accuracy by always naming Local. Four breeds have zero recall. E2 reaches 65.6% accuracy, 58.0% balanced accuracy and 0.500 macro-F1. Say which metric improved, why equal weighting matters and which breeds remain difficult. Use the 64 Sindhi-to-Sahiwal errors as evidence. [Breed metrics](https://github.com/ShayanAhmed12/CattleClass/blob/main/results/metrics.csv) · [Confusion counts](https://github.com/ShayanAhmed12/CattleClass/blob/main/results/cid_cv_details.json)

### Can you trust a 95% breed score or claim farm accuracy?

The anonymized held-out Sahiwal received a 95% Local score, so a high score can occur on the wrong label. The farm exercise ran on 100 single-subject photos. Independently verified breed records and animal IDs are needed to compute a meaningful farm score. [Error analysis](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/error-analysis.md) · [Farm review](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/farm-review.md)

### What would you do next and how can someone check the current result?

Reserve independent farms with verified breed, birth and same-session scale records. Define thresholds in advance, track failed attempts and report coverage. Reproduce the breed study with `python prepare_data.py`, `python train.py` and `python evaluate.py`. Add `--robustness` to evaluation for E5. Run `python -m pytest -q` for software checks. [Reproduction commands](https://github.com/ShayanAhmed12/CattleClass/blob/main/PROJECT.md#train-from-scratch) · [Field protocol](https://github.com/ShayanAhmed12/CattleClass/blob/main/docs/traits.md)
