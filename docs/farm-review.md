# Farm photo review

The `CattleFarm` upload contains 115 photographs from a separate farm setting. The team identified the collection site as Al-Emaan Cattle Farm. Its images were used for an exploratory inference review outside the CID training and benchmark folds. The photographer, permissions, breed records, and official animal IDs were not established for this review.

| Review item | Photos |
| --- | ---: |
| One main cattle subject | 100 |
| Clear side views within those 100 | 43 |
| Multiple cattle without a clear target | 10 |
| Goats as the main subject | 3 |
| Wide farm scenes | 2 |

An AI-assisted visual review grouped likely repeat views using coat markings, halters, and image sequences. It found 14 provisional groups. Those groups may split or merge actual animals. The review had zero confirmed breed labels and zero confirmed animal IDs.

The released all-CID EfficientNet-B0 breed classifier was run on the 100 photos with one main cattle subject using the demo’s RGB, padding, and centre crop. The same model outputs are summarised separately for the 43 side views. Counts describe predicted labels per image.

| Model’s highest-scoring label | All single-subject photos | Clear side views |
| --- | ---: | ---: |
| Holstein cross | 82 | 35 |
| Local | 9 | 7 |
| Red Chittagong | 1 | 1 |
| Sahiwal | 0 | 0 |
| Sindhi | 8 | 0 |

This documents inference on hand-collected data. With zero verified labels, farm breed accuracy, precision, recall, F1, and a truth-based confusion matrix remain unavailable. A frequent model prediction cannot confirm the actual breed mix. Some animals may be outside the model’s five labels. [Aggregate data](../results/cattlefarm_review.json)

For a scored breed test, have the farm or a qualified reviewer confirm breeds independently of the model and identify repeat animals. Record who collected and labelled the data, along with site permission and reuse terms. Resolve out-of-scope breeds explicitly. Keep the farm data separate from CID training and report which attempts were evaluable. Breed evaluation needs breed records. The age and weight extensions would require their own age and scale references. [Field trait protocol](traits.md#collect-and-lock-a-field-study)

Some raw uploads show identifiable people. The slides use aggregates, cattle-only crops, a crop of the farm sign, and the public-domain demo example. Restrict access to the raw photos and share only permission-cleared material without identifying details. The public repository history is a separate part of that remediation. [Course privacy requirements](https://github.com/ShayanAhmed12/CattleClass/blob/82b6f78/docs/guidelines.pdf)
