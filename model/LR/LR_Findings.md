## Logistic Regression Key Findings

### 1. Best hyperparameters: C = 10, L2

Among the tested combinations, L2 regularization with C = 10 achieved the highest mean F1-score (89.27%) and accuracy (89.44%). L2 performed better than L1 at every tested C value. With very small C values (0.01 and 0.1), L1 failed to detect any deceptive reviews.

### 2. Recommended threshold: 0.4

For travellers, missing a deceptive review may be more costly than filtering out a truthful one. I recommend lowering the threshold from 0.5 to 0.4 for this use case.

| Threshold | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| 0.5 | 89.44% | 90.82% | 87.88% | 89.27% |
| 0.4 | 87.50% | 83.72% | 93.25% | 88.17% |

This increases recall by 5.37 percentage points and reduces missed deceptive reviews by approximately 44%, with only a 1.10 percentage-point decrease in F1-score. However, more truthful reviews are incorrectly filtered out.

### 3. Top 20 words and phrases

| Rank | Deceptive features | Weight | Truthful features | Weight |
|---:|---|---:|---|---:|
| 1 | chicago | 6.271 | location | -4.327 |
| 2 | my | 5.083 | we | -3.628 |
| 3 | luxury | 3.950 | floor | -3.344 |
| 4 | my stay | 3.390 | small | -3.314 |
| 5 | hilton | 2.974 | rate | -2.878 |
| 6 | vacation | 2.844 | street | -2.690 |
| 7 | experience | 2.825 | priceline | -2.638 |
| 8 | the food | 2.774 | bathroom | -2.467 |
| 9 | millennium | 2.447 | great | -2.430 |
| 10 | food | 2.432 | river | -2.376 |
| 11 | definitely | 2.336 | old | -2.328 |
| 12 | seemed | 2.328 | on | -2.216 |
| 13 | amazing | 2.307 | no | -2.198 |
| 14 | my room | 2.303 | quiet | -2.191 |
| 15 | east hotel | 2.279 | nights | -2.182 |
| 16 | luxurious | 2.265 | large | -2.151 |
| 17 | when | 2.263 | open | -2.144 |
| 18 | hilton chicago | 2.245 | helpful | -2.116 |
| 19 | husband | 2.195 | reviews | -2.100 |
| 20 | this hotel | 2.172 | bed | -2.052 |

Deceptive reviews appear to be associated with personal experiences and emotional descriptions, while truthful reviews are more associated with specific hotel facilities and locations. Interestingly, common words such as "my" and "we" also have strong coefficients.

### Limitations and future work

Future work could further evaluate the model using a threshold of 0.4 on unseen data to determine whether the improvement in recall remains consistent. We could also remove stop words, hotel names, and location names, then compare the model performance and changes in the top 20 word coefficients. This could help us better understand which words are useful for deceptive review detection and reduce potential dataset bias.

### AI Disclosure
ChatGPT was used to assist with understanding Python and scikit-learn functions, explaining model parameters, debugging code, and improving the organization and formatting of the report. All code and experiments were designed, run and reviewed by the author.
