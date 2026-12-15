\# PaddleOCR Fine-Tuning on RxHandBD



\*\*Project:\*\* Sanjeevni OCR Research  

\*\*Experiment:\*\* PP-OCRv5 Mobile Recognition Fine-Tuning  

\*\*Dataset:\*\* RxHandBD  

\*\*Status:\*\* Experiments completed; preprocessing improvements not approved for deployment.



\## 1. Objective



Evaluate whether fine-tuning the PP-OCRv5 Mobile recognition model on RxHandBD improves handwritten prescription word recognition.



The experiment also evaluates image preprocessing methods to determine whether they improve recognition without retraining the model.



\## 2. Dataset



The experiment uses the shared dataset split defined in `research/splits/rxhandbd\_splits.csv`.



| Split | Usable samples |

|---|---:|

| Training | 4,017 |

| Validation | 446 |

| Test | 1,114 |

| \*\*Total\*\* | \*\*5,577\*\* |



One test sample with an empty normalized label was excluded.



The test split was kept separate from training and validation.



\## 3. Training configuration



\- Architecture: SVTR\_LCNet

\- Backbone: PPLCNetV3

\- Recognition head: MultiHead (CTC, NRTR and SAR)

\- Pretrained weights: Official PP-OCRv5 Mobile recognition pretrained model

\- Learning rate: 0.0001

\- Batch size: 4

\- Epochs: 30

\- Input shape: 3 × 48 × 320

\- Device: NVIDIA GPU



\*\*Best checkpoint:\*\* Epoch 21



\### Best validation metrics



| Metric | Result |

|---|---:|

| Accuracy | 51.35% |

| Normalized edit distance | 87.14% |

| FPS | 182.29 |



\## 4. Held-out test evaluation



The best checkpoint was evaluated using PaddleOCR's official evaluation script on the 1,114 usable test samples.



| Metric | Result |

|---|---:|

| Accuracy | 32.28% |

| Normalized edit distance | 72.09% |

| FPS | 189.68 |



The difference between validation accuracy (51.35%) and test accuracy (32.28%) indicates a substantial generalization gap.



The official evaluation result is the primary test metric for this experiment.



\## 5. Preprocessing experiments



All preprocessing experiments used the existing exported model. No additional training was performed.



\### 5.1 CLAHE — clipLimit 2.0



| Metric | Original | CLAHE 2.0 |

|---|---:|---:|

| Validation accuracy | 50.22% | 51.12% |

| Correct predictions | 224 | 228 |



\- Improved predictions: 18

\- Regressed predictions: 14



CLAHE produced a small validation improvement, but also introduced regressions.



\*\*Conclusion:\*\* Not approved as the default preprocessing method.



\### 5.2 Sharpening



| Method | Validation accuracy |

|---|---:|

| Original | 50.22% |

| Sharpened | 47.31% |



\- Improved predictions: 18

\- Regressed predictions: 31



\*\*Conclusion:\*\* Sharpening reduced validation accuracy and was rejected.



\### 5.3 CLAHE — clipLimit 1.5



| Method | Validation accuracy |

|---|---:|

| Original | 50.22% |

| CLAHE 1.5 | 48.88% |



\- Improved predictions: 15

\- Regressed predictions: 21



\*\*Conclusion:\*\* CLAHE 1.5 performed worse than the original images.



\### 5.4 Two-pass confidence selector



The selector compared predictions from original and CLAHE 2.0 images and selected the prediction with the higher model confidence.



| Method | Validation accuracy |

|---|---:|

| Original | 50.22% |

| Two-pass selector | 51.79% |



The selector improved validation accuracy by seven correct predictions.



However, on the held-out test set using the custom batch-inference comparison:



| Method | Test accuracy |

|---|---:|

| Original | 32.59% |

| CLAHE 2.0 | 28.37% |

| Two-pass selector | 32.23% |



The selector performed worse than the original preprocessing on the test set.



\*\*Conclusion:\*\* The confidence selector did not generalize and was rejected.



\## 6. Error analysis



The custom batch-inference comparison reported:



\- Character error rate (CER): 31.78%.

\- 139 of 751 incorrect predictions had confidence scores of at least 0.90.

\- Shorter words (1–5 characters) had higher observed accuracy than words of 6–10 characters.



These results suggest that confidence scores should not be treated as reliable indicators of correctness.



The custom batch-inference accuracy differs slightly from the official PaddleOCR evaluation accuracy. The reason for this discrepancy has not yet been established. The official evaluation metric is used as the primary reported test result.



\## 7. Key findings



1\. Fine-tuning achieved 51.35% best validation accuracy.

2\. Held-out test accuracy was 32.28%, showing a substantial generalization gap.

3\. CLAHE 2.0 produced a small validation improvement but performed worse on the test set.

4\. Sharpening and CLAHE 1.5 reduced validation accuracy.

5\. The two-pass confidence selector failed to improve test performance.

6\. High prediction confidence does not guarantee correct medicine-name recognition.



\## 8. Limitations and safety considerations



\- The test results indicate limited generalization.

\- Confidence scores are not calibrated.

\- Handwritten medicine names can be ambiguous.

\- Incorrect OCR output must not be presented as a confirmed medicine name.

\- Uncertain predictions should be flagged for human verification.

\- The model should not independently determine or recommend medication.



\## 9. Current conclusion



The fine-tuned PP-OCRv5 Mobile model provides a working recognition baseline for RxHandBD, but its test performance is not sufficient to justify autonomous prescription interpretation.



None of the evaluated preprocessing approaches demonstrated a reliable test-set improvement.



The current model should be treated as an experimental OCR component requiring further validation and human review before integration into a clinical workflow.



\---



\*\*Experiment status:\*\* Training, official evaluation, export, inference smoke test and preprocessing comparisons completed.  

\*\*Next stage:\*\* Reproducible documentation, error investigation and safe inference integration.

