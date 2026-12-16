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

\- Input shape: 3 Ã— 48 Ã— 320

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



\### 5.1 CLAHE â€” clipLimit 2.0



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



\### 5.3 CLAHE â€” clipLimit 1.5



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

\- Shorter words (1â€“5 characters) had higher observed accuracy than words of 6â€“10 characters.



These results suggest that confidence scores should not be treated as reliable indicators of correctness. Character substitution, insertion and deletion counts were estimated using Python's SequenceMatcher; these alignments are approximate and are not guaranteed to represent the minimum-edit-distance alignment.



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


## 10. Follow-up fine-tuning experiments

After the shared PaddleOCR checkpoint was established, two additional fine-tuning experiments were conducted using the same committed RxHandBD train/validation split.

Both experiments used the prepared shared-split dataset. Neither used the test split for training or validation.

### 10.1 Corrected FT1

- Starting checkpoint: custom shared PaddleOCR checkpoint (`rxhandbd_en_mobile_shared/best_accuracy`)
- Learning rate: 0.0001
- Epochs: 15
- Best checkpoint: `rxhandbd_en_mobile_ft1_shared/best_accuracy`
- Best validation epoch: 1

| Metric | Result |
|---|---:|
| Validation accuracy | 52.25% |
| Normalized edit distance | 87.35% |

FT1 improved validation accuracy by approximately 0.90 percentage points compared with the shared checkpoint.

### 10.2 Corrected FT2

FT2 continued fine-tuning from the best FT1 checkpoint.

- Starting checkpoint: `rxhandbd_en_mobile_ft1_shared/best_accuracy`
- Learning rate: 0.00005
- Epochs: 20
- Best checkpoint: `rxhandbd_en_mobile_ft2_shared/best_accuracy`
- Best validation epoch: 11

| Metric | Result |
|---|---:|
| Validation accuracy | 52.48% |
| Normalized edit distance | 87.21% |

FT2 achieved the highest validation accuracy among these three custom checkpoints. Its improvement over FT1 was small, approximately 0.23 percentage points. Its normalized edit distance was slightly lower than FT1.

### 10.3 Validation comparison

| Experiment | Best validation accuracy | Normalized edit distance | Best epoch |
|---|---:|---:|---:|
| Shared checkpoint | 51.35% | 87.14% | 21 |
| Corrected FT1 | 52.25% | 87.35% | 1 |
| Corrected FT2 | 52.48% | 87.21% | 11 |

FT2 is the current candidate based on validation accuracy alone. The differences are modest and should not be interpreted as proof of a substantial improvement.

**Test-set status:** The previously reported official test result of 32.28% belongs to the shared checkpoint. Corrected FT1 and FT2 have not been assigned new test results in this report. Their test performance must not be inferred from validation metrics.

### 10.4 Historical experiment distinction

An earlier FT1 experiment was conducted before the shared-split setup was corrected. Its checkpoint and results are retained as historical experiments, but they are not included in the corrected comparison above.

The corrected experiments use separate output directories (`rxhandbd_en_mobile_ft1_shared` and `rxhandbd_en_mobile_ft2_shared`) to preserve the earlier artifacts.

## 11. Experiment attribution and provenance

The initial shared dataset split, evaluation framework, and original off-the-shelf PaddleOCR baseline were contributed by Kashvi.

The subsequent custom PaddleOCR fine-tuning experiments documented here were conducted as subsequent custom fine-tuning work by the project contributor:

- Training the custom shared-split PaddleOCR checkpoint from the official pretrained model.
- Preparing and running the corrected FT1 experiment.
- Running FT2 from the corrected FT1 best checkpoint.
- Comparing the resulting validation metrics.

This distinction is important: the original baseline and evaluation framework are not being claimed as newly created work in the fine-tuning experiments.

## 12. Updated conclusion

The corrected fine-tuning experiments increased validation accuracy from 51.35% for the shared checkpoint to 52.48% for FT2. However, the improvement is small, and the corrected FT1 and FT2 checkpoints do not yet have reported held-out test results.

The earlier shared-checkpoint test accuracy of 32.28% demonstrates a substantial validation-to-test gap. It remains inappropriate to claim that FT1 or FT2 improves test performance without a properly controlled final evaluation.

The model remains experimental. It must not independently confirm medicine names, recommend medication, or be used for autonomous prescription interpretation. Uncertain OCR outputs require human verification.

---

**Updated experiment status:** Shared checkpoint training and evaluation, corrected FT1 and FT2 training, preprocessing comparisons, and initial error analysis completed. Corrected FT1/FT2 held-out test evaluation remains unreported.


## 13. Comparison with the off-the-shelf PaddleOCR baseline

The off-the-shelf PaddleOCR baseline (Kashvi, `paddleocr_rec`) was re-scored from `research/results/paddleocr_rec__val.csv` and `paddleocr_rec__test.csv` using PaddleOCR's own accuracy rule (lowercase, spaces ignored), so that it is comparable with the fine-tuned numbers above. The one test word with an empty normalised label is excluded, as in the PaddleOCR label files.

| Model | Validation accuracy (446) | Test accuracy (1,114) |
|---|---:|---:|
| Off-the-shelf PaddleOCR baseline | 51.79% | 37.52% |
| Fine-tuned, shared checkpoint | 51.35% | 32.28% |
| Fine-tuned, corrected FT1 | 52.25% | not evaluated |
| Fine-tuned, corrected FT2 | 52.48% | not evaluated |

Under the shared scorer's own rule (edge punctuation also stripped), the baseline scores 53.14% on validation and 37.79% on test.

**Finding.** Fine-tuning on RxHandBD did not beat the off-the-shelf model. On validation the fine-tuned models are about level with the baseline (within 1 point). On the held-out test set the fine-tuned shared checkpoint is about 5 points below the baseline (32.28% against 37.52%). An unpaired comparison gives roughly 2.6 standard errors, which is probably a real difference but is not established until both models are compared on the same words.

**Caveats.**
- The two systems are not identical. The baseline runs text detection followed by recognition, and the pretrained model it loads depends on the installed `paddleocr` version. The fine-tuned model is the PP-OCRv5 mobile recognition model only.
- The 32.28% comes from PaddleOCR's evaluation script, not the shared scorer, and belongs to the shared checkpoint only. FT1 and FT2 have no test results.
- The fine-tuned models have not yet been scored with the shared scorer, so they are not in the shared results table.
- The held-out test set was also used to compare preprocessing methods (Section 5), so it is not an untouched test set for this model.
