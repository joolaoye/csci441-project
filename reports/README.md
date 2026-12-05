# CSCI 441 Reports

- [Research proposal (PDF)](proposal.pdf) asks how training augmentation and CNN depth affect classification accuracy on clean and altered traffic-sign images. It proposes comparing models using validation accuracy.
- [Experiment design (PDF)](experiment_design.pdf) specifies the data split, model configurations, and training procedure. It keeps validation accuracy as the primary metric and specifies a final test on clean images only.
- [Final report (PDF)](final_report.pdf) compares all seven models on the same 12,630 held-out test images under five conditions (clean, rotation, zoom, brightness adjustment, and low resolution).

We used clean validation accuracy to select checkpoints and held-out test accuracy to compare them. That kept checkpoint selection separate from final evaluation and let us answer both research questions on images held back from model selection.
