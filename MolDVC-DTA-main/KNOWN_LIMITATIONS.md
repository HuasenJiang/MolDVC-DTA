# Reproducibility notes

- **Repeated predictions.** Feature perturbations remain active in `model.eval()`.
  We evaluated the [released Davis checkpoint](../README.md#pretrained-davis-checkpoint)
  20 times on all 5,010 test records, varying only the inference seed
  (1000-1019, CPU, batch size 1,024, fixed record order). Test MSE ranged
  from 0.204848 to 0.204871 and the concordance index (CI) from 0.901936 to
  0.901954. Both metrics varied by less than 0.0001 across repeated evaluations
  of the same model.

- **Benchmark splits.** The training and test files share 577 distinct
  SMILES and protein sequence pairs on Davis and 139 on KIBA. Scoring only
  the 4,081 Davis test records with pairs absent from training gave a mean CI
  of 0.897 and MSE of 0.178, compared with 0.902 and 0.205 on the full test set.
  We used the same predictions for both calculations. The manuscript also
  evaluates unseen drugs, unseen targets and both together on Davis (Table 5),
  and protein sequence identity thresholds of 30% and 60% on LBA (Table 3).
  MolDVC-DTA achieved the lowest mean MSE in all three Davis cold-start
  settings, the lowest mean RMSE on LBA30 and the highest mean Pearson
  correlation on LBA60 among the methods compared.
