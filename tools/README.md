# Maintainer tools

These scripts build this repository from the private lab-book folder. Readers of the paper do not need them.

1. `bash tools/populate_from_labbook.sh /path/to/Pele3`
   copies the data, selected GP checkpoints and results used in the preprint into this repository, gzip-compressing large tables. At the end it runs `tools/summarize_calibration.R`, which reduces the full calibration results (~1.5 GB parquet, not copied) to the small files used for Fig. 5B, Table 2, Fig. S2 and Fig. S3. This needs Rscript with the arrow package. The lab-book folder is only read; nothing in it is changed.
2. `git add . && git commit`
