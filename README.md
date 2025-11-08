All clear now can i click on save?

\# OptIForest Reproduction – Final Report Package



\*\*Student:\*\* Azaan Athar (48671215) — Macquarie University — \*\*COMP8240\*\*



This package reproduces results for \*\*OptIForest\*\* on one public dataset and one synthetic sanity-check dataset. It includes the exact commands to regenerate logs and the summary tables used in the report.



---



\## 1) Environment (Windows + Anaconda)



```bat

conda create -n optiforest python=3.8 -y

conda activate optiforest

pip install numpy==1.20.1 pandas==1.4.1 scikit-learn==0.22.1

cd /d "C:\\Users\\Ayaan\\OptIForest-main"

```



\## 2) Repository layout



```

data/

&nbsp; mammography.csv        # OpenML 310, ARFF→CSV (label in last column)

&nbsp; synth\_gauss.csv        # toy separable dataset for sanity-check

results/

&nbsp; mammography\_runs.txt   # 5 runs

&nbsp; synth\_runs.txt         # 5 runs

&nbsp; summary\_mean\_std.csv   # mean±sd table from logs

&nbsp; metrics\_table.md       # markdown table for report

demo.py                  # experiment runner (header-aware CSV)

summarize\_results.py     # parses logs → summary CSV + MD

README.md

```



\## 3) Data provenance



\- \*\*Mammography (OpenML ID 310):\*\* downloaded as ARFF and converted to CSV; last column is the binary label (anomaly = 1).

\- \*\*Synthetic Gaussian:\*\* simple separable toy set used only to sanity-check the pipeline.





\## 4) Reproduce the 5-run logs



\*\*Mammography (5 runs):\*\*

```bat

for /l %S in (1,1,5) do cmd /c "python demo.py --dataset=mammography --threshold=403 --branch=0 >> results\\mammography\_runs.txt \& echo.>>results\\mammography\_runs.txt"

```



\*\*Synthetic (5 runs):\*\*

```bat

for /l %S in (1,1,5) do cmd /c "python demo.py --dataset=synth\_gauss --threshold=403 --branch=0 >> results\\synth\_runs.txt \& echo.>>results\\synth\_runs.txt"

```



\## 5) Summaries (tables for the report)



```bat

python summarize\_results.py

```

This writes:

\- `results/summary\_mean\_std.csv`

\- `results/metrics\_table.md` \*(paste into the Results section of the report)\*





| Dataset     | AUROC (mean±sd) | AUPRC (mean±sd) |  n |

| ----------- | --------------- | --------------- | -: |

| mammography | 0.8638 ± 0.0005 | 0.2019 ± 0.0029 |  5 |

| synth\_gauss | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |  5 |





\## 6) Environment info used

\- Python 3.8.x

\- numpy 1.20.1

\- pandas 1.4.1

\- scikit-learn 0.22.1



\## 7) Citations

\- Zhang et al., \*\*OptIForest: Optimal Isolation Forest\*\*, IJCAI 2023.

\- \*\*Mammography\*\* dataset, \*\*OpenML ID 310\*\*.

