# PGL

Persistent Gauss-linking operator for protein–ligand interfaces.

The manuscript model uses three fixed feature blocks:

- 287-D interface descriptor (15 chemistry + 114 token summaries + 158 all-atom features)
- 512-D Uni-Mol ligand context
- 480-D SaProt protein context

Total: **1,279 features**, followed by the released XGBoost readout.

Version 1.1.1 aligns empty-support feature handling with the manuscript while retaining the v1.0.0 model, splits and release record. Version 1.1.0 corrected persistent image rank and added input checks. Use Python 3.12 in a fresh environment. Encoder weights and embeddings are external.

[Revision summaries](revision/) cover the three-arm comparison on 3,766 complexes in five sequence-grouped folds (853 components, 300 rounds, three seeds averaged before scoring). RMSE and MAE are in pK. Intervals resample components. Run `python revision/check.py` for aggregate arithmetic only. These summaries do not reproduce training or encoder generation.

## 1. Install

```powershell
git clone --branch v1.1.1 --depth 1 https://github.com/Neabigmo/PGL.git
cd PGL
python -m pip install -r portable_environment.lock
python -m pip install -e .
```

The contact operator, context assembly and readout run on CPU. GPU is only needed
when generating Uni-Mol or SaProt embeddings.

## 2. Required data and model links

| Purpose | Link |
|---|---|
| PDBbind structures and affinity labels | [PDBbind-CN download](http://www.pdbbind.org.cn/download.php) |
| Current PDBbind download portal | [PDBbind+ download](https://www.pdbbind-plus.org.cn/download) |
| CASF-2016 benchmark | [CASF official page](https://www.pdbbind-plus.org.cn/casf) |
| LP-PDBBind metadata and scripts | [THGLab/LP-PDBBind](https://github.com/THGLab/LP-PDBBind) |
| LP-PDBBind CSV | [LP_PDBBind.csv](https://raw.githubusercontent.com/THGLab/LP-PDBBind/master/dataset/LP_PDBBind.csv) |
| Prepared BDB2020+ archive | [BDB2020+.tgz](https://raw.githubusercontent.com/THGLab/LP-PDBBind/master/dataset/BDB2020%2B.tgz) |
| BindingDB raw download | [BindingDB Download](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp) |
| Uni-Mol code and weights | [Uni-Mol](https://github.com/deepmodeling/Uni-Mol) |
| SaProt code and checkpoints | [SaProt](https://github.com/westlake-repl/SaProt) |
| Released PGL readout weights | [PGL v1.0.0 release](https://github.com/Neabigmo/PGL/releases/tag/v1.0.0) |

Use the prepared BDB2020+ archive for the PGL benchmark. Do not replace it with a
newest BindingDB dump, because that is a different data snapshot and curation.

PGL does not redistribute PDBbind structures, affinity labels, Uni-Mol embeddings
or SaProt embeddings. The two context archives must be generated externally and
must contain one row per `sample_id` with 512 or 480 columns, respectively.

## 3. Input layout

```text
data/
  structures/<split>/<sample_id>_protein.pdb
  structures/<split>/<sample_id>_ligand.sdf
  manifests/<split>.csv       # sample_id,protein_path,ligand_path
  labels/<split>.csv          # sample_id,label; label = -log10(Kd/Ki)
  context/<split>_unimol.npz  # ids, vectors[:, 512]
  context/<split>_saprot.npz  # ids, vectors[:, 480]
```

The released sample lists are in `release/splits/`. The fixed feature order is in
`release/schema.json`.

## 4. Run the pipeline

```powershell
# contact features
pgl features --manifest data/manifests/casf2016_test.csv --out work/casf_tokens.npz

# attach frozen Uni-Mol and SaProt context
pgl context --tokens work/casf_tokens.npz `
    --unimol data/context/casf2016_unimol.npz `
    --saprot data/context/casf2016_saprot.npz `
    --out work/casf_features.npz

# prediction with a released readout
pgl predict --model weights/pgl/seed20261022 `
    --features work/casf_features.npz `
    --out work/casf_predictions.csv
```

For a retrained benchmark, replace the last command with:

```powershell
pgl train --features work/<split>_features.npz `
    --labels data/labels/<split>.csv `
    --schema release/schema.json `
    --out weights/<split>
```

CASF-2016 and BDB2020+ use the released PDBbind-2016 readout. LP-PDBBind and
PDBbind-2013 are retrained on their own released training splits. Do not merge the
four benchmark cohorts.

## 5. Citation

Persistent Gauss-Linking Operators for Embedded Interaction Geometry.

The MIT license covers software. External datasets and checkpoints retain their own terms.

Historical model record: `src/pgl/release.json` (Persistent Gauss-Linking Operators for Embedded Interaction Geometry). CASF-2016 RMSE was 1.301 ± 0.017 pK (285 complexes, mean ± seed SD). The historical “287 contact-token” label includes all-atom features. See `legacy/` for earlier material.
